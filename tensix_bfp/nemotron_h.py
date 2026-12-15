# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""NVIDIA-Nemotron-3-Nano-4B (dense Nemotron-H: Mamba-2, attention, ReLU-squared MLP) exporter.

Rounds the decoder's 2D linear matrices onto exact block-16 bfloat8_b / bfloat4_b grids and keeps
every other tensor as stored:
  - `bfp8`: the control export. Every decoder matrix in `bfloat8_b`, round to nearest.
  - `bfp4`: Mamba `in_proj` and the MLP `up_proj` / `down_proj` in `bfloat4_b`; Mamba `out_proj`
    and the attention projections stay in `bfloat8_b`, as tensix-runner's Nemotron-H loader
    requires. Rounded with the shift search and Spectral-Gram coordinate descent that
    LemonDecider and GR00T use, accepted per block of 16 only where it beats round to nearest.
The embedding, `lm_head`, norms, the convolution, `A_log`, `D` and `dt_bias` stay bf16. Routed
experts (the 30B-A3B checkpoints) are refused.
"""

import json
import re
import shutil
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .bfp import bfp_weight, on_grid, parse_fmt, rel
from .gr00t import DEFAULT_SHIFTS, DEFAULT_SWEEPS, _load_weight_map, _summarize, calibrate_matrix
from .lemondecider import _write_manifest

VARIANTS = ("bfp8", "bfp4")

_LINEAR_RE = re.compile(
    r"^backbone\.layers\.(\d+)\.mixer\.(in_proj|out_proj|up_proj|down_proj|[qkvo]_proj)\.weight$"
)
_BFP8_IN_BFP4 = frozenset({"out_proj", "q_proj", "k_proj", "v_proj", "o_proj"})

COPY_FILES = (
    "config.json",
    "configuration_nemotron_h.py",
    "modeling_nemotron_h.py",
    "generation_config.json",
    "chat_template.jinja",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "LICENSE",
)


def classify_matrix(name, variant):
    """(layer id, "mixer.<proj>", format) of a rounded decoder matrix, else None."""
    if variant not in VARIANTS:
        raise ValueError(f"Nemotron-H variants are {VARIANTS}, got {variant!r}")
    m = _LINEAR_RE.match(name)
    if not m:
        return None
    layer, proj = m.group(1), m.group(2)
    fmt = "bfp8" if variant == "bfp4" and proj in _BFP8_IN_BFP4 else variant
    return layer, "mixer." + proj, fmt


def check_config(src):
    """The checkpoint's config: a dense Nemotron-H schedule without routed experts or MTP."""
    cfg = json.loads((Path(src) / "config.json").read_text())
    if cfg.get("model_type") != "nemotron_h":
        raise ValueError(f"{src}: model_type {cfg.get('model_type')!r}, expected nemotron_h")
    pattern = cfg.get("hybrid_override_pattern") or ""
    kinds = cfg.get("layers_block_type") or []
    if "E" in pattern or "moe" in kinds or cfg.get("num_nextn_predict_layers"):
        raise NotImplementedError(f"{src}: routed experts or MTP layers (the 30B-A3B exports)")
    return cfg


def export_nemotron_h(cfg, model_dir, out_dir, variant="bfp8", device="cpu"):
    """Export a dense Nemotron-H checkpoint to bfp8 (round to nearest) or bfp4 (calibrated)."""
    if variant not in VARIANTS:
        raise ValueError(f"Nemotron-H variants are {VARIANTS}, got {variant!r}")
    src, out = Path(model_dir), Path(out_dir)
    check_config(src)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out}: the output directory is not empty")
    out.mkdir(parents=True, exist_ok=True)

    qcfg = cfg.get("quant", {})
    shifts = tuple(qcfg.get("shifts", DEFAULT_SHIFTS))
    sweeps = int(qcfg.get("sweeps", DEFAULT_SWEEPS))
    damp = float(qcfg.get("damp", 0.01))
    method = "rtn" if variant == "bfp8" else "spectral_gram_cd"

    weight_map = _load_weight_map(src)
    layers, formats, out_map = {}, {}, {}
    records = {"bfp8": [], "bfp4": []}
    errors = []
    t0 = time.monotonic()
    torch.set_grad_enabled(False)
    for shard in sorted(set(weight_map.values())):
        tensors = {}
        with safe_open(str(src / shard), framework="pt") as handle:
            for name in handle.keys():  # noqa: SIM118 (a safe_open handle, not a dict)
                if ".experts." in name or name.startswith("mtp."):
                    raise NotImplementedError(f"{name}: routed experts or MTP layers")
                value = handle.get_tensor(name)
                cls = classify_matrix(name, variant)
                if cls is None:
                    tensors[name] = value.contiguous()
                else:
                    layer, proj, fmt = cls
                    if method == "rtn":
                        q = bfp_weight(value.float(), parse_fmt(fmt)[1]).to(torch.bfloat16)
                        assert on_grid(q, fmt), f"{name}: not on the {fmt} grid"
                    else:
                        q, metrics = calibrate_matrix(
                            value.to(device), fmt, shifts=shifts, sweeps=sweeps, damp=damp
                        )
                        q = q.cpu()
                        records[fmt].append(metrics)
                    errors.append(rel(value.float(), q.float()))
                    tensors[name] = q.contiguous()
                    formats[name] = "bfloat4_b" if fmt == "bfp4" else "bfloat8_b"
                    layers.setdefault(layer, {})[proj] = {"format": fmt, "online": False}
                out_map[name] = shard
        save_file(tensors, str(out / shard), metadata={"format": "pt"})
        del tensors

    name = cfg["model"]["name"]
    manifest = {
        "model": name,
        "family": "nemotron_h",
        "variant": variant,
        "lm_head": "bf16",
        "lm_head_tensor": "lm_head.weight",
        "online_signs": None,
        "online_block": 0,
        "layers": dict(sorted(layers.items(), key=lambda kv: int(kv[0]))),
        "formats": formats,
        "quantized_tensors": len(formats),
        "rounding": {"method": method}
        if method == "rtn"
        else {"method": method, "shifts": list(shifts), "sweeps": sweeps, "damp": damp},
    }
    summary = {
        "quantized_tensors": len(formats),
        "max_relative_error": round(max(errors, default=0.0), 6),
        "mean_relative_error": round(sum(errors) / max(len(errors), 1), 6),
        "wall_s": round(time.monotonic() - t0, 2),
    }
    if method != "rtn":
        summary["by_format"] = {k: _summarize(v) for k, v in records.items() if v}
    report = {
        "model": name,
        "upstream": cfg["model"].get("upstream", "nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16"),
        "variants": {variant: summary},
    }
    (out / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"quant4": variant}, "weight_map": out_map}, indent=1) + "\n"
    )
    (out / "quant4.json").write_text(json.dumps(manifest, indent=1) + "\n")
    (out / "quant_report.json").write_text(json.dumps(report, indent=2) + "\n")
    for fname in COPY_FILES:
        if (src / fname).is_file():
            shutil.copyfile(src / fname, out / fname)
    _write_manifest(out)
    print(f"{out}: {variant}, {summary}", flush=True)
    return out
