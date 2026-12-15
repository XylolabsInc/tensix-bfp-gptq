# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""LemonDecider-4B-preview (hybrid Gated DeltaNet + non-causal Full Attention) BFP exporter.

Quantizes the language-model 2D linear matrices onto exact block-16 bfloat8_b / bfloat4_b grids
using shared-exponent shift search and Spectral-Gram Coordinate Descent with strict per-block
monotonic acceptance against RTN:
  - Strips unused `backbone.visual.*` tensors (text-only decision model).
  - Preserves `readout.weight` ([255, hidden]), `embed_tokens.weight`, all norms, `conv1d`,
    `A_log`, and `dt_bias` in lossless BF16/FP32.
  - `bfp8`: all language-model 2D linear matrices in exact `bfloat8_b`.
  - `bfp4`: main language-model 2D linear matrices in exact `bfloat4_b` while keeping the tiny
    GDN recurrence gate projections (`in_proj_a`, `in_proj_b`) in `bfloat8_b`.
"""

import hashlib
import json
import re
import shutil
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .gr00t import DEFAULT_SHIFTS, DEFAULT_SWEEPS, _load_weight_map, _summarize, calibrate_matrix

VARIANTS = ("bfp8", "bfp4")

_VISUAL_PREFIX = "backbone.visual."
_LM_PREFIXES = ("backbone.language_model.layers.", "model.language_model.layers.", "model.layers.")

_LAYER_LINEAR_RE = re.compile(
    r"^(?:backbone\.language_model|model\.language_model|model)\.layers\.(\d+)\.("
    r"linear_attn\.(?:in_proj_qkv|in_proj_z|in_proj_a|in_proj_b|out_proj)|"
    r"self_attn\.[qkvo]_proj|"
    r"mlp\.(?:gate|up|down)_proj"
    r")\.weight$"
)

_GDN_GATE_PROJS = frozenset({"linear_attn.in_proj_a", "linear_attn.in_proj_b"})

COPY_FILES = (
    "config.json",
    "decision_config.json",
    "configuration_lemondecider.py",
    "modeling_lemondecider.py",
    "decision_runtime.py",
    "chat_template.jinja",
    "processor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "LICENSE",
    "LICENSE.code",
    "NOTICE",
)


def is_visual_tensor(name):
    """Return True for unused vision-tower tensors omitted from text-only decision exports."""
    return name.startswith(_VISUAL_PREFIX)


def classify_matrix(name, variant):
    """Return (layer_id, proj_name, target_fmt) for a quantized LM linear, else None."""
    if variant not in VARIANTS:
        raise ValueError(f"LemonDecider variants are {VARIANTS}, got {variant!r}")
    m = _LAYER_LINEAR_RE.match(name)
    if not m:
        return None
    layer_id, proj = m.group(1), m.group(2)
    if variant == "bfp4" and proj in _GDN_GATE_PROJS:
        return layer_id, proj, "bfp8"
    return layer_id, proj, variant


def _write_manifest(out_dir):
    lines = []
    for p in sorted(out_dir.rglob("*")):
        if p.is_file() and p.name != "MANIFEST":
            digest = hashlib.sha256(p.read_bytes()).hexdigest()
            lines.append(f"{digest}  {p.relative_to(out_dir).as_posix()}")
    (out_dir / "MANIFEST").write_text("\n".join(lines) + "\n", encoding="utf-8")


def export_lemondecider(cfg, model_dir, out_dir, variant="bfp8", device="cpu"):
    """Calibrate and export a LemonDecider-4B checkpoint into bfp8 or bfp4."""
    if variant not in VARIANTS:
        raise ValueError(f"LemonDecider variants are {VARIANTS}, got {variant!r}")
    src = Path(model_dir)
    out = Path(out_dir)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out}: the output directory is not empty")
    out.mkdir(parents=True, exist_ok=True)

    qcfg = cfg.get("quant", {})
    shifts = tuple(qcfg.get("shifts", DEFAULT_SHIFTS))
    sweeps = int(qcfg.get("sweeps", DEFAULT_SWEEPS))
    damp = float(qcfg.get("damp", 0.01))

    weight_map = _load_weight_map(src)
    shards = sorted(set(weight_map.values()))

    layers_manifest = {}
    all_formats = {}
    records_by_fmt = {"bfp8": [], "bfp4": []}
    all_records = []
    out_weight_map = {}
    dropped_visual = 0
    t0 = time.monotonic()

    torch.set_grad_enabled(False)
    for shard in shards:
        tensors = {}
        with safe_open(str(src / shard), framework="pt") as handle:
            for name in handle.keys():  # noqa: SIM118
                if is_visual_tensor(name):
                    dropped_visual += 1
                    continue
                val = handle.get_tensor(name)
                cls = classify_matrix(name, variant)
                if cls is not None and val.ndim == 2:
                    layer_id, proj, fmt = cls
                    q, metrics = calibrate_matrix(
                        val.to(device), fmt, shifts=shifts, sweeps=sweeps, damp=damp
                    )
                    tensors[name] = q.cpu().contiguous()
                    records_by_fmt[fmt].append(metrics)
                    all_records.append(metrics)
                    all_formats[name] = "bfloat4_b" if fmt == "bfp4" else "bfloat8_b"
                    layers_manifest.setdefault(layer_id, {})[proj] = {
                        "format": fmt,
                        "online": False,
                    }
                else:
                    tensors[name] = val.contiguous()
                out_weight_map[name] = shard
        if tensors:
            save_file(tensors, str(out / shard), metadata={"format": "pt"})

    wall_s = round(time.monotonic() - t0, 2)
    manifest = {
        "model": cfg["model"]["name"],
        "family": "lemondecider",
        "variant": variant,
        "lm_head": "bf16",
        "layers": layers_manifest,
        "formats": all_formats,
        "dropped_visual_tensors": dropped_visual,
        "quantized_tensors": len(all_records),
        "rounding": {
            "method": "spectral_gram_cd",
            "shifts": list(shifts),
            "sweeps": sweeps,
            "damp": damp,
        },
    }
    report = {
        "model": cfg["model"]["name"],
        "upstream": cfg["model"].get("upstream", "inclusionAI/LemonDecider-4B-preview"),
        "variants": {
            variant: {
                "overall": _summarize(all_records),
                "by_format": {k: _summarize(v) for k, v in records_by_fmt.items() if v},
                "dropped_visual_tensors": dropped_visual,
                "wall_s": wall_s,
            }
        },
    }
    (out / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"quant4": variant}, "weight_map": out_weight_map}, indent=2)
        + "\n",
        encoding="utf-8",
    )
    (out / "quant4.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (out / "quant_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for fname in COPY_FILES:
        if (src / fname).is_file():
            shutil.copyfile(src / fname, out / fname)
    _write_manifest(out)
    return out
