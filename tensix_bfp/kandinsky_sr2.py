# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Kandinsky-ImageSR-2.0 baked 1-step visual DiT BFP exporter.

Calibrates the 2D linear weights inside `visual_transformer_blocks.*` (`self_attention.to_query`,
`to_key`, `to_value`, `out_layer`, `feed_forward.in_layer`, `feed_forward.out_layer`) onto exact
block-16 `bfloat8_b` or `bfloat4_b` grids using shared-exponent shift search and Spectral-Gram
Coordinate Descent with strict per-block monotonic acceptance against RTN. Preserves
`visual_embeddings`, `out_layer`, `time_embed_table`, `visual_modulation_table`,
`xattn_bias_table`, norms, and biases in native BF16/FP32.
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

from .gr00t import DEFAULT_SHIFTS, DEFAULT_SWEEPS, _summarize, calibrate_matrix

VARIANTS = ("bfp8", "bfp4")

_DIT_LINEAR_RE = re.compile(
    r"^visual_transformer_blocks\.(\d+)\.("
    r"self_attention\.(?:to_query|to_key|to_value|out_layer)|"
    r"feed_forward\.(?:in_layer|out_layer)"
    r")\.weight$"
)

COPY_FILES = ("config.json", "LICENSE", "NOTICE")


def classify_matrix(name):
    """Return (block_id, proj_name) for a quantized Kandinsky-ImageSR-2.0 DiT linear, else None."""
    m = _DIT_LINEAR_RE.match(name)
    if not m:
        return None
    return m.group(1), m.group(2)


def _find_safetensors(src):
    for cand in ("diffusion_pytorch_model.safetensors", "model.safetensors"):
        p = src / cand
        if p.is_file():
            return cand
    idx = src / "diffusion_pytorch_model.safetensors.index.json"
    if idx.is_file():
        return idx.name
    idx2 = src / "model.safetensors.index.json"
    if idx2.is_file():
        return idx2.name
    raise FileNotFoundError(f"{src}: missing diffusion_pytorch_model.safetensors")


def _write_manifest(out_dir):
    lines = []
    for p in sorted(out_dir.rglob("*")):
        if p.is_file() and p.name != "MANIFEST":
            digest = hashlib.sha256(p.read_bytes()).hexdigest()
            lines.append(f"{digest}  {p.relative_to(out_dir).as_posix()}")
    (out_dir / "MANIFEST").write_text("\n".join(lines) + "\n", encoding="utf-8")


def export_kandinsky_sr2(cfg, model_dir, out_dir, variant="bfp8", device="cpu"):
    """Calibrate and export a Kandinsky-ImageSR-2.0 transformer directory into bfp8 or bfp4."""
    if variant not in VARIANTS:
        raise ValueError(f"Kandinsky-ImageSR-2.0 variants are {VARIANTS}, got {variant!r}")
    src = Path(model_dir)
    if (src / "transformer" / "config.json").is_file() and not (src / "config.json").is_file():
        src = src / "transformer"
    out = Path(out_dir)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out}: the output directory is not empty")
    out.mkdir(parents=True, exist_ok=True)

    qcfg = cfg.get("quant", {})
    shifts = tuple(qcfg.get("shifts", DEFAULT_SHIFTS))
    sweeps = int(qcfg.get("sweeps", DEFAULT_SWEEPS))
    damp = float(qcfg.get("damp", 0.01))

    entry = _find_safetensors(src)
    if entry.endswith(".index.json"):
        weight_map = json.loads((src / entry).read_text(encoding="utf-8"))["weight_map"]
        shards = sorted(set(weight_map.values()))
        index_name = entry
    else:
        shards = [entry]
        index_name = None

    layers_manifest = {}
    all_formats = {}
    all_records = []
    out_weight_map = {}
    t0 = time.monotonic()

    torch.set_grad_enabled(False)
    for shard in shards:
        tensors = {}
        with safe_open(str(src / shard), framework="pt") as handle:
            for name in handle.keys():  # noqa: SIM118
                val = handle.get_tensor(name)
                cls = classify_matrix(name)
                if cls is not None and val.ndim == 2:
                    blk_id, proj = cls
                    q, metrics = calibrate_matrix(
                        val.to(device), variant, shifts=shifts, sweeps=sweeps, damp=damp
                    )
                    tensors[name] = q.cpu().contiguous()
                    all_records.append(metrics)
                    all_formats[name] = "bfloat4_b" if variant == "bfp4" else "bfloat8_b"
                    layers_manifest.setdefault(blk_id, {})[proj] = {
                        "format": variant,
                        "online": False,
                    }
                else:
                    tensors[name] = val.contiguous()
                out_weight_map[name] = shard
        save_file(tensors, str(out / shard), metadata={"format": "pt"})

    wall_s = round(time.monotonic() - t0, 2)
    manifest = {
        "model": cfg["model"]["name"],
        "family": "kandinsky_sr2",
        "variant": variant,
        "layers": layers_manifest,
        "formats": all_formats,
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
        "upstream": cfg["model"].get("upstream", "kandinskylab/Kandinsky-ImageSR-2.0"),
        "variants": {
            variant: {
                "overall": _summarize(all_records),
                "wall_s": wall_s,
            }
        },
    }
    if index_name is not None:
        (out / index_name).write_text(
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
