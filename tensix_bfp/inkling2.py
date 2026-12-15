# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Inkling-2-Mini / TML-d24-varloop / Tess (inkling2_loop) text-only BFP exporter.

Supports BF16 and NVFP4 upstream checkpoints, strips mtp.* and vision.* tensors, snaps expert
gate_up weights to bfloat4_b and expert down / attention linears / unembed to bfloat8_b, keeps
embeddings/norms/convs/controllers/router weights in bf16 and router biases + attn_res/cross-pass
queries in fp32, and emits top.safetensors, layers-{00..NN}.safetensors and export.json with
per-file SHA-256 checksums.
"""

import hashlib
import json
import math
import re
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .bfp import bfp_weight, on_grid

_FP4_E2M1_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)

ATTN_BFP8 = frozenset(
    {
        "attn.wq_du.weight",
        "attn.wk_dv.weight",
        "attn.wv_dv.weight",
        "attn.wo_ud.weight",
        "attn.gate_attn.weight",
        "attn.wr_du.weight",
        "attn.attn_sink_proj.weight",
    }
)

FP32_NAMES = frozenset(
    {
        "mlp.gate.bias",
        "attn_q",
        "mlp_q",
        "attn_res.output_query",
        "middle_cycle_cross_pass_queries",
        "middle_cycle_cross_pass_kv_queries",
    }
)

COPY_FILES = (
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "generation_config.json",
    "chat_template.jinja",
    "special_tokens_map.json",
    "processor_config.json",
    "LICENSE",
    "NOTICE",
)

_LAYER_RE = re.compile(r"^(?:model\.)?(?:language_model\.)?layers\.(\d+)\.(.+)$")
_STRIP_PREFIXES = ("mtp.", "vision.", "model.vision.", "visual.", "model.visual.")
_TILE_BYTES = {"bfloat4_b": 576, "bfloat8_b": 1088, "bf16": 2048, "fp32": 4096}


def dequantize_nvfp4(packed_u8, block_scale, tensor_scale=None, *, block_size=16):
    """Dequantize packed uint8 NVFP4 (E2M1, 2 nibbles/byte) + block scale + scalar tensor scale."""
    u8 = packed_u8.to(torch.int64)
    lo = _FP4_E2M1_LUT[u8 & 0x0F]
    hi = _FP4_E2M1_LUT[(u8 >> 4) & 0x0F]
    vals = torch.stack((lo, hi), dim=-1).reshape(*packed_u8.shape[:-1], packed_u8.shape[-1] * 2)
    scales = block_scale.float().repeat_interleave(block_size, dim=-1)
    if scales.shape[-1] > vals.shape[-1]:
        scales = scales[..., : vals.shape[-1]]
    out = vals * scales
    if tensor_scale is not None:
        out = out * tensor_scale.float()
    return out


def classify_tensor(short_name):
    """Return (precision, tensor_class) for an inkling2_loop layer-relative or top tensor."""
    if short_name == "mlp.experts.gate_up":
        return "bfloat4_b", "experts"
    if short_name == "mlp.experts.down":
        return "bfloat8_b", "experts"
    if short_name in ATTN_BFP8:
        return "bfloat8_b", "attention"
    if short_name == "unembed.weight":
        return "bfloat8_b", "head"
    if short_name == "embed.weight":
        return "bf16", "embedding"
    if short_name in FP32_NAMES or short_name.startswith(
        ("attn_res.attn_queries.", "attn_res.mlp_queries.")
    ):
        return "fp32", "router" if short_name == "mlp.gate.bias" else "other"
    if short_name == "mlp.gate.weight":
        return "bf16", "router"
    if "sconv" in short_name:
        return "bf16", "convolution"
    if short_name.startswith("controllers."):
        return "bf16", "controller"
    if short_name.startswith("attn."):
        return "bf16", "attention"
    return "bf16", "other"


def _packed_bytes(shape, precision):
    if len(shape) == 3:
        e, rows, cols = shape
        return e * math.ceil(rows / 32) * math.ceil(cols / 32) * _TILE_BYTES[precision]
    if len(shape) == 2:
        rows, cols = shape
        return math.ceil(rows / 32) * math.ceil(cols / 32) * _TILE_BYTES[precision]
    elem = shape[0] if shape else 1
    return math.ceil(elem / 32) * _TILE_BYTES[precision]


def _snap_tensor(tensor, precision):
    """Snap a tensor to its exact export dtype and TT-NN BFP grid."""
    if precision == "fp32":
        return tensor.float().contiguous(), "F32"
    if precision == "bf16":
        return tensor.to(torch.bfloat16).contiguous(), "BF16"
    bits = 3 if precision == "bfloat4_b" else 7
    short = "bfp4" if precision == "bfloat4_b" else "bfp8"
    if tensor.ndim == 3:
        snapped = torch.empty(tensor.shape, dtype=torch.bfloat16)
        for e in range(tensor.shape[0]):
            q = bfp_weight(tensor[e].float(), bits).to(torch.bfloat16)
            assert on_grid(q, short), f"expert {e} off {short} grid"
            snapped[e] = q
        return snapped.contiguous(), "BF16"
    if tensor.ndim == 2:
        rows, cols = tensor.shape
        pad = -rows % 16
        w = torch.nn.functional.pad(tensor.float(), (0, 0, 0, pad)) if pad else tensor.float()
        q = bfp_weight(w, bits)[:rows].to(torch.bfloat16)
        if not pad:
            assert on_grid(q, short), f"matrix off {short} grid"
        return q.contiguous(), "BF16"
    raise ValueError(f"cannot snap {tensor.ndim}D tensor to {precision}")


def _load_weight_map(src):
    index = src / "model.safetensors.index.json"
    if index.is_file():
        return json.loads(index.read_text())["weight_map"]
    single = src / "model.safetensors"
    if single.is_file():
        with safe_open(str(single), framework="pt") as handle:
            return dict.fromkeys(handle.keys(), "model.safetensors")
    shards = sorted(p.name for p in src.glob("*.safetensors"))
    if shards:
        wm = {}
        for shard in shards:
            with safe_open(str(src / shard), framework="pt") as handle:
                for k in handle.keys():  # noqa: SIM118
                    wm[k] = shard
        return wm
    raise FileNotFoundError(f"{src}: no safetensors weights found")


def _strip_top_prefix(name):
    for prefix in ("model.language_model.", "language_model.", "model."):
        if name.startswith(prefix):
            return name.removeprefix(prefix)
    return name


def export_inkling2(cfg, model_dir, out_dir, variant="bfp4", device="cpu"):
    """Export an inkling2_loop checkpoint to top.safetensors, layers-NN.safetensors, export.json."""
    if variant != "bfp4":
        raise ValueError(f"inkling2_loop exports use variant 'bfp4', got {variant!r}")
    src = Path(model_dir)
    config = json.loads((src / "config.json").read_text())
    model_type = config.get("model_type")
    if model_type not in ("inkling2_loop", "inkling2_loop_text"):
        raise ValueError(f"{src}: expected inkling2_loop config, got {model_type!r}")
    out = Path(out_dir)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out}: the output directory is not empty")
    out.mkdir(parents=True, exist_ok=True)

    qcfg = config.get("quantization_config") or {}
    is_nvfp4 = qcfg.get("quant_algo") == "NVFP4"
    weight_map = _load_weight_map(src)
    handles = {}

    def read_raw(name):
        shard = weight_map[name]
        if shard not in handles:
            handles[shard] = safe_open(str(src / shard), framework="pt")
        return handles[shard].get_tensor(name)

    def read_tensor(name):
        t = read_raw(name)
        if is_nvfp4 and t.dtype == torch.uint8 and f"{name}_scale" in weight_map:
            scale = read_raw(f"{name}_scale")
            scale2 = read_raw(f"{name}_scale_2") if f"{name}_scale_2" in weight_map else None
            return dequantize_nvfp4(t.to(device), scale.to(device), scale2).cpu()
        return t

    buckets = {"top.safetensors": {}}
    try:
        for name in sorted(weight_map):
            if name.startswith(_STRIP_PREFIXES):
                continue
            if is_nvfp4 and (name.endswith("_scale") or name.endswith("_scale_2")):
                continue
            match = _LAYER_RE.match(name)
            if match is not None:
                layer_idx, short = int(match.group(1)), match.group(2)
                shard_name = f"layers-{layer_idx:02d}.safetensors"
                buckets.setdefault(shard_name, {})[short] = name
            else:
                buckets["top.safetensors"][_strip_top_prefix(name)] = name

        files_meta = []
        total_packed = 0
        ordered_shards = ["top.safetensors"] + sorted(s for s in buckets if s != "top.safetensors")
        for shard_name in ordered_shards:
            mapping = buckets[shard_name]
            if not mapping:
                continue
            tensors_out = {}
            tensors_meta = {}
            classes = set()
            precisions = set()
            for short in sorted(mapping):
                raw = read_tensor(mapping[short])
                prec, cls = classify_tensor(short)
                snapped, dtype_str = _snap_tensor(raw, prec)
                tensors_out[short] = snapped
                pbytes = _packed_bytes(list(snapped.shape), prec)
                total_packed += pbytes
                classes.add(cls)
                precisions.add(prec)
                tensors_meta[short] = {
                    "shape": list(snapped.shape),
                    "dtype": dtype_str,
                    "tensor_class": cls,
                    "precision": prec,
                    "packed_bytes": pbytes,
                }
            shard_path = out / shard_name
            save_file(tensors_out, str(shard_path), metadata={"format": "pt"})
            raw_bytes = shard_path.read_bytes()
            files_meta.append(
                {
                    "path": shard_name,
                    "size": len(raw_bytes),
                    "sha256": hashlib.sha256(raw_bytes).hexdigest(),
                    "tensor_class": sorted(classes),
                    "precision": sorted(precisions),
                    "tensors": tensors_meta,
                }
            )
    finally:
        handles.clear()

    tc = config.get("text_config", config)
    default_fmt = (
        "varloop-upload-grid-v1"
        if (tc.get("loop_config") or {}).get("is_varloop")
        else "inkling-upload-grid-v1"
    )
    export_meta = {
        "format": cfg["model"].get("export_format", default_fmt),
        "model": cfg["model"]["name"],
        "packed_weight_bytes": total_packed,
        "files": files_meta,
    }
    (out / "export.json").write_text(json.dumps(export_meta, indent=2) + "\n")
    for filename in COPY_FILES:
        if (src / filename).is_file():
            shutil.copyfile(src / filename, out / filename)
    return out
