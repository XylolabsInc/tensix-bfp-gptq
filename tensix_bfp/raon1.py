# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Stream Raon-1-mini's MXFP8 source into a BF16 checkpoint on the Tensix grids."""

import json
import re
import shutil
import sys
import time
from collections import Counter
from importlib import import_module
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch.nn.functional import pad

from . import data, packed
from .bfp import on_grid
from .export import (
    FAMILIES,
    MANIFEST,
    Checkpoint,
    Proj,
    parse,
    round_matrix,
    rounding_record,
    uses_gptq,
)
from .gptq import Hessian, gptq_prep
from .qwen4 import _calib_tokens

FAMILY = FAMILIES["raon1_mini"]
LAYER_PREFIX = "model.layers."
EXPERT = re.compile(r"(moe\.experts\.\d+)\.(gate_proj|up_proj|down_proj)")
SCALE = "_scale_inv"
MATRIX_ROWS = 4096  # A multiple of 16 so chunks keep the transpose's BFP blocks intact.


def projection(name):
    """The format group and Hessian site of a projection, without its `.weight`."""
    if match := EXPERT.fullmatch(name):
        if match[2] == "down_proj":
            return Proj("experts_down", name)
        return Proj("experts_gate_up", f"{match[1]}.gate_proj")
    return FAMILY.linears.get(name)


def decode_mxfp8(weight, scale):
    """Decode E4M3 weights and E8M0 exponent bytes exactly as Raon's model does, in FP32."""
    rows, cols = weight.shape
    if weight.dtype != torch.float8_e4m3fn or cols % 32:
        raise ValueError("Raon MXFP8 requires E4M3 weights with 32 input channels per block")
    if scale.shape != (rows, cols // 32) or scale.dtype not in (
        torch.uint8,
        getattr(torch, "float8_e8m0fnu", None),
    ):
        raise ValueError("Raon MXFP8 requires one E8M0 scale byte per weight block")
    blocks = weight.float().reshape(rows, cols // 32, 32)
    factor = torch.exp2(scale.view(torch.uint8).float() - 127.0).unsqueeze(-1)
    return (blocks * factor).reshape(rows, cols)


def load_modeling(model_dir, config):
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    cls = get_class_from_dynamic_module(
        config.auto_map["AutoModelForCausalLM"],
        str(Path(model_dir).resolve()),
        local_files_only=True,
    )
    return import_module(cls.__module__)


def _read_layer(ckpt, layer, i):
    prefix = f"layers.{i}."
    raw = {name.removeprefix(prefix): t for name, t in ckpt.raw_layer(i).items()}
    shapes = {name: t.shape for name, t in layer.state_dict().items()}
    for name in list(shapes):
        if EXPERT.fullmatch(name.removesuffix(".weight")):
            rows, cols = shapes[name]
            shapes[name + SCALE] = (rows, cols // 32)
    if shapes.keys() != raw.keys():
        missing = sorted(shapes.keys() - raw.keys())
        extra = sorted(raw.keys() - shapes.keys())
        raise ValueError(f"Raon layer {i}: missing {missing[:3]}, unexpected {extra[:3]}")
    for name, shape in shapes.items():
        if raw[name].shape != shape:
            raise ValueError(
                f"Raon layer {i}: {name} has shape {raw[name].shape}, expected {shape}"
            )
    return raw


def _weight(raw, name, device):
    if name + SCALE in raw:
        return decode_mxfp8(raw[name].to(device), raw[name + SCALE].to(device))
    return raw[name]


def collect_hessians(layer, hf, streams, sites):
    """Record native projection inputs while advancing the four-stream calibration state."""
    hessians = {}

    def hook(site, expert_down):
        def record(module, args):
            rows = args[0]
            if expert_down:
                # Routed experts call F.linear directly. Use the same upstream GLU and weights.
                rows = hf.situ_glu(
                    hf.routed_linear(module.gate_proj, rows),
                    hf.routed_linear(module.up_proj, rows),
                    module.gate_beta,
                    module.value_beta,
                ).to(rows.dtype)
            if site not in hessians:
                hessians[site] = Hessian(rows.shape[-1])
            hessians[site].add(rows)

        return record

    handles = []
    try:
        for site in sorted(sites):
            expert = EXPERT.fullmatch(site)
            module = layer.get_submodule(expert[1] if expert else site)
            handles.append(
                module.register_forward_pre_hook(hook(site, expert and expert[2] == "down_proj"))
            )
        for j, stream in enumerate(streams):
            # Each sequence is unpadded and starts without cached tokens. MLA applies causality.
            streams[j] = layer(stream, attention_mask=None, token_mask=None, cache=None)
    finally:
        for handle in handles:
            handle.remove()
    return hessians


class Calibration:
    def __init__(self, cfg, native, hf, ckpt, device, data_dir):
        c = cfg["calib"]
        path = Path(data_dir) if data_dir else data.default_dir()
        requested = c["tokens"]
        slice_cfg = {**cfg, "calib": {**c, "tokens": c.get("slice_tokens", requested)}}
        seqs = _calib_tokens(slice_cfg, ckpt.dir, path)
        tokens = sum(map(len, seqs))
        print(
            f"Raon calibration uses {tokens} tokens ({len(seqs)} sequences of {c['seq']})",
            flush=True,
        )
        if tokens < requested:
            print(
                f"warning: Raon calibration uses {tokens} of {requested} requested tokens",
                file=sys.stderr,
                flush=True,
            )
        if not seqs:
            raise ValueError("Raon GPTQ needs at least one complete calibration sequence")
        self.min_rows = c.get("min_expert_rows", 128)
        if self.min_rows < 1:
            raise ValueError("[calib] min_expert_rows must be positive")
        self.hf, self.device = hf, device
        steering = getattr(native, "reasoning_effort_steering", None) or {}
        effort = steering.get("default")
        self.alpha = float(steering["alpha"][effort]) if effort is not None else 0.0
        self.streams = [
            ckpt.embed(seq)
            .to(device=device, dtype=torch.bfloat16)
            .unsqueeze(2)
            .expand(-1, -1, native.raon_mhc_streams, -1)
            .contiguous()
            for seq in seqs
        ]
        self.record = {
            "texts": c["texts"],
            "sha256": {name: data.sha256(path / f"{name}.txt") for name in c["texts"]},
            "tokens": tokens,
            "seq": c["seq"],
            "sequences": len(seqs),
            "act_order": True,
            "min_expert_rows": self.min_rows,
            "moe_backend": "dequantize",
            "reasoning_effort": effort,
        }

    def layer(self, layer, raw, projections, sites):
        state = {}
        for name in layer.state_dict():
            weight = _weight(raw, name, self.device)
            if name in projections:
                weight = weight.bfloat16()
            state[name] = weight.to(self.device)
        layer.load_state_dict(state, assign=True, strict=True)
        layer.eval()
        if layer.is_moe:
            layer.moe.use_native_mxfp8 = False
            if hasattr(layer.moe, "reasoning_effort_steering"):
                layer.effort_alpha = self.alpha
        return collect_hessians(layer, self.hf, self.streams, sites)

    def head(self, norm_weight, native):
        norm = self.hf.Raon1MiniRMSNorm(native.hidden_size, native.rms_norm_eps)
        norm.load_state_dict({"weight": norm_weight.to(self.device)}, assign=True)
        stats = Hessian(native.hidden_size)
        for stream in self.streams:
            stats.add(norm(stream.float().mean(2).to(stream.dtype)))
        return stats.get()


def _pad_rows(w):
    # RDA's write and erase projections have 40 rows. Finish the last BFP block with zeros.
    n = -w.shape[0] % 16
    return pad(w, (0, 0, 0, n)) if n else w


def _round_bf16(w, fmt, prep, method, bfp8, device):
    if fmt == "bf16":
        return w.to(device="cpu", dtype=torch.bfloat16)
    out = torch.empty(w.shape, dtype=torch.bfloat16, device="cpu")
    for dest, rows in zip(out.split(MATRIX_ROWS), w.split(MATRIX_ROWS), strict=True):
        x = _pad_rows(rows.to(device=device, dtype=torch.float32))
        q = round_matrix(x, fmt, prep, method, bfp8)
        dest.copy_(q[: len(rows)].bfloat16())
    return out


def verify_grids(out, manifest, index, device="cpu"):
    """Re-read each declared BFP matrix from its safetensors file and require exact grid values."""
    by_shard = {}
    declared = packed.declared_tensors(manifest, index)
    for name, fmt in declared:
        by_shard.setdefault(index[name], []).append((name, fmt))
    for shard, keys in by_shard.items():
        with safe_open(str(Path(out) / shard), framework="pt", device="cpu") as f:
            for name, fmt in keys:
                w = f.get_slice(name)
                shape = w.get_shape()
                if w.get_dtype() != "BF16" or len(shape) != 2:
                    raise ValueError(f"{name}: expected a BF16 matrix in {shard}")
                for start in range(0, shape[0], MATRIX_ROWS):
                    rows = _pad_rows(w[start : start + MATRIX_ROWS].to(device))
                    if not on_grid(rows, fmt):
                        raise ValueError(f"{name}: off the {fmt} grid in {shard}")
    return len(declared)


def _save(out, shard, tensors, index):
    for name, t in tensors.items():
        if name.endswith(SCALE) or t.dtype not in (torch.bfloat16, torch.float32):
            raise ValueError(f"{name}: Raon exports only BF16 or FP32 tensors")
    save_file(
        {name: t.contiguous() for name, t in tensors.items()}, str(out / shard), {"format": "pt"}
    )
    index.update(dict.fromkeys(tensors, shard))


def _convert_layer(raw, formats, sites, stats, variant, min_rows, device, method, bfp8):
    preps, rows = {}, {}
    remaining = Counter(sites.values())
    records = {}
    for name, fmt in formats.items():
        record = {"format": fmt, "online": False}
        records[name.removesuffix(".weight")] = record
        site = sites.get(name)
        if site is not None and site not in preps:
            hessian = stats.pop(site, None)
            rows[site] = n = hessian.n if hessian is not None else 0
            if EXPERT.fullmatch(site) and n < min_rows:
                preps[site] = None
            elif n == 0:
                raise ValueError(f"Raon GPTQ: no calibration rows for {site}")
            else:
                preps[site] = gptq_prep(hessian.get(), act_order=True, damp=variant.damp)
        if site is not None and preps[site] is None:
            record.update(rounding="rtn", calibration_rows=rows[site], fallback="too_few_rows")
        if fmt != "bf16" or name + SCALE in raw:
            w = _weight(raw, name, device)
            raw[name] = _round_bf16(w, fmt, preps.get(site), method, bfp8, device)
        if site is not None:
            remaining[site] -= 1
            if not remaining[site]:
                del preps[site], rows[site]
    return records


@torch.no_grad()
def export_raon1(
    cfg, model_dir, out_dir, spec, device, data_dir, method, bfp8, manifest_format, source_revision
):
    src, out = Path(model_dir), Path(out_dir)
    tc = json.loads((src / "config.json").read_text())
    if tc.get("model_type") != FAMILY.name or tc.get("tie_word_embeddings"):
        raise ValueError("expected an untied Raon-1-mini checkpoint")
    quant = tc.pop("quantization_config", None) or {}
    if quant.get("quant_method") != "mxfp8":
        raise ValueError("expected Raon-1-mini's upstream MXFP8 checkpoint")
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"{out}: the output directory is not empty")

    variant = parse(spec, FAMILY, cfg["quant"]["damp"])
    n_layers = tc["num_hidden_layers"]
    if any(variant.of("router", i) != "bf16" for i in range(n_layers)):
        raise ValueError("Raon-1-mini routing weights keep their stored precision")
    variant.fmt.pop("ab")
    native = FAMILY.config(src)
    hf = load_modeling(src, native)
    ckpt = Checkpoint(src, FAMILY.prefix)
    cal = Calibration(cfg, native, hf, ckpt, device, data_dir) if variant.gptq else None
    head, norm = "lm_head.weight", "model.norm.weight"
    manifest = {
        "layers": {},
        "layer_prefix": LAYER_PREFIX,
        "family": FAMILY.name,
        "model": cfg["model"]["name"],
        "variant": variant.tag(),
        "online_block": 0,
        "online_signs": None,
        "lm_head": variant.of("lm_head"),
        **rounding_record(variant, method, bfp8),
    }
    if manifest_format >= 2:
        manifest["lm_head_tensor"] = head
    if source_revision:
        manifest["source_revision"] = source_revision
    if cal is not None:
        manifest["calibration"] = cal.record

    out.mkdir(parents=True, exist_ok=True)
    index = {}
    start = time.monotonic()
    with torch.device(device):
        for i in range(n_layers):
            with torch.device("meta"):
                layer = hf.Raon1MiniDecoderLayer(native, i)
            raw = _read_layer(ckpt, layer, i)
            projections = {
                name: proj
                for name in raw
                if name.endswith(".weight") and (proj := projection(name.removesuffix(".weight")))
            }
            formats = {name: variant.of(proj.group, i) for name, proj in projections.items()}
            sites = {
                name: projections[name].site
                for name, fmt in formats.items()
                if cal is not None and uses_gptq(fmt, bfp8)
            }
            stats = cal.layer(layer, raw, projections, set(sites.values())) if cal else {}
            del layer
            records = _convert_layer(
                raw,
                formats,
                sites,
                stats,
                variant,
                cal.min_rows if cal else 1,
                device,
                method,
                bfp8,
            )
            tensors = {
                f"{LAYER_PREFIX}{i}.{name}": t
                for name, t in raw.items()
                if not name.endswith(SCALE)
            }
            _save(out, f"layers-{i:02d}.safetensors", tensors, index)
            manifest["layers"][str(i)] = records
            del raw, tensors, stats
            fallbacks = sum("fallback" in rec for rec in records.values())
            print(
                f"layer {i}: {fallbacks} matrices fell back to RTN, {time.monotonic() - start:.0f} s",
                flush=True,
            )

        fmt = manifest["lm_head"]
        norm_weight = ckpt.get(norm)
        prep = (
            gptq_prep(cal.head(norm_weight, native), act_order=True, damp=variant.damp)
            if cal is not None and uses_gptq(fmt, bfp8)
            else None
        )
        del cal
        w = _round_bf16(ckpt.get(head), fmt, prep, method, bfp8, device)
        _save(out, "head.safetensors", {head: w, norm: norm_weight}, index)
        del w

    rest = [name for name in ckpt.index if name not in index and not name.startswith(LAYER_PREFIX)]
    _save(out, "rest.safetensors", ckpt._read(rest), index)
    expected = {name for name in ckpt.index if not name.endswith(SCALE)}
    if index.keys() != expected:
        raise ValueError(f"Raon export did not write {sorted(expected - index.keys())[:3]}")
    count = verify_grids(out, manifest, index, device)

    for name in (
        "configuration_raon1_mini.py",
        "modeling_raon1_mini.py",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "generation_config.json",
        "chat_template.jinja",
    ):
        if (src / name).is_file():
            shutil.copyfile(src / name, out / name)
    (out / "config.json").write_text(json.dumps(tc, indent=2) + "\n")
    (out / packed.INDEX).write_text(
        json.dumps({"metadata": {"quant4": variant.tag()}, "weight_map": index}, indent=1) + "\n"
    )
    (out / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"{out}: {count} matrices verified on disk, {time.monotonic() - start:.0f} s", flush=True)
    return out
