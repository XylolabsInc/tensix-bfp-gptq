# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Stream Raon-1-mini's MXFP8 source into a BF16 checkpoint on the Tensix grids."""

import json
import re
import shutil
import sys
import time
from bisect import bisect_left
from collections import Counter
from importlib import import_module
from pathlib import Path
from random import Random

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
PRIOR_SEED = 0
DEFAULT_PRIOR_WEIGHT = 128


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


def _down_input(hf, expert, rows):
    # Routed experts call F.linear directly. Reuse the upstream GLU with their original weights.
    return hf.situ_glu(
        hf.routed_linear(expert.gate_proj, rows),
        hf.routed_linear(expert.up_proj, rows),
        expert.gate_beta,
        expert.value_beta,
    ).to(rows.dtype)


def _prior_indices(streams, count):
    """Sample token positions without replacement across sequences before routing."""
    sizes = [stream.shape[0] * stream.shape[1] for stream in streams]
    total = sum(sizes)
    indices = sorted(Random(PRIOR_SEED).sample(range(total), min(count, total)))
    offset = first = 0
    for size in sizes:
        end = offset + size
        stop = bisect_left(indices, end, lo=first)
        yield [index - offset for index in indices[first:stop]]
        offset, first = end, stop


def _row_mean(rows):
    stats = Hessian(rows.shape[-1], dtype=torch.float32)
    stats.add(rows)
    return stats.get()


class _ExpertHessian:
    """An expert's blended second moment and the counts recorded in the manifest."""

    def __init__(self, own, prior, prior_rows, weight):
        self.n = own.n if own is not None else 0
        self.prior_rows = prior_rows
        self.prior_weight = weight
        # Hessian.get() already divides the Gram sum by its row count.
        self.mean = prior if not self.n else own.get().lerp_(prior, weight / (self.n + weight))

    def get(self):
        return self.mean


def _apply_expert_prior(hessians, expert_sites, hf, sample, weight):
    input_prior = None
    for site, (expert, down) in expert_sites.items():
        if down:
            prior = _row_mean(_down_input(hf, expert, sample))
        else:
            if input_prior is None:
                input_prior = _row_mean(sample)
            prior = input_prior
        hessians[site] = _ExpertHessian(hessians.get(site), prior, len(sample), weight)


def collect_hessians(
    layer, hf, streams, sites, *, device="cpu", prior_rows=0, prior_weight=DEFAULT_PRIOR_WEIGHT
):
    """Advance CPU calibration streams one sequence at a time and record projection inputs."""
    hessians = {}

    def hook(site, expert, down):
        def record(module, args):
            rows = args[0]
            if down:
                rows = _down_input(hf, module, rows)
            if site not in hessians:
                # Keep the published, prior-free recipe's float64 accumulation.
                dtype = torch.float32 if expert and prior_rows else torch.float64
                hessians[site] = Hessian(rows.shape[-1], dtype=dtype)
            hessians[site].add(rows)

        return record

    expert_sites, sampled = {}, []
    handles = []
    try:
        for site in sorted(sites):
            expert = EXPERT.fullmatch(site)
            module = layer.get_submodule(expert[1] if expert else site)
            down = expert is not None and expert[2] == "down_proj"
            if expert:
                expert_sites[site] = (module, down)
            handles.append(module.register_forward_pre_hook(hook(site, expert, down)))
        if prior_rows and expert_sites:
            indices = _prior_indices(streams, prior_rows)

            def sample_inputs(_module, args):
                if picked := next(indices):
                    rows = args[0].flatten(0, -2)
                    sampled.append(rows[picked])

            handles.append(layer.moe.register_forward_pre_hook(sample_inputs))
        for j, stream in enumerate(streams):
            # Each sequence is unpadded and starts without cached tokens. MLA applies causality.
            streams[j] = layer(
                stream.to(device), attention_mask=None, token_mask=None, cache=None
            ).cpu()
    finally:
        for handle in handles:
            handle.remove()
    if prior_rows and expert_sites:
        if not sampled:
            raise ValueError("Raon GPTQ: no MoE input rows for the prior")
        sample = torch.cat(sampled)
        sampled.clear()
        _apply_expert_prior(hessians, expert_sites, hf, sample, prior_weight)
    return hessians


class Calibration:
    def __init__(self, cfg, native, hf, ckpt, device, data_dir):
        c = cfg["calib"]
        self.prior_rows = c.get("prior_rows", 0)
        self.prior_weight = c.get("prior_weight", DEFAULT_PRIOR_WEIGHT)
        if type(self.prior_rows) is not int or self.prior_rows < 0:
            raise ValueError("[calib] prior_rows must be a nonnegative integer")
        if self.prior_rows and (
            type(self.prior_weight) not in (int, float) or not 0 < self.prior_weight < float("inf")
        ):
            raise ValueError("[calib] prior_weight must be positive and finite")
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
            .to(device="cpu", dtype=torch.bfloat16)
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
        if self.prior_rows:
            self.record.update(
                prior_rows=self.prior_rows, prior_weight=self.prior_weight, prior_seed=PRIOR_SEED
            )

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
        return collect_hessians(
            layer,
            self.hf,
            self.streams,
            sites,
            device=self.device,
            prior_rows=self.prior_rows,
            prior_weight=self.prior_weight,
        )

    def head(self, norm_weight, native):
        norm = self.hf.Raon1MiniRMSNorm(native.hidden_size, native.rms_norm_eps)
        norm.load_state_dict({"weight": norm_weight.to(self.device)}, assign=True)
        stats = Hessian(native.hidden_size)
        for stream in self.streams:
            stream = stream.to(self.device)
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
    preps, site_records = {}, {}
    remaining = Counter(sites.values())
    records = {}
    for name, fmt in formats.items():
        record = {"format": fmt, "online": False}
        records[name.removesuffix(".weight")] = record
        site = sites.get(name)
        if site is not None and site not in preps:
            hessian = stats.pop(site, None)
            n = hessian.n if hessian is not None else 0
            has_prior = isinstance(hessian, _ExpertHessian)
            site_record = site_records[site] = {}
            if has_prior:
                site_record.update(
                    calibration_rows=n,
                    prior_rows=hessian.prior_rows,
                    prior_weight=hessian.prior_weight,
                )
            if not has_prior and EXPERT.fullmatch(site) and n < min_rows:
                preps[site] = None
                site_record.update(rounding="rtn", calibration_rows=n, fallback="too_few_rows")
            elif not has_prior and n == 0:
                raise ValueError(f"Raon GPTQ: no calibration rows for {site}")
            else:
                preps[site] = gptq_prep(hessian.get(), act_order=True, damp=variant.damp)
        if fmt != "bf16" or name + SCALE in raw:
            w = _weight(raw, name, device)
            raw[name] = _round_bf16(w, fmt, preps.get(site), method, bfp8, device)
        if site is not None:
            record.update(site_records[site])
            remaining[site] -= 1
            if not remaining[site]:
                del preps[site], site_records[site]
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
