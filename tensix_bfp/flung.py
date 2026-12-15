# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""FLUNG-8B (FlungModel) denoising-trajectory calibration and BFP export.

Quantizes all 210 2D linear weights (204 trunk matrices across 34 FlungBlocks + 6 conditioning and
flow-velocity matrices) using block-16 shared-exponent search, Full-Hessian OBS, and Jacobi
coordinate descent with strict monotonic acceptance onto exact bfloat8_b / bfloat4_b grids.
"""

import json
import re
import shutil
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .bfp import bfp, bfp_forced, bfp_weight, on_grid, parse_fmt
from .gptq import Hessian, gptq, gptq_prep, gptq_search

CONDITIONING_LINEARS = frozenset(
    {
        "self_cond_proj.weight",
        "time_embed.mlp.in_layer.weight",
        "time_embed.mlp.out_layer.weight",
        "ref_time_embed.mlp.in_layer.weight",
        "ref_time_embed.mlp.out_layer.weight",
        "flow_velocity_head.weight",
    }
)

_TRUNK_RE = re.compile(r"^blocks\.(\d+)\.(mod[12]\.lin|attn\.(?:qkv|proj)|mlp\.[02])\.weight$")

P2_PARETO_BFP8_LAYERS = frozenset({0, 1, 4, 31, 32, 33})
FLUNG_VARIANTS = ("bfp8", "bfp4", "p2_pareto")

COPY_FILES = (
    "config.json",
    "configuration_flung.py",
    "modeling_flung.py",
    "generation_flung.py",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "LICENSE",
    "NOTICE_TOKENIZER",
)

DEFAULT_TIMESTEPS = (0.05, 0.25, 0.5, 0.75, 0.95)


def classify_matrix(name, variant, *, bfp8_mlp_layers=P2_PARETO_BFP8_LAYERS):
    """Return ('bfp4'|'bfp8') for a FLUNG quantized linear weight, else None.

    Variants:
    - 'bfp8': all 204 trunk matrices + 6 conditioning linears in bfloat8_b.
    - 'bfp4': all 204 trunk matrices in bfloat4_b + 6 conditioning linears in bfloat8_b.
    - 'p2_pareto': hybrid precision keeping attention, modulation, conditioning, and sensitive
      layers' MLPs (bfp8_mlp_layers, default {0, 1, 4, 31, 32, 33}) in bfloat8_b while
      quantizing the remaining layers' MLPs (mlp.0, mlp.2) to bfloat4_b.
    """
    if variant not in FLUNG_VARIANTS:
        raise ValueError(f"FLUNG variants are {', '.join(FLUNG_VARIANTS)}, got {variant!r}")
    if name in CONDITIONING_LINEARS:
        return "bfp8"
    match = _TRUNK_RE.match(name)
    if match:
        if variant != "p2_pareto":
            return variant
        layer_idx = int(match.group(1))
        proj = match.group(2)
        if proj.startswith("mlp.") and layer_idx not in bfp8_mlp_layers:
            return "bfp4"
        return "bfp8"
    return None


def ttnn_format_name(fmt):
    """Map short format name ('bfp4', 'bfp8') to TT-NN dtype string."""
    return {"bfp4": "bfloat4_b", "bfp8": "bfloat8_b"}[fmt]


def _jacobi_refine(w, q_init, h, mant_bits, *, sweeps=4, shifts=(-1, 0)):
    """Jacobi / block-16 coordinate descent refinement under Gram H with strict monotonic check."""
    wf = w.float()
    out_dim, in_dim = wf.shape
    g = h.float().to(wf.device)
    g_diag = torch.diag(g).clamp(min=1e-12)

    def block_loss(q_mat):
        diff = q_mat - wf
        return ((diff @ g) * diff).sum(dim=1).reshape(-1, 16).sum(dim=1)

    q_best = q_init.float().clone()
    best_loss = block_loss(q_best)
    q = q_best.clone()
    rg = (wf - q) @ g
    n_blocks = out_dim // 16
    for _ in range(sweeps):
        # Simultaneous Jacobi target computation, then exact block-16 snap per column.
        targets = q + rg / g_diag.unsqueeze(0)
        q_next = torch.empty_like(q)
        for j in range(in_dim):
            col_blocks = targets[:, j].reshape(n_blocks, 16)
            exp = (col_blocks.view(torch.int32) >> 23) & 0xFF
            shared = exp.amax(dim=1, keepdim=True)
            best_col = None
            best_err = None
            for shift in shifts:
                if shift == 0:
                    cand = bfp(col_blocks, mant_bits, block=16)
                else:
                    e = (shared + shift).clamp(min=1, max=254)
                    cand = bfp_forced(col_blocks, e.expand_as(col_blocks), mant_bits)
                    cand = torch.where(
                        (exp == 0) | (shared + shift <= 0), torch.zeros_like(cand), cand
                    )
                    cand = bfp(cand, mant_bits, block=16)
                err = (cand - col_blocks).pow(2).sum(dim=1, keepdim=True)
                if best_col is None:
                    best_col, best_err = cand, err
                else:
                    take = err < best_err
                    best_col = torch.where(take, cand, best_col)
                    best_err = torch.where(take, err, best_err)
            q_next[:, j] = best_col.reshape(out_dim)
        cand_loss = block_loss(q_next)
        improve = cand_loss < best_loss
        if not torch.any(improve):
            break
        mask = improve.repeat_interleave(16).unsqueeze(1)
        q = torch.where(mask, q_next, q)
        best_loss = torch.where(improve, cand_loss, best_loss)
        rg = (wf - q) @ g
    return q


def quantize_flung_weight(w, fmt, h=None, *, damp=0.01, jacobi_sweeps=4):
    """Quantize a FLUNG [out, in] weight with Full-Hessian OBS + shared-exp search + Jacobi CD."""
    _, mant_bits, _ = parse_fmt(fmt)
    wf = w.float()
    out_dim, in_dim = wf.shape
    if out_dim % 16 != 0:
        raise ValueError(f"FLUNG linear output width {out_dim} must be a multiple of 16")
    if h is None:
        h = (wf.T @ wf) / max(out_dim, 1)
        scale = torch.diag(h).mean().clamp(min=1e-12)
        h.diagonal().add_(damp * scale)
    else:
        h = h.float().to(wf.device)
        scale = torch.diag(h).mean().clamp(min=1e-12)
        h = h + torch.eye(in_dim, device=wf.device, dtype=torch.float32) * (damp * scale)

    prep = gptq_prep(h, act_order=True, damp=damp)
    if fmt == "bfp4":
        q_obs = gptq_search(wf, prep)
    else:
        q_obs = gptq(wf, None, fmt, prep=prep)[0]
    q_rtn = bfp_weight(wf, mant_bits)

    def block_loss(q_mat):
        diff = q_mat - wf
        return ((diff @ h) * diff).sum(dim=1).reshape(-1, 16).sum(dim=1)

    keep_obs = (block_loss(q_obs) < block_loss(q_rtn)).repeat_interleave(16).unsqueeze(1)
    q_seed = torch.where(keep_obs, q_obs, q_rtn)
    q_ref = _jacobi_refine(wf, q_seed, h, mant_bits, sweeps=jacobi_sweeps)
    q_bf16 = q_ref.to(torch.bfloat16)
    assert on_grid(q_bf16, fmt), f"FLUNG weight failed {fmt} grid check"
    return q_bf16


def collect_trajectory_hessians(model, token_batches, *, timesteps=DEFAULT_TIMESTEPS, seed=1973):
    """Collect per-linear input Gram matrices H = X^T X over real denoising trajectories.

    Runs forward passes across t in timesteps (with t_ref and self-conditioning enabled) and
    records inputs to every quantized nn.Linear submodule.
    """
    hessians = {}
    hooks = []

    def make_hook(weight_name):
        def _hook(_mod, inputs):
            x = inputs[0].detach()
            if weight_name not in hessians:
                hessians[weight_name] = Hessian(x.shape[-1])
            hessians[weight_name].add(x.cpu())

        return _hook

    for mod_name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear):
            wname = f"{mod_name}.weight"
            if classify_matrix(wname, "bfp4") is not None:
                hooks.append(mod.register_forward_pre_hook(make_hook(wname)))

    device = next(model.parameters()).device
    gen = torch.Generator(device=device).manual_seed(seed)
    try:
        with torch.no_grad():
            for ids in token_batches:
                ids = ids.to(device=device, dtype=torch.long)
                if ids.ndim == 1:
                    ids = ids.unsqueeze(0)
                x0 = model.clean_state_from_ids(ids)
                hint = torch.zeros_like(x0)
                for idx, t_val in enumerate(timesteps):
                    t_next = timesteps[idx + 1] if idx + 1 < len(timesteps) else 0.01
                    eps = torch.randn(x0.shape, device=device, dtype=x0.dtype, generator=gen)
                    x_t = (1.0 - t_val) * x0 + t_val * eps
                    sigma = torch.full(ids.shape, float(t_val), device=device, dtype=torch.float32)
                    t_ref = torch.full(ids.shape, float(t_next), device=device, dtype=torch.float32)
                    out = model(
                        x_t,
                        sigma,
                        self_cond=hint if getattr(model, "self_conditioning", False) else None,
                        t_ref=t_ref if getattr(model, "flow_map", False) else None,
                        return_flow=bool(getattr(model, "flow_map", False)),
                    )
                    logits = out[0] if isinstance(out, tuple) else out
                    if hasattr(model, "expected_state_from_logits"):
                        hint = model.expected_state_from_logits(logits, temperature=0.3).to(
                            x0.dtype
                        )
    finally:
        for h in hooks:
            h.remove()
    return {k: v.get() for k, v in hessians.items()}


def _load_weight_map(src):
    index = src / "model.safetensors.index.json"
    if index.is_file():
        return json.loads(index.read_text())["weight_map"]
    single = src / "model.safetensors"
    if single.is_file():
        with safe_open(str(single), framework="pt") as handle:
            return dict.fromkeys(handle.keys(), "model.safetensors")
    raise FileNotFoundError(f"{src}: missing model.safetensors.index.json or model.safetensors")


def export_flung(cfg, model_dir, out_dir, variant, device="cpu", hessians=None):
    """Export FLUNG-8B weights into bfp8, bfp4, or p2_pareto with tensor-level quant4.json formats."""
    if variant not in FLUNG_VARIANTS:
        raise ValueError(f"FLUNG variants are {', '.join(FLUNG_VARIANTS)}, got {variant!r}")
    src = Path(model_dir)
    config = json.loads((src / "config.json").read_text())
    if config.get("model_type") != "flung":
        raise ValueError(f"{src}: expected model_type='flung', got {config.get('model_type')!r}")
    out = Path(out_dir)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out}: the output directory is not empty")
    out.mkdir(parents=True, exist_ok=True)

    qcfg = cfg.get("quant", {})
    damp = float(qcfg.get("damp", 0.01))
    sweeps = int(qcfg.get("jacobi_sweeps", 4))
    bfp8_mlp_layers = frozenset(int(i) for i in qcfg.get("bfp8_mlp_layers", P2_PARETO_BFP8_LAYERS))
    weight_map = _load_weight_map(src)
    shards = sorted(set(weight_map.values()))
    hessians = hessians or {}

    formats = {}
    out_weight_map = {}
    t0 = time.monotonic()
    torch.set_grad_enabled(False)
    for shard in shards:
        tensors = {}
        with safe_open(str(src / shard), framework="pt") as handle:
            for name in handle.keys():  # noqa: SIM118
                value = handle.get_tensor(name)
                fmt = classify_matrix(name, variant, bfp8_mlp_layers=bfp8_mlp_layers)
                if fmt is not None and value.ndim == 2:
                    q = quantize_flung_weight(
                        value.to(device), fmt, hessians.get(name), damp=damp, jacobi_sweeps=sweeps
                    )
                    tensors[name] = q.cpu().contiguous()
                    formats[name] = ttnn_format_name(fmt)
                else:
                    tensors[name] = value.contiguous()
                out_weight_map[name] = shard
        save_file(tensors, str(out / shard), metadata={"format": "pt"})

    if len(shards) > 1 or (src / "model.safetensors.index.json").is_file():
        (out / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {"quant4": variant}, "weight_map": out_weight_map}, indent=2)
            + "\n"
        )
    manifest = {
        "upstream_repo": cfg["model"].get("upstream", "black-forest-labs/flung-8b"),
        "variant": variant,
        "method": "block-16 shared-exponent search + Full-Hessian OBS + Jacobi CD",
        "quantized_tensors": len(formats),
        "formats": formats,
        "wall_s": round(time.monotonic() - t0, 2),
    }
    if variant == "p2_pareto":
        manifest["bfp8_mlp_layers"] = sorted(bfp8_mlp_layers)
    (out / "quant4.json").write_text(json.dumps(manifest, indent=2) + "\n")
    for filename in COPY_FILES:
        if (src / filename).is_file():
            shutil.copyfile(src / filename, out / filename)
    return out
