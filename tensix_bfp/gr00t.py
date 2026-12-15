# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""GR00T-N1.7-3B, GR00T-N1.6-3B, GR00T-N1.5-3B, and GR00T-N1-2B calibration and BFP export.

Identifies all quantized 2D transformer linear matrices across the vision encoder, language
backbone, optional VL self-attention bridge, and flow-matching DiT action head, calibrates them
onto exact block-16 shared-exponent bfloat8_b or bfloat4_b grids using shared-exponent shift
search and Spectral-Gram Coordinate Descent with strict per-block monotonic acceptance against
RTN, and writes sharded safetensors, model.safetensors.index.json, quant4.json, quant_report.json
and MANIFEST.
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

from .bfp import bfp, bfp_forced, bfp_weight, on_grid, parse_fmt, quantize

VISUAL_PREFIX = "backbone.model.model.visual."
LANGUAGE_PREFIX = "backbone.model.model.language_model."
VL_SA_PREFIX = "action_head.vl_self_attention.transformer_blocks."
DIT_PREFIX = "action_head.model.transformer_blocks."

GR00T_ARCHES = ("n1.7-3b", "n1.6-3b", "n1.5-3b", "n1-2b")

_PATTERNS = (
    (
        "vision_encoder",
        re.compile(
            r"^backbone\.model\.model\.visual\.(?:"
            r"blocks\.\d+\.(?:attn\.(?:qkv|proj)|mlp\.linear_fc[12])|"
            r"(?:merger|deepstack_merger_list\.\d+)\.linear_fc[12]"
            r")\.weight$"
        ),
    ),
    (
        "vision_encoder",
        re.compile(
            r"^backbone\.(?:model|eagle_model)\.(?:"
            r"vision_model\.vision_model\.encoder\.layers\.\d+\.(?:"
            r"self_attn\.(?:[qkv]_proj|out_proj)|mlp\.fc[12]"
            r")|"
            r"mlp1\.[013]"
            r")\.weight$"
        ),
    ),
    (
        "language_backbone",
        re.compile(
            r"^backbone\.(?:model\.model|model|eagle_model)\.language_model\.(?:model\.)?layers\.\d+\.(?:"
            r"self_attn\.[qkvo]_proj|"
            r"mlp\.(?:gate|up|down)_proj"
            r")\.weight$"
        ),
    ),
    (
        "language_backbone",
        re.compile(r"^backbone\.linear\.weight$"),
    ),
    (
        "vl_self_attention",
        re.compile(
            r"^action_head\.vl_self_attention\.transformer_blocks\.\d+\.(?:"
            r"attn1\.(?:to_[qkv]|to_out\.0)|"
            r"ff\.net\.(?:0\.proj|2)"
            r")\.weight$"
        ),
    ),
    (
        "dit_action_head",
        re.compile(
            r"^action_head\.model\.transformer_blocks\.\d+\.(?:"
            r"attn1\.(?:to_[qkv]|to_out\.0)|"
            r"ff\.net\.(?:0\.proj|2)"
            r")\.weight$"
        ),
    ),
)

_LANG_LAYER_RE = re.compile(
    r"^backbone\.(?:model\.model|model|eagle_model)\.language_model\.(?:model\.)?layers\.(\d+)\.(.+)\.weight$"
)

SUBSYSTEMS = ("vision_encoder", "language_backbone", "vl_self_attention", "dit_action_head")
DEFAULT_SHIFTS = (-2, -1, 0, 1)
DEFAULT_SWEEPS = 4
COPY_FILES = (
    "config.json",
    "embodiment_id.json",
    "statistics.json",
    "processor_config.json",
    "LICENSE",
    "NOTICE",
)


def classify_matrix(name):
    """Return the GR00T subsystem for a quantized 2D transformer linear, else None."""
    for subsystem, pattern in _PATTERNS:
        if pattern.match(name):
            return subsystem
    return None


def _snap_block_col(col_blocks, mant_bits, shifts):
    """Quantize [B, 16] blocks trying each shared-exponent shift and keeping the closest exact grid."""
    exp = (col_blocks.view(torch.int32) >> 23) & 0xFF
    shared = exp.amax(dim=1, keepdim=True)
    best = None
    best_err = None
    for shift in shifts:
        if shift == 0:
            cand = bfp(col_blocks, mant_bits, block=16)
        else:
            e = (shared + shift).clamp(min=1, max=254)
            cand = bfp_forced(col_blocks, e.expand_as(col_blocks), mant_bits)
            cand = torch.where((exp == 0) | (shared + shift <= 0), torch.zeros_like(cand), cand)
            # Re-snap through bfp() so the stored values are bit-exact under TT-NN's host packer.
            cand = bfp(cand, mant_bits, block=16)
        err = (cand - col_blocks).pow(2).sum(dim=1, keepdim=True)
        if best is None:
            best, best_err = cand, err
        else:
            take = err < best_err
            best = torch.where(take, cand, best)
            best_err = torch.where(take, err, best_err)
    return best


def _spectral_gram(w, damp=0.01):
    """Build a damped positive-definite input Gram matrix [in, in] from the weight spectrum."""
    out_dim, in_dim = w.shape
    gram = (w.T @ w) / max(out_dim, 1)
    scale = torch.diag(gram).mean().clamp(min=1e-12)
    gram.diagonal().add_(damp * scale)
    return gram


def _block_losses(w, q, gram):
    """Per-block-of-16 weighted quadratic loss trace((Q_b - W_b) G (Q_b - W_b)^T)."""
    diff = q - w
    row_loss = ((diff @ gram) * diff).sum(dim=1)
    return row_loss.reshape(-1, 16).sum(dim=1)


def _output_metrics(w, q, gram):
    """Weighted output PCC and relative L2 under Gram G using its Cholesky factor."""
    chol = torch.linalg.cholesky(gram)
    y_ref = (w @ chol).double().flatten()
    y_hat = (q @ chol).double().flatten()
    a = y_ref - y_ref.mean()
    b = y_hat - y_hat.mean()
    denom = (a.norm() * b.norm()).clamp(min=1e-30)
    pcc = float((a @ b) / denom)
    rel_l2 = float((y_hat - y_ref).norm() / y_ref.norm().clamp(min=1e-30))
    return pcc, rel_l2


def calibrate_matrix(w, fmt, gram=None, *, shifts=DEFAULT_SHIFTS, sweeps=DEFAULT_SWEEPS, damp=0.01):
    """Calibrate a [out, in] matrix onto fmt using shift search + Spectral-Gram CD vs RTN.

    Guarantees strict per-block-of-16 monotonic acceptance against RTN and exact grid membership.
    Returns (quantized_bf16, metrics_dict).
    """
    kind, mant_bits, _ = parse_fmt(fmt)
    if kind == "bf16":
        q = quantize(w, fmt).to(torch.bfloat16)
        return q, {
            "won": True,
            "out_pcc_rtn": 1.0,
            "out_pcc_opt": 1.0,
            "out_l2_rtn": 0.0,
            "out_l2_opt": 0.0,
            "wloss_drop_pct": 0.0,
        }
    wf = w.float()
    out_dim, in_dim = wf.shape
    if out_dim % 16 != 0:
        raise ValueError(f"GR00T BFP matrix output width {out_dim} must be a multiple of 16")
    g = _spectral_gram(wf, damp=damp) if gram is None else gram.float().to(wf.device)
    g_diag = torch.diag(g).clamp(min=1e-12)
    q_rtn = bfp_weight(wf, mant_bits)
    loss_rtn = _block_losses(wf, q_rtn, g)

    q = q_rtn.clone()
    residual = wf - q  # W - Q
    # Maintain R_G = (W - Q) @ G incrementally: O(out * in) per sweep instead of O(out * in^2).
    rg = residual @ g
    n_blocks = out_dim // 16
    for _ in range(sweeps):
        for j in range(in_dim):
            old_col = q[:, j].clone()
            target = old_col + rg[:, j] / g_diag[j]
            new_col = _snap_block_col(target.reshape(n_blocks, 16), mant_bits, shifts).reshape(
                out_dim
            )
            delta = new_col - old_col
            if torch.any(delta != 0):
                q[:, j] = new_col
                rg -= delta.unsqueeze(1) * g[j].unsqueeze(0)

    loss_opt = _block_losses(wf, q, g)
    # Strict per-block monotonic acceptance vs RTN
    keep_opt = (loss_opt < loss_rtn).repeat_interleave(16).unsqueeze(1)
    q_final = torch.where(keep_opt, q, q_rtn)
    q_bf16 = q_final.to(torch.bfloat16)
    assert on_grid(q_bf16, fmt), f"calibrated matrix left the {fmt} grid"

    loss_final = _block_losses(wf, q_bf16.float(), g)
    total_rtn = float(loss_rtn.sum().item())
    total_opt = float(loss_final.sum().item())
    drop_pct = 100.0 * (total_rtn - total_opt) / max(total_rtn, 1e-30) if total_rtn > 0 else 0.0
    pcc_rtn, l2_rtn = _output_metrics(wf, q_rtn, g)
    pcc_opt, l2_opt = _output_metrics(wf, q_bf16.float(), g)
    return q_bf16, {
        "won": total_opt <= total_rtn + 1e-12,
        "out_pcc_rtn": round(pcc_rtn, 6),
        "out_pcc_opt": round(pcc_opt, 6),
        "out_l2_rtn": round(l2_rtn, 6),
        "out_l2_opt": round(l2_opt, 6),
        "wloss_drop_pct": round(max(0.0, drop_pct), 4),
    }


def _summarize(records):
    n = len(records)
    if n == 0:
        return {"n_tensors": 0, "wins": 0}
    return {
        "n_tensors": n,
        "wins": sum(1 for r in records if r["won"]),
        "min_out_pcc_rtn": round(min(r["out_pcc_rtn"] for r in records), 6),
        "min_out_pcc_opt": round(min(r["out_pcc_opt"] for r in records), 6),
        "mean_out_pcc_rtn": round(sum(r["out_pcc_rtn"] for r in records) / n, 6),
        "mean_out_pcc_opt": round(sum(r["out_pcc_opt"] for r in records) / n, 6),
        "mean_out_l2_rtn": round(sum(r["out_l2_rtn"] for r in records) / n, 6),
        "mean_out_l2_opt": round(sum(r["out_l2_opt"] for r in records) / n, 6),
        "mean_wloss_drop_pct": round(sum(r["wloss_drop_pct"] for r in records) / n, 2),
    }


def _load_weight_map(src):
    index = src / "model.safetensors.index.json"
    if index.is_file():
        return json.loads(index.read_text())["weight_map"]
    single = src / "model.safetensors"
    if single.is_file():
        with safe_open(str(single), framework="pt") as handle:
            return dict.fromkeys(handle.keys(), "model.safetensors")
    raise FileNotFoundError(f"{src}: missing model.safetensors.index.json or model.safetensors")


def _write_manifest_file(out_dir):
    lines = []
    for path in sorted(out_dir.rglob("*")):
        if path.is_file() and path.name != "MANIFEST":
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            rel = path.relative_to(out_dir).as_posix()
            lines.append(f"{digest}  {rel}")
    (out_dir / "MANIFEST").write_text("\n".join(lines) + "\n")


_ARCH_MODEL_TYPES = {
    "n1.7-3b": ("Gr00tN1d7",),
    "n1.6-3b": ("Gr00tN1d6", "gr00t_n1_6", "gr00t_eagle"),
    "n1.5-3b": ("Gr00tN1d5", "gr00t_n1_5", "gr00t_eagle"),
    "n1-2b": ("GR00T_N1", "Gr00tN1", "gr00t_n1", "gr00t_eagle"),
}


def export_gr00t(cfg, model_dir, out_dir, variant, device="cpu"):
    """Calibrate and export a GR00T checkpoint (N1.7/N1.6/N1.5/N1-2B) into bfp8 or bfp4."""
    arch = cfg.get("model", {}).get("arch", "n1.7-3b")
    if arch not in _ARCH_MODEL_TYPES:
        raise ValueError(f"Unsupported GR00T arch {arch!r}; expected one of {GR00T_ARCHES}")
    if variant not in ("bfp8", "bfp4"):
        raise ValueError(f"{cfg['model']['name']} variants are bfp8 and bfp4, got {variant!r}")
    src = Path(model_dir)
    config = json.loads((src / "config.json").read_text())
    expected_types = _ARCH_MODEL_TYPES[arch]
    if config.get("model_type") not in expected_types:
        if len(expected_types) == 1:
            raise ValueError(
                f"{src}: expected model_type={expected_types[0]!r}, got {config.get('model_type')!r}"
            )
        raise ValueError(
            f"{src}: expected model_type in {expected_types}, got {config.get('model_type')!r}"
        )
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
    global_linears = {}
    all_formats = {}
    per_sub = {sub: [] for sub in SUBSYSTEMS}
    all_records = []
    out_weight_map = {}
    t0 = time.monotonic()

    torch.set_grad_enabled(False)
    for shard in shards:
        tensors = {}
        with safe_open(str(src / shard), framework="pt") as handle:
            for name in handle.keys():  # noqa: SIM118
                value = handle.get_tensor(name)
                sub = classify_matrix(name)
                if sub is not None and value.ndim == 2:
                    q, metrics = calibrate_matrix(
                        value.to(device), variant, shifts=shifts, sweeps=sweeps, damp=damp
                    )
                    tensors[name] = q.cpu().contiguous()
                    per_sub[sub].append(metrics)
                    all_records.append(metrics)
                    all_formats[name] = "bfloat4_b" if variant == "bfp4" else "bfloat8_b"
                    lang_m = _LANG_LAYER_RE.match(name)
                    if sub == "language_backbone" and lang_m is not None:
                        layer_id, proj = lang_m.group(1), lang_m.group(2)
                        layers_manifest.setdefault(layer_id, {})[proj] = {
                            "format": variant,
                            "online": False,
                        }
                    else:
                        global_linears[name] = {"format": variant}
                else:
                    tensors[name] = value.contiguous()
                out_weight_map[name] = shard
        save_file(tensors, str(out / shard), metadata={"format": "pt"})

    wall_s = round(time.monotonic() - t0, 2)
    manifest = {
        "model": cfg["model"]["name"],
        "arch": arch,
        "variant": variant,
        "lm_head": "bf16",
        "layers": layers_manifest,
        "global_linears": global_linears,
        "formats": all_formats,
        "rounding": {
            "method": "spectral_gram_cd",
            "shifts": list(shifts),
            "sweeps": sweeps,
            "damp": damp,
        },
        "quantized_tensors": len(all_records),
    }
    report = {
        "model": cfg["model"]["name"],
        "upstream": cfg["model"].get("upstream", "nvidia/GR00T-N1.7-3B"),
        "variants": {
            variant: {
                "overall": _summarize(all_records),
                "subsystems": {sub: _summarize(per_sub[sub]) for sub in SUBSYSTEMS},
                "wall_s": wall_s,
            }
        },
    }
    (out / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"quant4": variant}, "weight_map": out_weight_map}, indent=2) + "\n"
    )
    (out / "quant4.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (out / "quant_report.json").write_text(json.dumps(report, indent=2) + "\n")
    for filename in COPY_FILES:
        if (src / filename).is_file():
            shutil.copyfile(src / filename, out / filename)
    _write_manifest_file(out)
    return out
