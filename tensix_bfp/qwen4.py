# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Qwen4 MoE (`qwen4_moe`) exporter onto TT-NN's block floating-point grids and optional
INT2-b32 symmetric PLE packing.

Default precision recipe:
- Routed MoE experts (`mlp.experts.gate_up_proj`, `mlp.experts.down_proj`): `bfloat4_b`
  (Full-Hessian OBS + block-16 shared-exponent search + optional Jacobi coordinate descent).
- Dense attention (`self_attn.{q,k,v,o}_proj`), Gated DeltaNet (`linear_attn.in_proj_{qkv,z}`,
  `linear_attn.out_proj`), shared MLP (`mlp.shared_expert.{gate,up,down}_proj`), and `lm_head`:
  `bfloat8_b`.
- Control tensors (`attn_hyper_connection.*`, `mlp_hyper_connection.*`, `hyper_connection_mixer.*`,
  `linear_attn.in_proj_{a,b}`, `ple.{key_proj,value_proj,conv1d}`, `self_attn.indexer.*`,
  `mlp.gate`, `mlp.shared_expert_gate`, norms, and `embed_tokens`): `bf16`.
- Layer-1 PLE n-gram table (`ple.ple_embedding.ngram_embedding.*`): `bfp4` safetensors,
  streaming `int2_b32_sym` sidecar (`qwen4_ple_int2_b32_sym.bin` + JSON), or `bf16`.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch

from .bfp import (
    EXP_OFFSETS,
    bfp,
    bfp_search,
    bfp_search_weight,
    bfp_weight,
    parse_fmt,
    quantize,
    rel,
)
from .gptq import Hessian, gptq_prep, round_proj

FORMATS = ("bf16", "bfp8", "bfp4")
PLE_FORMATS = ("bfp4", "int2_b32_sym", "bf16")

EXPERT_GU = "mlp.experts.gate_up_proj"
EXPERT_DOWN = "mlp.experts.down_proj"
SHARED = "mlp.shared_expert."

PLE_PAGE_ROWS = 16
PLE_ROW_DIM = 128
PLE_BLOCK_SIZE = 32
PLE_ROW_CODE_WORDS = 8
PLE_ROW_SCALE_WORDS = 2
PLE_ROW_WORDS = PLE_ROW_CODE_WORDS + PLE_ROW_SCALE_WORDS
PLE_ROW_BYTES = PLE_ROW_WORDS * 4  # 40 B/row
PLE_PAGE_WORDS = PLE_PAGE_ROWS * PLE_ROW_WORDS  # 160 int32 words
PLE_PAGE_BYTES = PLE_PAGE_ROWS * PLE_ROW_BYTES  # 640 B/page
PLE_SIDECAR_BIN = "qwen4_ple_int2_b32_sym.bin"
PLE_SIDECAR_JSON = "qwen4_ple_int2_b32_sym.json"

DENSE_GROUPS = ("gdn_in", "gdn_out", "attn_qkv", "attn_o", "shared_mlp")
CONTROL_GROUPS = ("ab", "router", "hc", "ple_proj", "indexer")
GROUPS = ("experts", *DENSE_GROUPS, "lm_head", *CONTROL_GROUPS)

SHORTHANDS = {
    "dense": DENSE_GROUPS,
    "mix": ("gdn_in", "gdn_out", "attn_qkv", "attn_o"),
    "mlp": ("experts", "shared_mlp"),
    "all": ("experts", *DENSE_GROUPS, "lm_head"),
}

# Layer projections: suffix (without .weight for 2D linears, exact key for 3D experts) -> (group, site)
LAYER_PROJECTIONS = {
    EXPERT_GU: ("experts", "mlp"),
    EXPERT_DOWN: ("experts", "expert_down"),
    "self_attn.q_proj": ("attn_qkv", "in"),
    "self_attn.k_proj": ("attn_qkv", "in"),
    "self_attn.v_proj": ("attn_qkv", "in"),
    "self_attn.o_proj": ("attn_o", "attn_o"),
    "linear_attn.in_proj_qkv": ("gdn_in", "in"),
    "linear_attn.in_proj_z": ("gdn_in", "in"),
    "linear_attn.in_proj_a": ("ab", "in"),
    "linear_attn.in_proj_b": ("ab", "in"),
    "linear_attn.out_proj": ("gdn_out", "gdn_out"),
    SHARED + "gate_proj": ("shared_mlp", "mlp"),
    SHARED + "up_proj": ("shared_mlp", "mlp"),
    SHARED + "down_proj": ("shared_mlp", "shared_down"),
    "mlp.gate": ("router", "mlp"),
    "mlp.shared_expert_gate": ("router", "mlp"),
    "attn_hyper_connection.input_mix_weight_down": ("hc", ""),
    "attn_hyper_connection.input_mix_weight_up": ("hc", ""),
    "attn_hyper_connection.block_inject_weight": ("hc", ""),
    "mlp_hyper_connection.input_mix_weight_down": ("hc", ""),
    "mlp_hyper_connection.input_mix_weight_up": ("hc", ""),
    "mlp_hyper_connection.block_inject_weight": ("hc", ""),
    "ple.key_proj": ("ple_proj", ""),
    "ple.value_proj": ("ple_proj", ""),
    "self_attn.indexer.index_qk_proj": ("indexer", ""),
}


@dataclass
class Qwen4Variant:
    """Parsed Qwen4 MoE quantization variant."""

    fmt: dict[str, str] = field(default_factory=dict)
    gptq: bool = False
    damp: float = 0.1
    cd_sweeps: int = 1
    ple_format: str = "bfp4"
    layers: list = field(default_factory=list)

    def of(self, group: str, layer: int | None = None) -> str:
        fmt = self.fmt.get(group, "bf16")
        for groups, ls, f, _ in self.layers:
            if layer is not None and group in groups and layer in ls:
                fmt = f
        return fmt

    def tag(self) -> str:
        f = ",".join(f"{g}={self.fmt[g]}" for g in sorted(self.fmt))
        parts = ["gptq" if self.gptq else "rtn"]
        if self.gptq:
            parts.append(f"damp{self.damp:g}")
            if self.cd_sweeps:
                parts.append(f"cd{self.cd_sweeps}")
        parts.append(f"ple={self.ple_format}")
        parts.extend(spec for *_, spec in self.layers)
        return f"{f} {'+'.join(parts)}"


def _layer_set(text: str) -> frozenset[int]:
    out = set()
    for part in text.split("+"):
        a, _, b = part.partition("-")
        out.update(range(int(a), int(b or a) + 1))
    return frozenset(out)


def parse_variant(spec: str, damp: float = 0.1, ple_format: str | None = None) -> Qwen4Variant:
    """Parse a Qwen4 MoE variant spec with safe BFP4-experts / BFP8-dense / BF16-control defaults."""
    v = Qwen4Variant(damp=damp, ple_format=ple_format or "bfp4")
    v.fmt = {
        "experts": "bfp4",
        **dict.fromkeys(DENSE_GROUPS, "bfp8"),
        "lm_head": "bfp8",
        **dict.fromkeys(CONTROL_GROUPS, "bf16"),
    }
    for item in [x for x in spec.split(",") if x]:
        k, eq, val = item.partition("=")
        g, at, where = k.partition("@")
        if at:
            if g in SHORTHANDS:
                gs = [x for x in SHORTHANDS[g] if x != "lm_head"]
            elif g in GROUPS and g != "lm_head":
                gs = [g]
            else:
                raise ValueError(f"variant item {item!r}: no layer group {g!r}")
            if val not in FORMATS:
                raise ValueError(f"variant item {item!r}: format {val!r} not in {FORMATS}")
            if "router" in gs and val != "bf16":
                raise ValueError(f"variant item {item!r}: router must stay bf16")
            v.layers.append((frozenset(gs), _layer_set(where), val, item))
        elif k in SHORTHANDS:
            if val not in FORMATS:
                raise ValueError(f"variant item {item!r}: format {val!r} not in {FORMATS}")
            v.fmt.update(dict.fromkeys(SHORTHANDS[k], val))
        elif k in GROUPS:
            if val not in FORMATS:
                raise ValueError(f"variant item {item!r}: format {val!r} not in {FORMATS}")
            if k == "router" and val != "bf16":
                raise ValueError(f"variant item {item!r}: router must stay bf16")
            v.fmt[k] = val
        elif k == "ple" and eq:
            if val not in PLE_FORMATS:
                raise ValueError(f"variant item {item!r}: ple format {val!r} not in {PLE_FORMATS}")
            v.ple_format = val
        elif k == "gptq":
            v.gptq = True
        elif k == "damp" and eq:
            v.damp = float(val)
        elif k == "cd" and eq:
            v.cd_sweeps = int(val)
            if v.cd_sweeps < 0:
                raise ValueError(f"variant item {item!r}: cd sweeps must be >= 0")
        else:
            raise ValueError(f"variant item {item!r} (qwen4_moe groups: {GROUPS})")
    if v.ple_format not in PLE_FORMATS:
        raise ValueError(f"ple_format {v.ple_format!r}: expected one of {PLE_FORMATS}")
    return v


# --- INT2-b32 symmetric PLE packing (streaming, 40 B/row, 640 B/page) ---------------------------


def pack_ple_int2_b32_sym(w_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack `[rows, 128]` PLE rows to `[rows, 8]` int32 codes and `[rows, 4]` BF16 scales."""
    if w_bf16.ndim != 2 or w_bf16.shape[1] != PLE_ROW_DIM:
        raise ValueError(f"expected [rows, {PLE_ROW_DIM}] PLE shard, got {tuple(w_bf16.shape)}")
    rows = w_bf16.shape[0]
    x = w_bf16.float().reshape(rows, 4, PLE_BLOCK_SIZE)
    amax = x.abs().amax(dim=-1, keepdim=True)
    nonzero = amax > 0
    s = (amax / 1.85).clamp_min(1e-8)
    for _ in range(3):
        q = torch.floor(x / s + 2.0).clamp(0.0, 3.0)
        c = q - 1.5
        num = (x * c).sum(dim=-1, keepdim=True)
        den = (c * c).sum(dim=-1, keepdim=True).clamp_min(1e-8)
        s = (num / den).clamp_min(1e-8)
    s = torch.where(nonzero, s, torch.zeros_like(s))
    scales_bf16 = s.squeeze(-1).to(torch.bfloat16)
    s_eff = scales_bf16.float().unsqueeze(-1).clamp_min(1e-8)
    q = torch.floor(x / s_eff + 2.0).clamp(0.0, 3.0).to(torch.int32)
    q = torch.where(nonzero, q, torch.zeros_like(q))

    q_words = q.reshape(rows, PLE_ROW_CODE_WORDS, 16)
    packed = torch.zeros((rows, PLE_ROW_CODE_WORDS), device=q.device, dtype=torch.int32)
    for j in range(16):
        packed = packed | ((q_words[:, :, j] & 3) << (2 * j))
    return packed.contiguous(), scales_bf16.contiguous()


def dequant_ple_int2_b32_sym(packed_i32: torch.Tensor, scales_bf16: torch.Tensor) -> torch.Tensor:
    """Inverse of `pack_ple_int2_b32_sym`: returns `[rows, 128]` BF16."""
    rows = packed_i32.shape[0]
    shifts = (torch.arange(16, device=packed_i32.device, dtype=torch.int32) * 2).view(1, 1, 16)
    q = ((packed_i32.unsqueeze(-1) >> shifts) & 3).reshape(rows, 4, PLE_BLOCK_SIZE)
    vals = (q.float() - 1.5) * scales_bf16.float().unsqueeze(-1)
    return vals.reshape(rows, PLE_ROW_DIM).to(torch.bfloat16)


def pack_ple_int2_pages(packed_i32: torch.Tensor, scales_bf16: torch.Tensor) -> torch.Tensor:
    """Group 16 packed rows into 640-byte pages (`[ceil(rows/16), 160]` int32 words)."""
    rows = packed_i32.shape[0]
    scale_u16 = scales_bf16.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    scale_words = torch.stack(
        [
            scale_u16[:, 0] | (scale_u16[:, 1] << 16),
            scale_u16[:, 2] | (scale_u16[:, 3] << 16),
        ],
        dim=1,
    )
    row_words = torch.cat([packed_i32.to(torch.int32), scale_words], dim=1)
    pad = (-rows) % PLE_PAGE_ROWS
    if pad:
        row_words = torch.nn.functional.pad(row_words, (0, 0, 0, pad))
    return row_words.reshape(-1, PLE_PAGE_WORDS).contiguous()


def _ple_shard_keys(index: dict[str, str], prefix: str, layer: int) -> list[str]:
    base = f"{prefix}layers.{layer}.ple.ple_embedding.ngram_embedding."
    single = base + "weight"
    if single in index:
        return [single]
    shards = []
    for k in index:
        if k.startswith(base + "shard_") and k.endswith(".weight"):
            num = k[len(base + "shard_") : -len(".weight")]
            if num.isdecimal():
                shards.append((int(num), k))
    shards.sort()
    return [k for _, k in shards]


def stream_pack_ple_int2(
    ckpt,
    shard_keys: list[str],
    out_bin: Path,
    meta_tensors: dict[str, torch.Tensor],
    *,
    chunk_rows: int = 16384,
) -> dict:
    """Stream PLE shards into `out_bin` (640 B pages) without holding the full BF16 table in RAM."""
    from safetensors import safe_open

    hasher = hashlib.sha256()
    total_rows = 0
    row_dim = None
    carry = torch.empty((0, PLE_ROW_WORDS), dtype=torch.int32)

    with open(out_bin, "wb") as f:
        for key in shard_keys:
            shard_path = ckpt.dir / ckpt.index[key]
            with safe_open(str(shard_path), framework="pt", device="cpu") as handle:
                sl = handle.get_slice(key)
                n_rows, dim = sl.get_shape()
                if row_dim is None:
                    row_dim = dim
                if dim != PLE_ROW_DIM:
                    raise ValueError(
                        f"{key}: INT2-b32 PLE packing requires row_dim={PLE_ROW_DIM}, got {dim}"
                    )
                for start in range(0, n_rows, chunk_rows):
                    stop = min(start + chunk_rows, n_rows)
                    chunk = sl[start:stop]
                    p_i32, sc = pack_ple_int2_b32_sym(chunk)
                    scale_u16 = sc.view(torch.int16).to(torch.int32) & 0xFFFF
                    sw = torch.stack(
                        [
                            scale_u16[:, 0] | (scale_u16[:, 1] << 16),
                            scale_u16[:, 2] | (scale_u16[:, 3] << 16),
                        ],
                        dim=1,
                    )
                    rw = torch.cat([p_i32, sw], dim=1)
                    if carry.shape[0]:
                        rw = torch.cat([carry, rw], dim=0)
                    full = (rw.shape[0] // PLE_PAGE_ROWS) * PLE_PAGE_ROWS
                    if full:
                        buf = rw[:full].contiguous().numpy().tobytes()
                        f.write(buf)
                        hasher.update(buf)
                    carry = rw[full:].contiguous()
                    total_rows += stop - start
        if carry.shape[0]:
            pad = PLE_PAGE_ROWS - carry.shape[0]
            tail = torch.nn.functional.pad(carry, (0, 0, 0, pad)).contiguous().numpy().tobytes()
            f.write(tail)
            hasher.update(tail)

    return {
        "file": out_bin.name,
        "format": "int2_b32_sym",
        "total_rows": total_rows,
        "row_dim": row_dim or PLE_ROW_DIM,
        "page_rows": PLE_PAGE_ROWS,
        "row_bytes": PLE_ROW_BYTES,
        "page_bytes": PLE_PAGE_BYTES,
        "sha256": hasher.hexdigest(),
        "layer_multipliers": meta_tensors["layer_multipliers"].cpu().to(torch.int64).tolist(),
        "ngram_heads_vocab_sizes": meta_tensors["ngram_heads_vocab_sizes"]
        .cpu()
        .to(torch.int64)
        .tolist(),
        "ngram_heads_offsets": meta_tensors["ngram_heads_offsets"].cpu().to(torch.int64).tolist(),
    }


# --- BFP4 OBS + Jacobi coordinate descent -------------------------------------------------------


def refine_bfp4_cd(
    w: torch.Tensor, q: torch.Tensor, h: torch.Tensor, *, sweeps: int = 1, damp: float = 0.1
) -> torch.Tensor:
    """Monotone Jacobi coordinate-descent refinement on the exact `bfloat4_b` grid.

    Minimizes `trace((Q - W) H (Q - W)^T)` column by column while preserving exact 16-output
    block shared-exponent grid membership on every column.
    """
    if sweeps <= 0:
        return q
    wf = w.float()
    qf = q.float().clone()
    hf = h.float().clone()
    diag = hf.diagonal()
    mean_d = diag.mean().clamp_min(1e-8)
    hf.diagonal().add_(damp * mean_d)
    diag = hf.diagonal().clone()
    dead = diag <= 0
    if dead.all():
        return qf
    cols = wf.shape[1]
    res = qf - wf  # [out, in]
    for _ in range(sweeps):
        for j in range(cols):
            dj = float(diag[j])
            if dj <= 0:
                continue
            # Optimal continuous column given all other columns fixed:
            # w_j - (sum_{k != j} (q_k - w_k) H_{k, j}) / H_{j, j}
            g_col = res @ hf[:, j] - res[:, j] * dj
            target = wf[:, j] - g_col / dj
            cand = bfp_search(target.reshape(1, -1), 3, EXP_OFFSETS).reshape(-1)
            old_delta = res[:, j]
            new_delta = cand - wf[:, j]
            # Accept per-16-block only when quadratic objective improves.
            diff = new_delta - old_delta
            delta_obj = (
                (diff * (dj * (new_delta + old_delta) + 2.0 * g_col)).reshape(-1, 16).sum(dim=1)
            )
            improve = (delta_obj < 0).unsqueeze(1).expand(-1, 16).reshape(-1)
            if improve.any():
                qf[:, j] = torch.where(improve, cand, qf[:, j])
                res[:, j] = qf[:, j] - wf[:, j]
    return qf


def round_qwen4_matrix(
    w: torch.Tensor,
    fmt: str,
    h: torch.Tensor | None,
    prep,
    *,
    method: str = "exp",
    bfp8: str = "rtn",
    cd_sweeps: int = 0,
    damp: float = 0.1,
) -> torch.Tensor:
    """Quantize a single `[out, in]` matrix onto `fmt` (`bf16`, `bfp8`, or `bfp4`)."""
    if fmt == "bf16":
        return quantize(w, "bf16")
    if prep is not None and (fmt == "bfp4" or (fmt == "bfp8" and bfp8 == "gptq")):
        q = round_proj(w, fmt, prep, method)
        if fmt == "bfp4" and cd_sweeps > 0 and h is not None:
            q = refine_bfp4_cd(w, q, h, sweeps=cd_sweeps, damp=damp)
        return q
    if fmt == "bfp8" and bfp8 == "exp":
        return bfp_search_weight(w, 7)
    if fmt == "bfp4" and method == "exp":
        return bfp_search_weight(w, 3, EXP_OFFSETS)
    return quantize(w, fmt)


def _check_grid_bf16(name: str, w: torch.Tensor, fmt: str) -> torch.Tensor:
    kind, bits, _ = parse_fmt(fmt)
    b = w.to(torch.bfloat16)
    if kind == "bfp":
        if b.ndim == 3:
            for e in range(b.shape[0]):
                assert torch.equal(bfp_weight(b[e].float(), bits), b[e].float()), (
                    f"{name}[{e}]: not on {fmt} grid"
                )
        else:
            assert torch.equal(bfp_weight(b.float(), bits), b.float()), f"{name}: not on {fmt} grid"
    return b


# --- layer-by-layer calibration & export --------------------------------------------------------


def _detect_prefix(index: dict[str, str]) -> str:
    for candidate in ("model.language_model.", "model."):
        if f"{candidate}embed_tokens.weight" in index:
            return candidate
    raise ValueError("cannot find embed_tokens.weight for Qwen4 MoE checkpoint")


def _load_qwen4_text_config(model_dir: Path):
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

    raw = json.loads((model_dir / "config.json").read_text())
    tc = raw.get("text_config", raw)
    cfg = Qwen4MoeTextConfig(**tc)
    cfg._attn_implementation = "eager"
    cfg._experts_implementation = "eager"
    return cfg, raw


def _calib_tokens(cfg: dict, model_dir: Path, data_dir: Path) -> list[list[int]]:
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    c = cfg["calib"]
    calib, left = [], c["tokens"]
    for j, name in enumerate(c["texts"]):
        text = (data_dir / f"{name}.txt").read_text(encoding="utf-8")
        ids = tok.encode(text, add_special_tokens=False).ids
        take = min(left // (len(c["texts"]) - j), len(ids)) // c["seq"] * c["seq"]
        calib.extend(ids[a : a + c["seq"]] for a in range(0, take, c["seq"]))
        left -= take
    return calib


def _record_layer_hessians(
    layer_mod,
    seqs_h: list[torch.Tensor],
    seqs_ids: list[list[int]],
    rotary,
    hf_cfg,
    device,
) -> tuple[list[torch.Tensor], dict[str, torch.Tensor]]:
    """Run one `Qwen4MoeTextDecoderLayer` over calibration sequences and record Hessians."""
    dim = hf_cfg.hidden_size
    n_exp = hf_cfg.num_experts
    moe_i = hf_cfg.moe_intermediate_size

    h_in = Hessian(dim)
    h_mlp = Hessian(dim)
    h_attn_o = None
    h_gdn_out = None
    h_shared_down = None
    expert_down_h = [Hessian(moe_i) for _ in range(n_exp)]

    handles = []

    def hook_attn_o(_m, inp, _out):
        nonlocal h_attn_o
        x = inp[0]
        if h_attn_o is None:
            h_attn_o = Hessian(x.shape[-1])
        h_attn_o.add(x)

    def hook_gdn_out(_m, inp, _out):
        nonlocal h_gdn_out
        x = inp[0]
        if h_gdn_out is None:
            h_gdn_out = Hessian(x.shape[-1])
        h_gdn_out.add(x)

    def hook_shared_down(_m, inp, _out):
        nonlocal h_shared_down
        x = inp[0]
        if h_shared_down is None:
            h_shared_down = Hessian(x.shape[-1])
        h_shared_down.add(x)

    def hook_in(_m, inp, _out):
        h_in.add(inp[0])

    def hook_mlp(_m, inp, _out):
        h_mlp.add(inp[0])

    def hook_experts(_m, inp, _out):
        hidden_states, top_k_index, _ = inp[0], inp[1], inp[2]
        # Record per-expert down_proj input Hessian from activated tokens.
        gu_w = layer_mod.mlp.experts.gate_up_proj.float()
        x_flat = hidden_states.reshape(-1, dim).float()
        idx_flat = top_k_index.reshape(-1, top_k_index.shape[-1])
        for e in range(n_exp):
            mask = (idx_flat == e).any(dim=-1)
            if mask.any():
                xe = x_flat[mask]
                gu = xe @ gu_w[e].T
                g, u = gu.chunk(2, dim=-1)
                act = torch.nn.functional.silu(g) * u
                expert_down_h[e].add(act)

    if layer_mod.layer_type == "linear_attention":
        handles.append(layer_mod.linear_attn.register_forward_hook(hook_in))
        handles.append(layer_mod.linear_attn.out_proj.register_forward_hook(hook_gdn_out))
    else:
        handles.append(layer_mod.self_attn.register_forward_hook(hook_in))
        handles.append(layer_mod.self_attn.o_proj.register_forward_hook(hook_attn_o))

    handles.append(layer_mod.mlp.register_forward_hook(hook_mlp))
    handles.append(layer_mod.mlp.shared_expert.down_proj.register_forward_hook(hook_shared_down))
    handles.append(layer_mod.mlp.experts.register_forward_hook(hook_experts))

    next_seqs = []
    try:
        for x, ids in zip(seqs_h, seqs_ids, strict=True):
            t = x.shape[1]
            pos = torch.arange(t, device=device).view(1, 1, -1).expand(3, 1, -1)
            rope = rotary(x, pos)
            ple_ids = torch.tensor([ids], dtype=torch.long, device=device)
            # Standard causal compression mask for seq <= indexer_budget.
            mask = torch.arange(t + 1, dtype=torch.long, device=device).unsqueeze(0)
            y = layer_mod(
                x,
                position_embeddings=rope,
                attention_mask=mask,
                conv_mask=None,
                cache=None,
                ple_input_ids=ple_ids,
            )
            next_seqs.append(y.detach())
    finally:
        for h in handles:
            h.remove()

    store = {
        "in": h_in.get(),
        "mlp": h_mlp.get(),
        "expert_down": [eh.get() if eh.n > 0 else None for eh in expert_down_h],
    }
    if h_attn_o is not None:
        store["attn_o"] = h_attn_o.get()
    if h_gdn_out is not None:
        store["gdn_out"] = h_gdn_out.get()
    if h_shared_down is not None:
        store["shared_down"] = h_shared_down.get()
    return next_seqs, store


def export_qwen4(
    cfg: dict,
    model_dir,
    out_dir,
    spec: str,
    device: str = "cpu",
    data_dir=None,
    method: str = "exp",
    bfp8: str = "rtn",
    manifest_format: int = 2,
    ple_format: str | None = None,
):
    """Export a Qwen4 MoE checkpoint with BFP4 routed experts, BFP8 dense linears, and PLE."""
    from safetensors import safe_open
    from safetensors.torch import save_file

    from . import data as datamod
    from .export import MANIFEST, Checkpoint

    torch.set_grad_enabled(False)
    torch.set_default_device(device)

    src = Path(model_dir)
    out = Path(out_dir)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out}: the output directory is not empty")
    out.mkdir(parents=True, exist_ok=True)

    default_ple = ple_format or cfg.get("quant", {}).get("ple_format", "bfp4")
    v = parse_variant(spec, damp=cfg["quant"]["damp"], ple_format=default_ple)
    hf_cfg, _ = _load_qwen4_text_config(src)
    n_layers = cfg["model"].get("layers", hf_cfg.num_hidden_layers)

    probe = Checkpoint(src, "", device="cpu")
    prefix = _detect_prefix(probe.index)
    ckpt = Checkpoint(src, prefix, device=device)
    t0 = time.time()

    # Calibration setup (only when gptq is enabled).
    cal_h = cal_ids = rotary = None
    if v.gptq:
        from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextRotaryEmbedding

        dd = Path(data_dir) if data_dir else datamod.default_dir()
        cal_ids = _calib_tokens(cfg, src, dd)
        cal_h = [ckpt.embed(seq).float().repeat(1, 1, hf_cfg.hc_count) for seq in cal_ids]
        rotary = Qwen4MoeTextRotaryEmbedding(config=hf_cfg).to(device)

    manifest = {
        "layers": {},
        "online_signs": None,
        "variant": v.tag(),
        "model": cfg["model"]["name"],
        "family": "qwen4_moe",
        "online_block": 0,
        "ple_format": v.ple_format,
        "exponent_search": v.gptq and method == "exp",
        "rounding": {
            "method": method if v.gptq else "rtn",
            **({"damp": v.damp, "cd_sweeps": v.cd_sweeps} if v.gptq else {}),
            **({"bfp8": bfp8} if bfp8 != "rtn" else {}),
        },
    }

    ple_skip_keys: set[str] = set()
    ple_sidecar_meta: dict | None = None

    for i in range(n_layers):
        p = f"layers.{i}."
        ple_keys = _ple_shard_keys(ckpt.index, prefix, i)
        # Read layer weights excluding large PLE n-gram table shards (streamed separately).
        layer_keys = [k for k in ckpt.index if k.startswith(prefix + p) and k not in ple_keys]
        raw_full = ckpt._read(layer_keys)
        raw = {k[len(prefix) :]: t for k, t in raw_full.items()}
        del raw_full

        store = None
        if v.gptq:
            from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextDecoderLayer

            with torch.device("meta"):
                layer_mod = Qwen4MoeTextDecoderLayer(hf_cfg, i)
            sd_load = {
                k[len(p) :]: (x.float() if x.is_floating_point() else x) for k, x in raw.items()
            }
            if ple_keys:
                parts = [ckpt.get(k).float() for k in ple_keys]
                sd_load["ple.ple_embedding.ngram_embedding.weight"] = (
                    parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
                )
            layer_mod.load_state_dict(sd_load, assign=True, strict=True)
            layer_mod.eval()
            cal_h, store = _record_layer_hessians(layer_mod, cal_h, cal_ids, rotary, hf_cfg, device)
            del layer_mod, sd_load

        preps: dict[str, object] = {}

        def get_prep(site: str, cur_store=store):
            if cur_store is None or site not in cur_store or cur_store[site] is None:
                return None
            if site not in preps:
                preps[site] = gptq_prep(cur_store[site], True, v.damp)
            return preps[site]

        out_tensors: dict[str, torch.Tensor] = {}
        layer_fmts: dict[str, dict] = {}
        worst = 0.0

        for proj, (group, site) in LAYER_PROJECTIONS.items():
            suffix = "" if proj in (EXPERT_GU, EXPERT_DOWN) else ".weight"
            rel_k = p + proj + suffix
            if rel_k not in raw:
                continue
            fmt = v.of(group, i)
            w_src = raw[rel_k].float()
            if proj in (EXPERT_GU, EXPERT_DOWN):
                n_exp = w_src.shape[0]
                q_list = []
                for e in range(n_exp):
                    if proj == EXPERT_GU:
                        h_mat = store["mlp"] if (store is not None and "mlp" in store) else None
                        pr = get_prep("mlp") if v.gptq else None
                    else:
                        eh = (
                            store["expert_down"][e]
                            if (store is not None and store["expert_down"][e] is not None)
                            else None
                        )
                        h_mat = eh
                        pr = gptq_prep(eh, True, v.damp) if (v.gptq and eh is not None) else None
                    qe = round_qwen4_matrix(
                        w_src[e],
                        fmt,
                        h_mat,
                        pr,
                        method=method,
                        bfp8=bfp8,
                        cd_sweeps=v.cd_sweeps if v.gptq else 0,
                        damp=v.damp,
                    )
                    worst = max(worst, rel(w_src[e], qe))
                    q_list.append(qe)
                q_all = torch.stack(q_list, dim=0)
            else:
                h_mat = store.get(site) if (store is not None and site) else None
                pr = get_prep(site) if (v.gptq and site) else None
                q_all = round_qwen4_matrix(
                    w_src,
                    fmt,
                    h_mat,
                    pr,
                    method=method,
                    bfp8=bfp8,
                    cd_sweeps=v.cd_sweeps if v.gptq else 0,
                    damp=v.damp,
                )
                worst = max(worst, rel(w_src, q_all))
            out_tensors[prefix + rel_k] = _check_grid_bf16(prefix + rel_k, q_all, fmt).cpu()
            layer_fmts[proj] = {"format": fmt, "online": False}

        # Preserve non-linear layer parameters (norms, conv1d, A_log, dt_bias, PLE buffers) verbatim.
        for rel_k, t in raw.items():
            full_k = prefix + rel_k
            if full_k not in out_tensors:
                out_tensors[full_k] = t.cpu()

        # Handle PLE n-gram table shards on PLE layers.
        if ple_keys:
            ple_skip_keys.update(ple_keys)
            if v.ple_format == "int2_b32_sym":
                ep = p + "ple.ple_embedding."
                meta_t = {
                    "layer_multipliers": raw[ep + "layer_multipliers"],
                    "ngram_heads_vocab_sizes": raw[ep + "ngram_heads_vocab_sizes"],
                    "ngram_heads_offsets": raw[ep + "ngram_heads_offsets"],
                }
                ple_sidecar_meta = stream_pack_ple_int2(
                    ckpt, ple_keys, out / PLE_SIDECAR_BIN, meta_t
                )
                (out / PLE_SIDECAR_JSON).write_text(json.dumps(ple_sidecar_meta, indent=2))
                manifest["ple_sidecar"] = ple_sidecar_meta
            else:
                # Stream PLE shards to dedicated ple-NN.safetensors shard(s).
                ple_out = {}
                for k in ple_keys:
                    w_shard = ckpt.get(k)
                    if v.ple_format == "bfp4":
                        q_shard = bfp(w_shard.float(), 3, block=16).to(torch.bfloat16)
                    else:
                        q_shard = w_shard.to(torch.bfloat16)
                    ple_out[k] = q_shard.cpu().contiguous()
                save_file(ple_out, str(out / f"ple-{i:02d}.safetensors"), metadata={"format": "pt"})
                del ple_out

        save_file(
            {k: t.contiguous() for k, t in out_tensors.items()},
            str(out / f"layers-{i:02d}.safetensors"),
            metadata={"format": "pt"},
        )
        manifest["layers"][str(i)] = layer_fmts
        del out_tensors, raw, store
        print(f"layer {i}: worst relative error {worst:.4f}, {time.time() - t0:.0f} s", flush=True)

    # Final hyper_connection_mixer (kept BF16) + LM head.
    hc_keys = [
        f"{prefix}hyper_connection_mixer.hc_norm.weight",
        f"{prefix}hyper_connection_mixer.input_mix_weight_down.weight",
        f"{prefix}hyper_connection_mixer.input_mix_weight_up.weight",
    ]
    hc_tensors = {k: ckpt.get(k) for k in hc_keys if k in ckpt.index}

    head_name = (
        "lm_head.weight" if "lm_head.weight" in ckpt.index else f"{prefix}embed_tokens.weight"
    )
    w_head = ckpt.get(head_name).float()
    head_fmt = v.of("lm_head")
    head_h = head_prep = None
    if (
        v.gptq
        and cal_h is not None
        and (head_fmt == "bfp4" or (head_fmt == "bfp8" and bfp8 == "gptq"))
    ):
        from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextGatedResidual

        with torch.device("meta"):
            mixer = Qwen4MoeTextGatedResidual(hf_cfg, use_combine=False)
        mixer.load_state_dict(
            {k.split("hyper_connection_mixer.", 1)[1]: t.float() for k, t in hc_tensors.items()},
            assign=True,
            strict=True,
        )
        mixer.eval()
        hh = Hessian(hf_cfg.hidden_size)
        for x in cal_h:
            hh.add(mixer(x))
        head_h = hh.get()
        head_prep = gptq_prep(head_h, True, v.damp)
        del mixer
    q_head = round_qwen4_matrix(
        w_head,
        head_fmt,
        head_h,
        head_prep,
        method=method,
        bfp8=bfp8,
        cd_sweeps=v.cd_sweeps if v.gptq else 0,
        damp=v.damp,
    )

    head_out = {head_name: _check_grid_bf16(head_name, q_head, head_fmt).cpu()}
    for k, t in hc_tensors.items():
        head_out[k] = t.cpu()
    save_file(
        {k: t.contiguous() for k, t in head_out.items()},
        str(out / "head.safetensors"),
        metadata={"format": "pt"},
    )
    manifest["lm_head"] = head_fmt
    if manifest_format >= 2:
        manifest["lm_head_tensor"] = head_name

    # Build weight_map from written shards + copy remaining tensors (embed_tokens, visual, mtp).
    index: dict[str, str] = {}
    own = sorted(x for x in out.glob("*.safetensors") if not x.is_symlink())
    for f in own:
        with safe_open(str(f), framework="pt") as g:
            for k in g.keys():  # noqa: SIM118
                index[k] = f.name
    rest: dict[str, torch.Tensor] = {}
    for k, shard in ckpt.index.items():
        if k in index or k in ple_skip_keys:
            continue
        with safe_open(str(src / shard), framework="pt", device="cpu") as h:
            rest[k] = h.get_tensor(k)
    if rest:
        save_file(rest, str(out / "rest.safetensors"), metadata={"format": "pt"})
        for k in rest:
            index[k] = "rest.safetensors"

    (out / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"quant4": v.tag()}, "weight_map": index}, indent=1)
    )
    for fname in (
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "generation_config.json",
        "chat_template.jinja",
        "preprocessor_config.json",
        "video_preprocessor_config.json",
    ):
        if (src / fname).exists():
            shutil.copy(src / fname, out / fname)

    (out / MANIFEST).write_text(json.dumps(manifest, indent=2))
    print(f"{out}: {v.tag()}, {time.time() - t0:.0f} s", flush=True)
    return out
