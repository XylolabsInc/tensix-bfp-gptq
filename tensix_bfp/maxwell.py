# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Maxwell MoE (maxwell_moe, Maxwell-V1-Flash): a data-free BFP export, one layer at a time.

Each decoder layer holds GQA attention with a block-sparse indexer, two mHC (manifold
hyper-connection) modules and either a dense SwiGLU MLP (`mlp_only_layers`) or a sigmoid-routed
MoE block with a shared expert. The routed experts, the shared expert, the dense MLPs and the
attention projections round to BFP grids; the router, its float32 expert bias, the mHC and HC head
parameters, the norms and the MTP head are copied as stored. The rounding is GPTQ-free: round to
nearest, or the per-block exponent search for bfloat4_b (`--method exp`), as qwen4's data-free path.

`[model] layers = N` in the config writes a reduced copy: decoder layers 0 .. N-1 with the
embedding, the final norm, the HC head and the LM head, no MTP layer, and a config.json whose
num_hidden_layers is N (`reduced_layers` in quant4.json records it)."""

import json
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch

from .bfp import rel
from .qwen4 import _check_grid_bf16, round_qwen4_matrix

FORMATS = ("bf16", "bfp8", "bfp4")
PREFIX = "model."
MOE = "block_sparse_moe."
EXPERTS = MOE + "experts."
SHARED = MOE + "shared_expert."
EXPERT_MATRICES = ("w1", "w2", "w3")  # gate, down, up

DENSE_GROUPS = ("shared_mlp", "attn_qkv", "attn_o")
GROUPS = ("experts", *DENSE_GROUPS, "lm_head", "indexer")
SHORTHANDS = {
    "dense": DENSE_GROUPS,
    "mlp": ("experts", "shared_mlp"),
    "all": ("experts", *DENSE_GROUPS, "lm_head"),
}
FIXED = ("router", "hc")  # always bf16 or as stored

# per-layer 2-D projections (suffix without .weight) -> group; experts are listed compactly
PROJECTIONS = {
    "self_attn.q_proj": "attn_qkv",
    "self_attn.k_proj": "attn_qkv",
    "self_attn.v_proj": "attn_qkv",
    "self_attn.o_proj": "attn_o",
    "self_attn.indexer.linear_q_proj": "indexer",
    "self_attn.indexer.linear_k_proj": "indexer",
    **{MOE + w: "shared_mlp" for w in EXPERT_MATRICES},  # the dense layers' MLP
    **{SHARED + w: "shared_mlp" for w in EXPERT_MATRICES},
}

COPY_FILES = (
    "config.json",
    "configuration_maxwell_moe.py",
    "modeling_maxwell_moe.py",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "special_tokens_map.json",
    "chat_template.jinja",
    "LICENSE",
)


@dataclass
class MaxwellVariant:
    fmt: dict = field(default_factory=dict)
    layers: list = field(default_factory=list)  # (groups, layer set, format, item)

    def of(self, group, layer=None):
        fmt = self.fmt.get(group, "bf16")
        for groups, ls, f, _ in self.layers:
            if layer is not None and group in groups and layer in ls:
                fmt = f
        return fmt

    def tag(self):
        f = ",".join(f"{g}={self.fmt[g]}" for g in sorted(self.fmt))
        return " ".join([f, "+".join(["rtn", *(spec for *_, spec in self.layers)])])


def _layer_set(text):
    out = set()
    for part in text.split("+"):
        a, _, b = part.partition("-")
        out.update(range(int(a), int(b or a) + 1))
    return frozenset(out)


def _check(item, fmt):
    if fmt not in FORMATS:
        raise ValueError(f"variant item {item!r}: format {fmt!r} is not one of {FORMATS}")


def parse_variant(spec):
    """A variant from its spec: BFP4 experts, BFP8 dense and head, BF16 indexer by default."""
    v = MaxwellVariant()
    v.fmt = {"experts": "bfp4", **dict.fromkeys(DENSE_GROUPS, "bfp8"), "lm_head": "bfp8"}
    v.fmt["indexer"] = "bf16"
    for item in [x for x in spec.split(",") if x]:
        k, eq, val = item.partition("=")
        g, at, where = k.partition("@")
        if g == "gptq" or k == "gptq":
            raise ValueError(
                "maxwell_moe: GPTQ needs calibration through the model, not implemented; "
                "use the data-free variants"
            )
        if g in FIXED:
            raise ValueError(f"variant item {item!r}: {g} stays as stored")
        if at:
            gs = SHORTHANDS.get(g, (g,) if g in GROUPS else None)
            if gs is None or g == "lm_head":
                raise ValueError(f"variant item {item!r}: no layer group {g!r}")
            _check(item, val)
            v.layers.append((frozenset(gs) - {"lm_head"}, _layer_set(where), val, item))
        elif eq and (k in SHORTHANDS or k in GROUPS):
            _check(item, val)
            v.fmt.update(dict.fromkeys(SHORTHANDS.get(k, (k,)), val))
        else:
            raise ValueError(f"variant item {item!r} (maxwell_moe groups: {GROUPS})")
    return v


def _round(w, fmt, method, bfp8):
    return round_qwen4_matrix(w.float(), fmt, None, None, method=method, bfp8=bfp8)


def reduced_config(raw, n):
    """config.json for the first n decoder layers, without the MTP layer."""
    out = dict(raw)
    out["num_hidden_layers"] = n
    out["block_sparse_gqa_layer_freq"] = [1] * n
    out["mlp_only_layers"] = [i for i in raw.get("mlp_only_layers") or [] if i < n]
    out["mtp_num_layers"] = 0
    return out


def export_maxwell(
    cfg,
    model_dir,
    out_dir,
    spec,
    device="cpu",
    data_dir=None,
    method="exp",
    bfp8="rtn",
    manifest_format=2,
):
    """Export a Maxwell MoE checkpoint at spec's formats (see the module's docstring)."""
    from safetensors import safe_open
    from safetensors.torch import save_file

    from .export import MANIFEST

    del data_dir  # data-free
    torch.set_grad_enabled(False)
    src, out = Path(model_dir), Path(out_dir)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out}: the output directory is not empty")
    out.mkdir(parents=True, exist_ok=True)
    v = parse_variant(spec)
    raw_cfg = json.loads((src / "config.json").read_text())
    if raw_cfg.get("model_type") != "maxwell_moe":
        raise ValueError(f"{src}: model_type {raw_cfg.get('model_type')!r} is not maxwell_moe")
    total = raw_cfg["num_hidden_layers"]
    n_layers = cfg["model"].get("layers", total)
    if not 1 <= n_layers <= total:
        raise ValueError(f"[model] layers {n_layers}: expected 1 .. {total}")
    dense = set(raw_cfg.get("mlp_only_layers") or [])
    index = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
    t0 = time.time()

    def read(names):
        got = {}
        for shard in sorted({index[n] for n in names}):
            with safe_open(str(src / shard), framework="pt", device="cpu") as f:
                for n in names:
                    if index[n] == shard:
                        got[n] = f.get_tensor(n)
        return got

    manifest = {
        "layers": {},
        "online_signs": None,
        "online_block": 0,
        "variant": v.tag(),
        "model": cfg["model"]["name"],
        "family": "maxwell_moe",
        "exponent_search": method == "exp",
        "rounding": {"method": "rtn", **({"bfp8": bfp8} if bfp8 != "rtn" else {})},
    }
    if n_layers != total:
        manifest["reduced_layers"] = n_layers
    weight_map = {}
    done = set()
    for i in range(n_layers):
        p = f"{PREFIX}layers.{i}."
        raw = read([k for k in index if k.startswith(p)])
        tensors, fmts, worst = {}, {}, 0.0
        for proj, group in PROJECTIONS.items():
            name = p + proj + ".weight"
            if name not in raw:
                continue
            fmt = v.of(group, i)
            q = _round(raw[name], fmt, method, bfp8)
            worst = max(worst, rel(raw[name], q))
            tensors[name] = _check_grid_bf16(name, q, fmt)
            fmts[proj] = {"format": fmt, "online": False}
        if i not in dense:
            fmt = v.of("experts", i)
            experts = sorted(
                {int(k[len(p + EXPERTS) :].split(".")[0]) for k in raw if k.startswith(p + EXPERTS)}
            )
            if experts != list(range(raw_cfg["num_experts"])):
                raise ValueError(f"layer {i}: experts {experts[:4]}... do not match num_experts")
            for e in experts:
                for w in EXPERT_MATRICES:
                    name = f"{p}{EXPERTS}{e}.{w}.weight"
                    q = _round(raw[name], fmt, method, bfp8)
                    worst = max(worst, rel(raw[name], q))
                    tensors[name] = _check_grid_bf16(name, q, fmt)
            for w in EXPERT_MATRICES:
                fmts[EXPERTS + w] = {"format": fmt, "online": False}
        for name, t in raw.items():
            tensors.setdefault(name, t)
        shard = f"layers-{i:02d}.safetensors"
        save_file(
            {k: t.contiguous() for k, t in tensors.items()}, str(out / shard), {"format": "pt"}
        )
        weight_map.update(dict.fromkeys(tensors, shard))
        done.update(raw)
        manifest["layers"][str(i)] = fmts
        del raw, tensors
        print(f"layer {i}: worst relative error {worst:.4f}, {time.time() - t0:.0f} s", flush=True)

    head_fmt = v.of("lm_head")
    head_names = ["lm_head.weight", f"{PREFIX}norm.weight"]
    head_names += [k for k in index if k.startswith(f"{PREFIX}hc_head.")]
    head = read(head_names)
    q = _round(head["lm_head.weight"], head_fmt, method, bfp8)
    head["lm_head.weight"] = _check_grid_bf16("lm_head.weight", q, head_fmt)
    save_file(
        {k: t.contiguous() for k, t in head.items()},
        str(out / "head.safetensors"),
        {"format": "pt"},
    )
    weight_map.update(dict.fromkeys(head, "head.safetensors"))
    done.update(head)
    manifest["lm_head"] = head_fmt
    if manifest_format >= 2:
        manifest["lm_head_tensor"] = "lm_head.weight"

    def kept(k):
        if k in done or k.startswith(f"{PREFIX}layers."):
            return False
        return n_layers == total or not k.startswith("mtp_layers.")

    rest = read([k for k in index if kept(k)])
    if rest:
        save_file(
            {k: t.contiguous() for k, t in rest.items()},
            str(out / "rest.safetensors"),
            {"format": "pt"},
        )
        weight_map.update(dict.fromkeys(rest, "rest.safetensors"))
    (out / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"quant4": v.tag()}, "weight_map": weight_map}, indent=1)
    )
    for fname in COPY_FILES:
        if (src / fname).exists():
            shutil.copy(src / fname, out / fname)
    if n_layers != total:
        (out / "config.json").write_text(json.dumps(reduced_config(raw_cfg, n_layers), indent=2))
    (out / MANIFEST).write_text(json.dumps(manifest, indent=2))
    print(f"{out}: {v.tag()}, {time.time() - t0:.0f} s", flush=True)
    return out
