# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""MiniCPM5 MoE (`minicpm5_moe`) onto the Tensix grids, one decoder layer at a time.

The checkpoint keeps every routed expert as its own gate, up and down matrix and the gated
attention's query and output gate in one `self_attn.q_proj` (per head: 128 query rows, then 128
gate rows). The export keeps those names and layouts; only the values move onto their grids.

Groups: `attn_qkv` (q_proj, k_proj, v_proj), `attn_o`, `mlp_gate_up` and `mlp_down` (the dense
first layer's MLP and every layer's shared expert), `experts` (the routed experts) and `lm_head`.
The router (`mlp.gate`), its correction bias, the norms and the embedding stay as stored. The
control variant is `all=bfp8` rounded to nearest. The quantized variant follows the MoE families
of the same shape: routed experts at bfloat4_b with GPTQ, the rest at bfloat8_b.

GPTQ reads each layer's inputs from transformers' MiniCPM5 decoder layer run on the calibration
texts: one Hessian per input (the attention's normed input, o_proj's input, the MLP's normed
input, each down projection's input) and, per routed expert, the rows the router sent to it."""

import json
import re
import shutil
import time
from collections import Counter
from pathlib import Path

import torch

from . import data
from .export import (
    MANIFEST,
    Checkpoint,
    Family,
    Proj,
    matrix,
    parse,
    round_matrix,
    rounding_record,
    uses_gptq,
    write_tensors,
)
from .gptq import Hessian, gptq_prep
from .qwen4 import _calib_tokens

GLU = ("gate_proj", "up_proj", "down_proj")
EXPERT = re.compile(r"mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)")
LINEARS = {
    "self_attn.q_proj": Proj("attn_qkv", "attention"),
    "self_attn.k_proj": Proj("attn_qkv", "attention"),
    "self_attn.v_proj": Proj("attn_qkv", "attention"),
    "self_attn.o_proj": Proj("attn_o", "self_attn.o_proj"),
    **{
        f"{prefix}.{proj}": Proj(
            "mlp_down" if proj == "down_proj" else "mlp_gate_up",
            f"{prefix}.down_proj" if proj == "down_proj" else "mlp",
        )
        for prefix in ("mlp", "mlp.shared_experts")
        for proj in GLU
    },
}
FAMILY = Family(
    "minicpm5_moe",
    "model.",
    0.0,
    LINEARS,
    ("attn_qkv", "attn_o", "mlp_gate_up", "mlp_down", "experts", "lm_head"),
)


def projection(name):
    """The group and Hessian site of a layer matrix (name without `.weight`), or None."""
    if match := EXPERT.fullmatch(name):
        site = name if match[2] == "down_proj" else f"mlp.experts.{match[1]}.gate_proj"
        return Proj("experts", site)
    return LINEARS.get(name)


def check_config(tc):
    """Refuse a checkpoint whose architecture differs from the one this exporter reads."""
    if tc.get("model_type") != FAMILY.name:
        raise ValueError(f"expected model_type {FAMILY.name!r}, got {tc.get('model_type')!r}")
    if tc.get("tie_word_embeddings"):
        raise ValueError("MiniCPM5 MoE: expected an untied lm_head")
    if tc.get("use_gated_attention", True) is not True:
        raise ValueError("MiniCPM5 MoE: expected gated attention")
    if tc.get("attention_bias") or tc.get("mlp_bias"):
        raise ValueError("MiniCPM5 MoE: projection biases are not exported")


def native_state(raw, cfg):
    """A decoder layer's tensors as transformers' modules hold them: the q_proj rows as
    q_gate_proj, and the numbered experts stacked as gate_up_proj [E, 2I, H] (gate rows, then up)
    and down_proj [E, H, I]."""
    state, experts = {}, {}
    for key, value in raw.items():
        if match := EXPERT.fullmatch(key.removesuffix(".weight")):
            experts[(int(match[1]), match[2])] = value.float()
        elif key == "self_attn.q_proj.weight":
            state["self_attn.q_gate_proj.weight"] = value.float()
        else:
            state[key] = value.float()
    if experts:
        n = cfg.n_routed_experts
        state["mlp.experts.gate_up_proj"] = torch.stack(
            [torch.cat((experts[(e, "gate_proj")], experts[(e, "up_proj")])) for e in range(n)]
        )
        state["mlp.experts.down_proj"] = torch.stack([experts[(e, "down_proj")] for e in range(n)])
    return state


class Calibration:
    """Run transformers' MiniCPM5 decoder layer on the calibration texts, one layer at a time."""

    def __init__(self, cfg, ckpt, data_dir):
        from transformers import AutoConfig
        from transformers.models.minicpm5_moe import modeling_minicpm5_moe as hf

        self.hf = hf
        self.cfg = AutoConfig.from_pretrained(str(ckpt.dir), local_files_only=True)
        self.cfg._attn_implementation = "eager"
        self.cfg._experts_implementation = "eager"
        self.rotary = hf.MiniCPM5MoeRotaryEmbedding(config=self.cfg).to(ckpt.device)
        self.device = ckpt.device
        seqs = _calib_tokens(cfg, ckpt.dir, Path(data_dir) if data_dir else data.default_dir())
        if not seqs:
            raise ValueError("MiniCPM5 GPTQ needs at least one complete calibration sequence")
        self.hidden = [ckpt.embed(seq).float() for seq in seqs]

    def layer(self, i, raw, sites):
        """Hessians {site: Hessian} of layer i's inputs; the hidden rows move to its output."""
        with torch.device("meta"):
            layer = self.hf.MiniCPM5MoeDecoderLayer(self.cfg, i)
        layer.load_state_dict(native_state(raw, self.cfg), assign=True, strict=True)
        layer.eval()
        hessians = {}

        def add(site, x):
            if site not in hessians:
                hessians[site] = Hessian(x.shape[-1])
            hessians[site].add(x)

        def attention(_module, _args, kwargs):
            add("attention", kwargs["hidden_states"])

        def plain(site):
            def record(_module, args):
                add(site, args[0])

            return record

        def experts(module, args):
            x, ids = args[0], args[1]
            x = x.reshape(-1, x.shape[-1]).float()
            ids = ids.reshape(-1, ids.shape[-1])
            for e in range(module.num_experts):
                gate_site = f"mlp.experts.{e}.gate_proj"
                down_site = f"mlp.experts.{e}.down_proj"
                if gate_site not in sites and down_site not in sites:
                    continue
                rows = x[(ids == e).any(dim=-1)]
                if not len(rows):
                    continue
                if gate_site in sites:
                    add(gate_site, rows)
                if down_site in sites:
                    gate, up = (rows @ module.gate_up_proj[e].float().T).chunk(2, dim=-1)
                    add(down_site, module.act_fn(gate) * up)

        handles = []
        for site in sites:
            if site == "attention":
                handles.append(
                    layer.self_attn.register_forward_pre_hook(attention, with_kwargs=True)
                )
            elif not EXPERT.fullmatch(site):
                handles.append(layer.get_submodule(site).register_forward_pre_hook(plain(site)))
        if any(EXPERT.fullmatch(site) for site in sites):
            handles.append(layer.mlp.experts.register_forward_pre_hook(experts))
        try:
            for j, x in enumerate(self.hidden):
                pos = torch.arange(x.shape[1], device=self.device)
                mask = torch.full((len(pos), len(pos)), float("-inf"), device=self.device)
                self.hidden[j] = layer(
                    x,
                    attention_mask=mask.triu(1)[None, None],
                    position_ids=pos[None],
                    position_embeddings=self.rotary(x, pos[None]),
                )
        finally:
            for handle in handles:
                handle.remove()
        return hessians

    def head(self, norm_weight):
        """The Hessian of the head's input: the final RMSNorm of the last layer's rows."""
        norm = self.hf.MiniCPM5MoeRMSNorm(self.cfg.hidden_size, self.cfg.rms_norm_eps)
        norm.weight.data = norm_weight.float().to(self.device)
        stats = Hessian(self.cfg.hidden_size)
        for x in self.hidden:
            stats.add(norm(x))
        return stats.get()


def _save(out, shard, tensors, index):
    write_tensors(out / shard, {name: t.cpu() for name, t in tensors.items()})
    index.update(dict.fromkeys(tensors, shard))


@torch.no_grad()
def export_minicpm5(
    cfg, model_dir, out_dir, spec, device, data_dir, method, bfp8, manifest_format, source_revision
):
    """Write variant `spec` of the MiniCPM5 MoE checkpoint in model_dir to out_dir."""
    src, out = Path(model_dir), Path(out_dir)
    tc = json.loads((src / "config.json").read_text())
    check_config(tc)
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"{out}: the output directory is not empty")
    variant = parse(spec, FAMILY, cfg["quant"]["damp"])
    layers = cfg["model"].get("layers", tc["num_hidden_layers"])
    if any(variant.of("router", i) != "bf16" for i in range(layers)):
        raise ValueError("MiniCPM5 MoE: the router keeps its stored precision")
    variant.fmt.pop("ab")  # no such projections here
    out.mkdir(parents=True, exist_ok=True)
    ckpt = Checkpoint(src, FAMILY.prefix, device=device)
    manifest = {
        "layers": {},
        "family": FAMILY.name,
        "model": cfg["model"]["name"],
        "variant": variant.tag(),
        "online_block": 0,
        "online_signs": None,
        **rounding_record(variant, method, bfp8),
    }
    if source_revision:
        manifest["source_revision"] = source_revision
    index = {}
    start = time.monotonic()
    with torch.device(device):
        cal = Calibration(cfg, ckpt, data_dir) if variant.gptq else None
        for i in range(layers):
            path = f"layers.{i}."
            raw = {k.removeprefix(path): v for k, v in ckpt.raw_layer(i).items()}
            if not raw:
                raise ValueError(f"missing MiniCPM5 decoder layer {i}")
            formats, sites = {}, {}
            for key in raw:
                if key.endswith(".weight") and (proj := projection(key.removesuffix(".weight"))):
                    formats[key] = variant.of(proj.group, i)
                    if uses_gptq(formats[key], bfp8):
                        sites[key] = proj.site
            stats = cal.layer(i, raw, set(sites.values())) if cal is not None else {}
            preps, fallbacks, remaining = {}, set(), Counter(sites.values())
            worst = 0.0
            for key, fmt in formats.items():
                if fmt == "bf16":
                    continue
                site = sites.get(key)
                if cal is not None and site is not None and site not in preps:
                    hessian = stats.pop(site, None)
                    if hessian is not None and hessian.n:
                        preps[site] = gptq_prep(hessian.get(), True, variant.damp)
                    elif EXPERT.fullmatch(site):
                        preps[site] = None  # no calibration row reached this expert
                    else:
                        raise ValueError(f"MiniCPM5 GPTQ layer {i}: no calibration rows for {site}")
                if cal is not None and site is not None and preps[site] is None:
                    fallbacks.add(key)
                w = raw[key].float()
                rounded = round_matrix(w, fmt, preps.get(site), method, bfp8)
                worst = max(worst, float((rounded - w).norm() / w.norm().clamp_min(1e-30)))
                raw[key] = matrix(key.removesuffix(".weight"), rounded, fmt)[key]
                if cal is not None and site is not None:
                    remaining[site] -= 1
                    if not remaining[site]:
                        del preps[site]
            _save(
                out,
                f"layers-{i:02d}.safetensors",
                {f"model.{path}{k}": v for k, v in raw.items()},
                index,
            )
            manifest["layers"][str(i)] = {
                k.removesuffix(".weight"): {
                    "format": fmt,
                    "online": False,
                    **({"rounding": "rtn", "calibration_rows": 0} if k in fallbacks else {}),
                }
                for k, fmt in formats.items()
            }
            del raw, stats, preps
            print(
                f"layer {i}: worst relative error {worst:.4f}, {len(fallbacks)} uncalibrated "
                f"experts' matrices, {time.monotonic() - start:.0f} s",
                flush=True,
            )

        head = "lm_head.weight"
        fmt = variant.of("lm_head")
        norm = ckpt.get("model.norm.weight")
        prep = (
            gptq_prep(cal.head(norm), True, variant.damp)
            if cal is not None and uses_gptq(fmt, bfp8)
            else None
        )
        w = round_matrix(ckpt.get(head).float(), fmt, prep, method, bfp8)
        _save(
            out, "head.safetensors", {"model.norm.weight": norm, **matrix("lm_head", w, fmt)}, index
        )
    manifest["lm_head"] = fmt
    if manifest_format >= 2:
        manifest["lm_head_tensor"] = head

    dropped = tuple(f"model.layers.{i}." for i in range(layers, tc["num_hidden_layers"]))
    rest = ckpt._read(
        [name for name in ckpt.index if name not in index and not name.startswith(dropped)]
    )
    _save(out, "rest.safetensors", rest, index)
    if layers != tc["num_hidden_layers"]:
        tc["num_hidden_layers"] = layers
        if "mlp_layer_types" in tc:
            tc["mlp_layer_types"] = tc["mlp_layer_types"][:layers]
        (out / "config.json").write_text(json.dumps(tc, indent=2) + "\n")
    for name in (
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "generation_config.json",
        "chat_template.jinja",
    ):
        if (src / name).is_file() and not (out / name).exists():
            shutil.copyfile(src / name, out / name)
    (out / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"quant4": variant.tag()}, "weight_map": index})
    )
    (out / MANIFEST).write_text(json.dumps(manifest, indent=2))
    print(f"{out}: {variant.tag()}, {time.monotonic() - start:.0f} s", flush=True)
    return out
