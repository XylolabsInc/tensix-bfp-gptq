# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Stream GigaChat4's numbered experts and fused GDN weights onto the Tensix grids."""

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
    "self_attn.in_proj_qkvz": Proj("gdn_in", "attention"),
    "self_attn.out_proj": Proj("gdn_out", "self_attn.out_proj"),
    "self_attn.q_a_proj": Proj("attn_qkv", "attention"),
    "self_attn.q_b_proj": Proj("attn_qkv", "self_attn.q_b_proj"),
    "self_attn.kv_a_proj_with_mqa": Proj("attn_qkv", "attention"),
    "self_attn.kv_b_proj": Proj("attn_qkv", "self_attn.kv_b_proj"),
    "self_attn.gate_proj": Proj("attn_o", "attention"),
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
    "gigachat4",
    "model.",
    0.0,
    LINEARS,
    ("gdn_in", "gdn_out", "attn_qkv", "attn_o", "mlp_gate_up", "mlp_down", "experts", "lm_head"),
)


def projection(name):
    if match := EXPERT.fullmatch(name):
        site = name if match[2] == "down_proj" else f"mlp.experts.{match[1]}.gate_proj"
        return Proj("experts", site)
    return LINEARS.get(name)


def _save(out, shard, tensors, index):
    write_tensors(out / shard, {name: t.cpu() for name, t in tensors.items()})
    index.update(dict.fromkeys(tensors, shard))


class Calibration:
    """Run the checkpoint's local Transformers classes one layer at a time for GPTQ."""

    def __init__(self, cfg, ckpt, data_dir):
        from transformers import AutoConfig
        from transformers.dynamic_module_utils import get_class_from_dynamic_module

        src = str(ckpt.dir.resolve())
        self.cfg = AutoConfig.from_pretrained(src, trust_remote_code=True, local_files_only=True)
        self.cfg._attn_implementation = "eager"
        module = self.cfg.auto_map["AutoModel"].rsplit(".", 1)[0]

        def cls(name):
            return get_class_from_dynamic_module(
                f"{module}.GigaChat4{name}", src, local_files_only=True
            )

        self.decoder = cls("DecoderLayer")
        self.rotary = cls("RotaryEmbedding")(self.cfg).to(ckpt.device)
        self.norm = cls("GatedNorm")
        self.device = ckpt.device
        seqs = _calib_tokens(cfg, ckpt.dir, Path(data_dir) if data_dir else data.default_dir())
        if not seqs:
            raise ValueError("GigaChat4 GPTQ needs at least one complete calibration sequence")
        self.hidden = [ckpt.embed(seq).float() for seq in seqs]

    def layer(self, i, raw, sites):
        with torch.device("meta"):
            layer = self.decoder(self.cfg, i)
        layer.load_state_dict({k: v.float() for k, v in raw.items()}, assign=True, strict=True)
        layer.eval()
        hessians = {}

        def hook(site):
            def record(_module, args):
                x = args[0]
                if site not in hessians:
                    hessians[site] = Hessian(x.shape[-1])
                hessians[site].add(x)

            return record

        for site in sites:
            path = site
            if site == "attention":
                path = (
                    "self_attn.in_proj_qkvz"
                    if layer.layer_type == "linear_attention"
                    else "self_attn.q_a_proj"
                )
            layer.get_submodule(path).register_forward_pre_hook(hook(site))

        for j, x in enumerate(self.hidden):
            pos = torch.arange(x.shape[1], device=self.device)
            mask = torch.full((len(pos), len(pos)), float("-inf"), device=self.device).triu(1)
            self.hidden[j] = layer(
                x,
                attention_mask=mask[None, None],
                cache_position=pos,
                position_embeddings=self.rotary(x, pos[None]),
            )
        return hessians

    def head(self, raw):
        c = self.cfg
        with torch.device("meta"):
            norm = self.norm(c.hidden_size, c.rms_norm_eps, c.layernorm_gating_weight)
        norm.load_state_dict(
            {k.removeprefix("model.norm."): v.float() for k, v in raw.items()}, assign=True
        )
        stats = Hessian(c.hidden_size)
        for x in self.hidden:
            stats.add(norm(x))
        return stats.get()


@torch.no_grad()
def export_gigachat4(
    cfg, model_dir, out_dir, spec, device, data_dir, method, bfp8, manifest_format, source_revision
):
    src, out = Path(model_dir), Path(out_dir)
    tc = json.loads((src / "config.json").read_text())
    if tc.get("model_type") != FAMILY.name or tc.get("tie_word_embeddings"):
        raise ValueError("expected an untied GigaChat4 checkpoint")
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"{out}: the output directory is not empty")
    variant = parse(spec, FAMILY, cfg["quant"]["damp"])
    if any(variant.of("router", i) != "bf16" for i in range(tc["num_hidden_layers"])):
        raise ValueError("GigaChat4 routing weights retain their original precision")
    variant.fmt.pop("ab")  # Fused BA is a BF16 control, outside the quantized groups.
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
        for i in range(tc["num_hidden_layers"]):
            path = f"layers.{i}."
            raw = {k.removeprefix(path): v for k, v in ckpt.raw_layer(i).items()}
            if not raw:
                raise ValueError(f"missing GigaChat4 decoder layer {i}")
            formats = {}
            sites = {}
            for key in raw:
                if key.endswith(".weight") and (proj := projection(key.removesuffix(".weight"))):
                    formats[key] = variant.of(proj.group, i)
                    if uses_gptq(formats[key], bfp8):
                        sites[key] = proj.site
            stats = cal.layer(i, raw, set(sites.values())) if cal is not None else {}
            preps = {}
            remaining = Counter(sites.values())
            fallbacks = set()
            for key, fmt in formats.items():
                if fmt == "bf16":
                    continue
                site = sites.get(key)
                if cal is not None and site is not None and site not in preps:
                    hessian = stats.pop(site, None)
                    if hessian is not None and hessian.n:
                        preps[site] = gptq_prep(hessian.get(), True, variant.damp)
                    elif EXPERT.fullmatch(site):
                        preps[site] = None
                    else:
                        raise ValueError(
                            f"GigaChat4 GPTQ layer {i}: no calibration rows for {site}"
                        )
                if cal is not None and site is not None and preps[site] is None:
                    fallbacks.add(key)
                rounded = round_matrix(raw[key], fmt, preps.get(site), method, bfp8)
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
            print(f"layer {i}: {time.monotonic() - start:.0f} s", flush=True)

        head = "lm_head.weight"
        fmt = variant.of("lm_head")
        final_norm = ckpt._read([k for k in ckpt.index if k.startswith("model.norm.")])
        prep = (
            gptq_prep(cal.head(final_norm), True, variant.damp)
            if cal is not None and uses_gptq(fmt, bfp8)
            else None
        )
        w = round_matrix(ckpt.get(head), fmt, prep, method, bfp8)
        _save(out, "head.safetensors", {**final_norm, **matrix("lm_head", w, fmt)}, index)
    manifest["lm_head"] = fmt
    if manifest_format >= 2:
        manifest["lm_head_tensor"] = head

    rest = ckpt._read([name for name in ckpt.index if name not in index])
    _save(out, "rest.safetensors", rest, index)
    for name in (
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "generation_config.json",
        "chat_template.jinja",
        "configuration_gigachat4.py",
        "modeling_gigachat4.py",
        "LICENSE",
        "LICENSE.txt",
    ):
        if (src / name).is_file():
            shutil.copyfile(src / name, out / name)
    (out / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"quant4": variant.tag()}, "weight_map": index})
    )
    (out / MANIFEST).write_text(json.dumps(manifest, indent=2))
    print(f"{out}: {variant.tag()}, {time.monotonic() - start:.0f} s", flush=True)
    return out
