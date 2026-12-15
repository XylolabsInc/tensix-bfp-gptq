# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Maxwell MoE export on a tiny synthetic checkpoint: formats, grids, verbatim tensors, reduction."""

import json

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from tensix_bfp.bfp import on_grid
from tensix_bfp.export import export
from tensix_bfp.maxwell import EXPERTS, parse_variant

H, HEADS, KV, HD, E, W, SW, INTER, L, V = 64, 4, 2, 16, 4, 32, 32, 96, 4, 96
DENSE = [0, 1]


def _checkpoint(root):
    g = torch.Generator().manual_seed(0)

    def r(*shape):
        return (torch.randn(*shape, generator=g) * 0.05).to(torch.bfloat16)

    t = {"model.embed_tokens.weight": r(V, H), "lm_head.weight": r(V, H)}
    t["model.norm.weight"] = torch.ones(H, dtype=torch.bfloat16)
    t["model.hc_head.hc_head_fn"] = torch.randn(4, 4 * H, generator=g)
    t["model.hc_head.hc_head_base"] = torch.randn(4, generator=g)
    t["model.hc_head.hc_head_scale"] = torch.ones(1)
    for i in range(L):
        p = f"model.layers.{i}."
        t[p + "self_attn.q_proj.weight"] = r(HEADS * HD, H)
        t[p + "self_attn.k_proj.weight"] = r(KV * HD, H)
        t[p + "self_attn.v_proj.weight"] = r(KV * HD, H)
        t[p + "self_attn.o_proj.weight"] = r(H, HEADS * HD)
        t[p + "self_attn.indexer.linear_q_proj.weight"] = r(KV * HD, H)
        t[p + "self_attn.indexer.linear_k_proj.weight"] = r(HD, H)
        for n in ("q_layernorm", "k_layernorm", "indexer.q_layernorm", "indexer.k_layernorm"):
            t[f"{p}self_attn.{n}.weight"] = torch.ones(HD, dtype=torch.bfloat16)
        t[p + "input_layernorm.weight"] = torch.ones(H, dtype=torch.bfloat16)
        t[p + "post_attention_layernorm.weight"] = torch.ones(H, dtype=torch.bfloat16)
        for site in ("self_attn", "mlp"):
            q = f"{p}{site}_hyper_connection."
            t[q + "mapping_proj.weight"] = r(24, 4 * H)
            for a in ("alpha_pre", "alpha_post", "alpha_res"):
                t[q + a] = torch.full((1,), 0.01)
            t[q + "bias"] = torch.randn(24, generator=g)
        if i in DENSE:
            t[p + "block_sparse_moe.w1.weight"] = r(INTER, H)
            t[p + "block_sparse_moe.w3.weight"] = r(INTER, H)
            t[p + "block_sparse_moe.w2.weight"] = r(H, INTER)
            continue
        t[p + "block_sparse_moe.gate.weight"] = r(E, H)
        t[p + "block_sparse_moe.expert_bias"] = torch.randn(E, generator=g) * 1e-3
        for e in range(E):
            t[f"{p}{EXPERTS}{e}.w1.weight"] = r(W, H)
            t[f"{p}{EXPERTS}{e}.w3.weight"] = r(W, H)
            t[f"{p}{EXPERTS}{e}.w2.weight"] = r(H, W)
        for w, shape in (("w1", (SW, H)), ("w3", (SW, H)), ("w2", (H, SW))):
            t[f"{p}block_sparse_moe.shared_expert.{w}.weight"] = r(*shape)
    t["mtp_layers.0.e_proj.weight"] = r(H, H)
    t["mtp_layers.0.decoder_layer.block_sparse_moe.expert_bias"] = torch.zeros(E)
    root.mkdir()
    halves = sorted(t)
    shards = {"a.safetensors": halves[::2], "b.safetensors": halves[1::2]}
    wm = {}
    for shard, names in shards.items():
        save_file({n: t[n].contiguous() for n in names}, str(root / shard))
        wm.update(dict.fromkeys(names, shard))
    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wm}))
    cfg = {
        "model_type": "maxwell_moe",
        "hidden_size": H,
        "num_hidden_layers": L,
        "num_experts": E,
        "num_experts_per_tok": 2,
        "mlp_only_layers": DENSE,
        "block_sparse_gqa_layer_freq": [1] * L,
        "mtp_num_layers": 1,
    }
    (root / "config.json").write_text(json.dumps(cfg))
    (root / "tokenizer.json").write_text("{}")
    return t


def _run(tmp_path, spec, layers=None):
    src = tmp_path / "src"
    tensors = _checkpoint(src)
    model = {"name": "tiny-maxwell", "family": "maxwell_moe"}
    if layers is not None:
        model["layers"] = layers
    cfg = {"model": model, "quant": {"damp": 0.1, "variants": [spec]}}
    out = export(cfg, src, tmp_path / "out", spec, "cpu", None, "exp", "rtn", 2, False)
    index = json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]
    got = {}
    for shard in set(index.values()):
        with safe_open(str(out / shard), framework="pt") as f:
            for k in f.keys():  # noqa: SIM118
                got[k] = f.get_tensor(k)
    assert set(got) == set(index)
    return tensors, got, json.loads((out / "quant4.json").read_text()), out


def test_parse_variant():
    v = parse_variant("experts=bfp8")
    assert (v.of("experts"), v.of("attn_qkv"), v.of("lm_head"), v.of("indexer")) == (
        "bfp8",
        "bfp8",
        "bfp8",
        "bf16",
    )
    v = parse_variant("dense=bf16,experts@3=bfp8")
    assert v.of("shared_mlp") == "bf16" and v.of("experts", 2) == "bfp4"
    assert v.of("experts", 3) == "bfp8"
    for bad in ("gptq", "router=bfp8", "hc=bfp4", "experts=int4", "nope=bf16", "lm_head@1=bfp8"):
        with pytest.raises(ValueError):
            parse_variant(bad)


@pytest.mark.parametrize("fmt", ["bfp8", "bfp4"])
def test_export_grids_and_manifest(tmp_path, fmt):
    src, got, manifest, _ = _run(tmp_path, f"experts={fmt},dense=bfp8,lm_head=bfp8")
    assert manifest["family"] == "maxwell_moe" and manifest["lm_head_tensor"] == "lm_head.weight"
    assert set(got) == set(src)
    for i in range(L):
        layer = manifest["layers"][str(i)]
        assert layer["self_attn.q_proj"]["format"] == "bfp8"
        assert layer["self_attn.indexer.linear_q_proj"]["format"] == "bf16"
        if i in DENSE:
            assert "block_sparse_moe.w1" in layer and EXPERTS + "w1" not in layer
        else:
            assert {layer[EXPERTS + w]["format"] for w in ("w1", "w2", "w3")} == {fmt}
            assert not any(k.startswith(EXPERTS + "0") for k in layer)
        for proj, info in layer.items():
            names = (
                [f"model.layers.{i}.{EXPERTS}{e}.{proj[len(EXPERTS) :]}.weight" for e in range(E)]
                if proj.startswith(EXPERTS)
                else [f"model.layers.{i}.{proj}.weight"]
            )
            for n in names:
                assert got[n].dtype == torch.bfloat16 and on_grid(got[n], info["format"]), n
    assert on_grid(got["lm_head.weight"], "bfp8")
    quantized = {"lm_head.weight"} | {
        k for k in src if k.startswith("model.layers.") and k.endswith("proj.weight")
    }
    quantized |= {k for k in src if ".w1.weight" in k or ".w2.weight" in k or ".w3.weight" in k}
    quantized -= {k for k in src if "indexer" in k}
    quantized -= {k for k in src if "hyper_connection" in k}
    for k, t in src.items():
        if k not in quantized:
            assert t.dtype == got[k].dtype and torch.equal(t, got[k]), k
    bias = "model.layers.2.block_sparse_moe.expert_bias"
    assert got[bias].dtype == torch.float32


def test_reduced_copy(tmp_path):
    _, got, manifest, out = _run(tmp_path, "experts=bfp8", layers=3)
    cfg = json.loads((out / "config.json").read_text())
    assert cfg["num_hidden_layers"] == 3 and cfg["block_sparse_gqa_layer_freq"] == [1] * 3
    assert cfg["mtp_num_layers"] == 0 and cfg["mlp_only_layers"] == DENSE
    assert manifest["reduced_layers"] == 3 and sorted(manifest["layers"]) == ["0", "1", "2"]
    assert not any(k.startswith(("mtp_layers.", "model.layers.3.")) for k in got)
    assert {"model.embed_tokens.weight", "lm_head.weight", "model.hc_head.hc_head_fn"} <= set(got)


def test_gptq_refused(tmp_path):
    with pytest.raises(ValueError, match="GPTQ"):
        _run(tmp_path, "experts=bfp4,gptq")
