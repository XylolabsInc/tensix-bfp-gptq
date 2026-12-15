# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Host tests for Qwen4 MoE (`qwen4_moe`) config, variant parsing, INT2-b32 PLE packing,
Jacobi coordinate descent, and end-to-end tiny checkpoint export."""

import hashlib
import json
import random
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from tensix_bfp import export as E
from tensix_bfp import qwen4 as Q
from tensix_bfp.bfp import bfp, on_grid

ROOT = Path(__file__).resolve().parents[1]
WORDS = [f"w{i}" for i in range(200)]


def _tokenizer_json(path: Path):
    from tokenizers import Tokenizer, models, pre_tokenizers

    vocab = {"[UNK]": 0, "<s>": 1, "</s>": 2, **{w: i + 3 for i, w in enumerate(WORDS)}}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.save(str(path))


def _tiny_qwen4_checkpoint(dst: Path, *, ple_embed_dim: int = 64, heads_per_ngram: int = 8):
    tf_cfg = pytest.importorskip("transformers.models.qwen4_moe.configuration_qwen4_moe")
    tf_mod = pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")

    torch.manual_seed(42)
    cfg = tf_cfg.Qwen4MoeTextConfig(
        vocab_size=256,
        hidden_size=64,
        num_hidden_layers=3,
        layer_types=["linear_attention", "linear_attention", "full_attention"],
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=64,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_conv_kernel_dim=4,
        output_gate_type="sigmoid",
        num_experts=16,
        num_experts_per_tok=4,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        hc_count=4,
        hc_lowrank=32,
        ple_layer_ids=[2],
        ple_embed_dim=ple_embed_dim,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=heads_per_ngram,
        ngram_vocab_size_base=16,
        make_ngram_vocab_size_divisible_by=16,
        split_ngram_parts=2,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=64,
        indexer_budget=256,
        indexer_compress_ratio=4,
        eos_token_id=2,
        bos_token_id=1,
        pad_token_id=None,
        tie_word_embeddings=False,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000000,
            "partial_rotary_factor": 1.0,
            "mrope_interleaved": True,
            "mrope_section": [11, 11, 10],
        },
    )
    model = tf_mod.Qwen4MoeForCausalLM(cfg).eval()
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "norm" in name:
                param.uniform_(-0.2, 0.2)
            elif param.is_floating_point():
                param.normal_(0.0, 0.05)
    dst.mkdir(parents=True, exist_ok=True)
    # Save config + state dict (including sharded PLE table to exercise streaming shards).
    cfg.save_pretrained(dst)
    sd = {
        k: (v.to(torch.bfloat16) if v.is_floating_point() else v)
        for k, v in model.state_dict().items()
    }
    ple_key = "model.layers.1.ple.ple_embedding.ngram_embedding.weight"
    ple_w = sd.pop(ple_key)
    half = ple_w.shape[0] // 2
    sd["model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"] = ple_w[
        :half
    ].contiguous()
    sd["model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight"] = ple_w[
        half:
    ].contiguous()
    save_file(sd, str(dst / "model.safetensors"))
    (dst / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(sd, "model.safetensors")})
    )
    _tokenizer_json(dst / "tokenizer.json")
    return dst


def test_qwen4_config_loads():
    cfg = E.load_config(ROOT / "configs/qwen4-35b-a3b.toml")
    assert cfg["model"]["family"] == "qwen4_moe"
    assert cfg["model"]["name"] == "qwen4-35b-a3b"
    assert cfg["quant"]["ple_format"] == "bfp4"
    assert len(cfg["quant"]["variants"]) >= 2
    for spec in cfg["quant"]["variants"]:
        v = Q.parse_variant(spec, damp=cfg["quant"]["damp"])
        assert v.of("experts") == "bfp4"
        assert v.of("attn_qkv") == "bfp8"
        assert v.of("gdn_in") == "bfp8"
        assert v.of("shared_mlp") == "bfp8"
        assert v.of("lm_head") == "bfp8"
        assert v.of("router") == "bf16"
        assert v.of("hc") == "bf16"
        assert v.of("ab") == "bf16"


def test_qwen4_variant_parsing_and_refusals():
    v = Q.parse_variant(
        "experts=bfp4,dense=bfp8,lm_head=bfp8,ple=int2_b32_sym,cd=2,gptq,experts@0=bfp8"
    )
    assert v.gptq is True and v.cd_sweeps == 2 and v.ple_format == "int2_b32_sym"
    assert v.of("experts", 0) == "bfp8" and v.of("experts", 1) == "bfp4"
    assert v.of("gdn_in") == "bfp8" and v.of("shared_mlp") == "bfp8"
    assert v.of("hc") == "bf16" and v.of("ple_proj") == "bf16" and v.of("indexer") == "bf16"

    for bad in (
        "router=bfp8",
        "router@0=bfp4",
        "ple=int4",
        "all=fp8",
        "unknown=bfp4",
        "cd=-1",
        "lm_head@0=bfp8",
    ):
        with pytest.raises(ValueError):
            Q.parse_variant(bad)

    with pytest.raises(ValueError, match="qwen4_moe"):
        E.export(
            {"model": {"family": "qwen3"}, "quant": {"damp": 0.1}},
            "m",
            "o",
            "all=bfp8",
            ple_format="bfp4",
        )


def test_ple_int2_b32_sym_roundtrip_and_streaming(tmp_path):
    gen = torch.Generator().manual_seed(19)
    rows = 51  # non-multiple of 16 across two shards
    w = torch.randn((rows, 128), generator=gen).bfloat16()
    w[0].zero_()
    p_i32, sc = Q.pack_ple_int2_b32_sym(w)
    pages = Q.pack_ple_int2_pages(p_i32, sc)
    assert pages.shape == (4, 160)
    recon = Q.dequant_ple_int2_b32_sym(p_i32, sc)
    assert torch.equal(recon[0], torch.zeros_like(recon[0]))
    mse = (recon[1:].float() - w[1:].float()).pow(2).mean().item()
    var = w[1:].float().pow(2).mean().item()
    assert mse / var < 0.14

    # Streaming across two unevenly-sized shards must match single-shot packing byte-for-byte.
    src = tmp_path / "src"
    src.mkdir()
    k0 = "model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"
    k1 = "model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight"
    save_file({k0: w[:23].contiguous(), k1: w[23:].contiguous()}, str(src / "model.safetensors"))
    ckpt = E.Checkpoint(src, "model.", device="cpu")
    out_bin = tmp_path / Q.PLE_SIDECAR_BIN
    meta_t = {
        "layer_multipliers": torch.tensor([11, 23, 37], dtype=torch.int64),
        "ngram_heads_vocab_sizes": torch.full((16,), 17, dtype=torch.int64),
        "ngram_heads_offsets": torch.arange(16, dtype=torch.int64) * 17,
    }
    meta = Q.stream_pack_ple_int2(ckpt, [k0, k1], out_bin, meta_t, chunk_rows=10)
    expected_bytes = pages.numpy().tobytes()
    actual_bytes = out_bin.read_bytes()
    assert actual_bytes == expected_bytes
    assert meta["total_rows"] == rows and meta["page_bytes"] == 640
    assert meta["sha256"] == hashlib.sha256(expected_bytes).hexdigest()


def test_jacobi_cd_monotone_and_on_grid():
    gen = torch.Generator().manual_seed(3)
    w = torch.randn((32, 32), generator=gen) * 0.1
    x = torch.randn((128, 32), generator=gen)
    h = (x.T @ x) / len(x)
    q0 = E.bfp_weight(w, 3)

    def obj(q):
        d = q - w
        h_d = h.clone()
        h_d.diagonal().add_(0.1 * h_d.diagonal().mean())
        return float((d @ h_d * d).sum())

    q1 = Q.refine_bfp4_cd(w, q0, h, sweeps=2, damp=0.1)
    assert on_grid(q1, "bfp4")
    assert obj(q1) <= obj(q0) + 1e-6


@pytest.mark.parametrize(
    "variant,ple_dim,heads_per_ngram",
    [
        ("experts=bfp4,dense=bfp8,lm_head=bfp8,ple=bfp4", 256, 8),
        ("experts=bfp4,dense=bfp8,lm_head=bfp8,ple=bfp4,gptq", 256, 8),
        ("experts=bfp4,dense=bfp8,lm_head=bfp8,ple=int2_b32_sym,gptq", 256, 1),
    ],
    ids=["rtn_bfp4", "gptq_bfp4", "gptq_int2_ple"],
)
def test_qwen4_end_to_end_export(tmp_path, variant, ple_dim, heads_per_ngram):
    src = _tiny_qwen4_checkpoint(
        tmp_path / "base", ple_embed_dim=ple_dim, heads_per_ngram=heads_per_ngram
    )
    data = tmp_path / "data"
    data.mkdir()
    rnd = random.Random(7)
    (data / "calib_en.txt").write_text(" ".join(rnd.choice(WORDS) for _ in range(1200)))

    cfg_path = tmp_path / "qwen4.toml"
    cfg_path.write_text(
        '[model]\nname = "tiny-qwen4"\nfamily = "qwen4_moe"\n'
        '[calib]\ntexts = ["calib_en"]\ntokens = 128\nseq = 32\n'
        "[quant]\ndamp = 0.1\n"
    )
    out = tmp_path / "out"
    rc = E.main(
        [
            "--config",
            str(cfg_path),
            "--model",
            str(src),
            "--out",
            str(out),
            "--variant",
            variant,
            "--device",
            "cpu",
            "--data",
            str(data),
        ]
    )
    assert rc == 0

    # verify_grid.py validates every declared BFP4/BFP8 matrix (including 3D routed experts).
    r = subprocess.run(
        [sys.executable, str(ROOT / "tools/verify_grid.py"), str(out)],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stdout + r.stderr
    assert "0 off the grid" in r.stdout

    man = json.loads((out / "quant4.json").read_text())
    assert man["family"] == "qwen4_moe"
    assert man["lm_head"] == "bfp8"
    assert man["layers"]["0"][Q.EXPERT_GU]["format"] == "bfp4"
    assert man["layers"]["0"][Q.EXPERT_DOWN]["format"] == "bfp4"
    assert man["layers"]["0"]["linear_attn.in_proj_qkv"]["format"] == "bfp8"
    assert man["layers"]["0"]["linear_attn.in_proj_a"]["format"] == "bf16"
    assert man["layers"]["0"]["mlp.gate"]["format"] == "bf16"
    assert man["layers"]["0"]["attn_hyper_connection.input_mix_weight_down"]["format"] == "bf16"
    assert man["layers"]["2"]["self_attn.q_proj"]["format"] == "bfp8"
    assert man["layers"]["2"]["self_attn.indexer.index_qk_proj"]["format"] == "bf16"

    # Control tensors must remain bit-exact BF16 copies of source weights.
    base_t = load_file(str(src / "model.safetensors"))
    l0 = load_file(str(out / "layers-00.safetensors"))
    for control in (
        "model.layers.0.mlp.gate.weight",
        "model.layers.0.mlp.shared_expert_gate.weight",
        "model.layers.0.linear_attn.in_proj_a.weight",
        "model.layers.0.attn_hyper_connection.input_mix_weight_down.weight",
        "model.layers.0.attn_hyper_connection.hc_norm.weight",
    ):
        assert torch.equal(l0[control], base_t[control]), control

    wm = json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]
    if "int2_b32_sym" in variant:
        assert man["ple_format"] == "int2_b32_sym"
        assert (out / Q.PLE_SIDECAR_BIN).is_file()
        assert (out / Q.PLE_SIDECAR_JSON).is_file()
        sidecar = man["ple_sidecar"]
        assert sidecar["page_bytes"] == 640
        assert (
            sidecar["sha256"] == hashlib.sha256((out / Q.PLE_SIDECAR_BIN).read_bytes()).hexdigest()
        )
        assert not any("ngram_embedding" in k for k in wm)
    else:
        assert man["ple_format"] == "bfp4"
        ple_shard = load_file(str(out / "ple-01.safetensors"))
        for k, t in ple_shard.items():
            assert torch.equal(bfp(t.float(), 3, block=16), t.float()), k
