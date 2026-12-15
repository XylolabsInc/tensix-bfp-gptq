# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Unit tests for Cohere-Transcribe-2.0 and 2.0-Nano portable component exporter."""

import json
import sys
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tensix_bfp import bfp, export  # noqa: E402


def _make_tiny_cohere_v2(root, *, with_align=True):
    root.mkdir(parents=True, exist_ok=True)
    d, h, dk, ff, nl = 64, 2, 32, 128, 1
    dd, dh, dkv, ddk, dff, ndl, vocab = 64, 2, 1, 32, 128, 1, 64
    sub_c = 16
    cfg = {
        "model_type": "cohere_asr_v2",
        "vocab_size": vocab,
        "encoder_config": {
            "hidden_size": d,
            "num_attention_heads": h,
            "head_dim": dk,
            "intermediate_size": ff,
            "conv_kernel_size": 9,
            "num_hidden_layers": nl,
            "rms_norm_eps": 2.44140625e-10,
            "rope_parameters": {"rope_theta": 10000.0},
            "feed_forward_residual_scale": 0.5,
            "subsampling_conv_channels": sub_c,
        },
        "decoder_config": {
            "hidden_size": dd,
            "num_attention_heads": dh,
            "num_key_value_heads": dkv,
            "head_dim": ddk,
            "intermediate_size": dff,
            "num_hidden_layers": ndl,
            "vocab_size": vocab,
            "rms_norm_eps": 2.44140625e-10,
            "rope_parameters": {"rope_theta": 10000.0},
        },
    }
    if with_align:
        cfg["alignment_head_config"] = {
            "word_timestamp_layer": 0,
            "vocab_size": 32,
            "word_boundary_layer": 0,
            "hidden_size": 32,
            "kernel_size": 3,
            "word_boundary_dilations": [1, 2],
        }
    (root / "config.json").write_text(json.dumps(cfg))

    gen = torch.Generator().manual_seed(11)

    def r(*s):
        return (torch.randn(s, generator=gen) * 0.1).to(torch.bfloat16)

    def pos(*s):
        return (torch.rand(s, generator=gen) + 0.5).to(torch.bfloat16)

    tensors = {
        "encoder.pre_encode.conv.0.weight": r(sub_c, 1, 3, 3),
        "encoder.pre_encode.conv.0.bias": r(sub_c),
        "encoder.pre_encode.conv.2.weight": r(sub_c, 1, 3, 3),
        "encoder.pre_encode.conv.2.bias": r(sub_c),
        "encoder.pre_encode.conv.3.weight": r(sub_c, sub_c, 1, 1),
        "encoder.pre_encode.conv.3.bias": r(sub_c),
        "encoder.pre_encode.conv.5.weight": r(sub_c, 1, 3, 3),
        "encoder.pre_encode.conv.5.bias": r(sub_c),
        "encoder.pre_encode.conv.6.weight": r(sub_c, sub_c, 1, 1),
        "encoder.pre_encode.conv.6.bias": r(sub_c),
        "encoder.pre_encode.out.weight": r(d, sub_c * 16),
        "encoder.pre_encode.out.bias": r(d),
        "encoder.final_norm.weight": pos(d),
        "transf_decoder._decoder.encoder_bridge.weight": r(dd, d),
        "transf_decoder._decoder.embedding.token_embedding.weight": r(vocab, dd),
        "transf_decoder._decoder.final_norm.weight": pos(dd),
    }
    for i in range(nl):
        q = f"encoder.layers.{i}."
        for nk in ("norm_feed_forward1", "norm_self_att", "norm_conv", "norm_feed_forward2"):
            tensors[q + nk + ".weight"] = pos(d)
        for ff_name in ("feed_forward1", "feed_forward2"):
            tensors[q + ff_name + ".gate_proj.weight"] = r(ff, d)
            tensors[q + ff_name + ".gate_proj.bias"] = r(ff)
            tensors[q + ff_name + ".up_proj.weight"] = r(ff, d)
            tensors[q + ff_name + ".up_proj.bias"] = r(ff)
            tensors[q + ff_name + ".down_proj.weight"] = r(d, ff)
            tensors[q + ff_name + ".down_proj.bias"] = r(d)
        a = q + "self_attn."
        tensors[a + "linear_q.weight"] = r(d, d)
        tensors[a + "linear_k.weight"] = r(d, d)
        tensors[a + "linear_v.weight"] = r(d, d)
        tensors[a + "q_norm.weight"] = pos(dk)
        tensors[a + "k_norm.weight"] = pos(dk)
        tensors[a + "linear_out.weight"] = r(d, d)
        tensors[a + "linear_out.bias"] = r(d)
        c = q + "conv."
        tensors[c + "pointwise_conv1.weight"] = r(2 * d, d, 1)
        tensors[c + "pointwise_conv1.bias"] = r(2 * d)
        tensors[c + "depthwise_conv.weight"] = r(d, 1, 9)
        tensors[c + "depthwise_conv.bias"] = r(d)
        tensors[c + "batch_norm.weight"] = pos(d)
        tensors[c + "batch_norm.bias"] = r(d)
        tensors[c + "batch_norm.running_mean"] = r(d)
        tensors[c + "batch_norm.running_var"] = pos(d)
        tensors[c + "pointwise_conv2.weight"] = r(d, d, 1)
        tensors[c + "pointwise_conv2.bias"] = r(d)
    for i in range(ndl):
        q = f"transf_decoder._decoder.layers.{i}."
        sa, ca, mlp = q + "self_attention.", q + "cross_attention.", q + "ffn."
        tensors[q + "self_norm.weight"] = pos(dd)
        tensors[q + "cross_norm.weight"] = pos(dd)
        tensors[q + "ffn_norm.weight"] = pos(dd)
        tensors[sa + "q_proj.weight"] = r(dd, dd)
        tensors[sa + "k_proj.weight"] = r(dkv * ddk, dd)
        tensors[sa + "v_proj.weight"] = r(dkv * ddk, dd)
        tensors[sa + "q_norm.weight"] = pos(ddk)
        tensors[sa + "k_norm.weight"] = pos(ddk)
        tensors[sa + "o_proj.weight"] = r(dd, dd)
        tensors[ca + "q_proj.weight"] = r(dd, dd)
        tensors[ca + "k_proj.weight"] = r(dd, dd)
        tensors[ca + "v_proj.weight"] = r(dd, dd)
        tensors[ca + "q_norm.weight"] = pos(ddk)
        tensors[ca + "k_norm.weight"] = pos(ddk)
        tensors[ca + "o_proj.weight"] = r(dd, dd)
        tensors[mlp + "gate_proj.weight"] = r(dff, dd)
        tensors[mlp + "up_proj.weight"] = r(dff, dd)
        tensors[mlp + "down_proj.weight"] = r(dd, dff)
    if with_align:
        tensors["aux_ctc.heads.0.net.1.weight"] = r(32, d, 1)
        tensors["aux_ctc.heads.0.net.1.bias"] = r(32)
        tensors["aux_ctc.boundary_head.enc_proj.weight"] = r(32, d)
        tensors["aux_ctc.boundary_head.enc_proj.bias"] = r(32)
        tensors["aux_ctc.boundary_head.sub"] = r(8, 32)
        tensors["aux_ctc.boundary_head.mel_proj.weight"] = r(32, 128, 3)
        tensors["aux_ctc.boundary_head.mel_proj.bias"] = r(32)
        for bi in range(2):
            bp = f"aux_ctc.boundary_head.blocks.{bi}."
            tensors[bp + "norm.weight"] = pos(32)
            tensors[bp + "norm.bias"] = r(32)
            tensors[bp + "conv.weight"] = r(32, 32, 3)
            tensors[bp + "conv.bias"] = r(32)
            tensors[bp + "pw.weight"] = r(32, 32, 1)
            tensors[bp + "pw.bias"] = r(32)
        tensors["aux_ctc.boundary_head.out.weight"] = r(2, 32, 1)
        tensors["aux_ctc.boundary_head.out.bias"] = r(2)

    save_file(tensors, str(root / "model.safetensors"), metadata={"residual_stream_scale": "64"})
    return root


def test_cohere_v2_configs_load():
    for name in ("cohere-transcribe-2.0.toml", "cohere-transcribe-2.0-nano.toml"):
        cfg = export.load_config(ROOT / "configs" / name)
        assert cfg["model"]["family"] == "cohere_transcribe_v2"
        assert cfg["quant"]["variants"] == ["bfp8", "ff4"]


@pytest.mark.parametrize("variant", ["bfp8", "ff4"])
def test_cohere_v2_export_bf16_subsampling_and_exact_grids(tmp_path, variant):
    src = _make_tiny_cohere_v2(tmp_path / "src", with_align=True)
    out = tmp_path / f"out_{variant}"
    cfg = export.load_config(ROOT / "configs" / "cohere-transcribe-2.0-nano.toml")
    cfg["quant"]["buckets"] = [32, 64]

    export.export(cfg, src, out, variant, device="cpu")

    comp_doc = json.loads((out / "component.json").read_text())
    assert comp_doc["schema_version"] == 1
    comps = comp_doc["components"]
    for req in ("fe", "sub", "encoder_00", "decoder_00", "dec", "head", "align", "b32", "b64"):
        assert req in comps

    # Subsampling must remain strictly native BF16 to preserve residual_stream_scale precision.
    for info in comps["sub"]["tensors"].values():
        assert info["native_format"] == "bfloat16"

    # Encoder FFN uses bfloat4_b in ff4 and bfloat8_b in bfp8; weights must lie on exact grids.
    ff_fmt = "bfloat4_b" if variant == "ff4" else "bfloat8_b"
    short_fmt = "bfp4" if variant == "ff4" else "bfp8"
    with safe_open(str(out / "encoder_00.safetensors"), framework="pt") as f:
        gw = f.get_tensor(f"enc.0.ff1.gw.{ff_fmt}.tile")
        assert bfp.on_grid(gw.T, short_fmt)
        qkv = f.get_tensor("enc.0.qkv.w.bfloat8_b.tile")
        assert bfp.on_grid(qkv.T, "bfp8")

    man = json.loads((out / "quant4.json").read_text())
    assert man["subsampling_format"] == "bfloat16"
    assert man["encoder_ff_format"] == ff_fmt
    assert man["has_align"] is True
    assert (out / "MANIFEST").is_file()
