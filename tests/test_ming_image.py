# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Ming-Image-0.2-Design bundle export on a tiny random checkpoint."""

import json
import sys
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tensix_bfp import export, ming_image, packed  # noqa: E402

GEN = torch.Generator().manual_seed(7)


def _r(*shape, dtype=torch.bfloat16):
    return (torch.randn(shape, generator=GEN) * 0.1).to(dtype)


def make_tiny(root):
    """A Ming-Image checkpoint tree with every component at tile-aligned toy widths."""
    dim, heads, kv, head_dim, experts, moe = 64, 2, 1, 128, 8, 32
    llm = {
        "model_type": "bailing_moe_v2",
        "hidden_size": dim,
        "num_attention_heads": heads,
        "num_key_value_heads": kv,
        "head_dim": head_dim,
        "num_hidden_layers": 2,
        "first_k_dense_replace": 1,
        "intermediate_size": 96,
        "moe_intermediate_size": moe,
        "num_experts": experts,
        "num_experts_per_tok": 2,
        "n_group": 2,
        "topk_group": 1,
        "num_shared_experts": 1,
        "partial_rotary_factor": 0.5,
        "rope_theta": 600000,
        "rope_scaling": {"type": "video_rope", "factor": None},
        "routed_scaling_factor": 2.5,
        "rms_norm_eps": 1e-6,
        "vocab_size": 96,
        "image_patch_token": 90,
        "image_start_token": 91,
        "image_end_token": 92,
    }
    mllm = root / "mllm"
    mllm.mkdir(parents=True)
    (mllm / "config.json").write_text(
        json.dumps({"model_type": "bailingmm_moe_v2_lite", "llm_config": llm})
    )
    for name in ming_image.TOKENIZER_FILES:
        (mllm / name).write_text("{}")
    t = {
        "model.model.word_embeddings.weight": _r(96, dim),
        "model.model.norm.weight": _r(dim),
        "model.lm_head.weight": _r(96, dim),
        "vision.patch_embed.weight": _r(32, 32),
    }
    qkv_rows = (heads + 2 * kv) * head_dim
    for i in range(2):
        p = f"model.model.layers.{i}."
        t[p + "attention.query_key_value.weight"] = _r(qkv_rows, dim)
        t[p + "attention.dense.weight"] = _r(dim, heads * head_dim)
        t[p + "attention.q_norm.weight"] = _r(head_dim)
        t[p + "attention.k_norm.weight"] = _r(head_dim)
        t[p + "input_layernorm.weight"] = _r(dim)
        t[p + "post_attention_layernorm.weight"] = _r(dim)
        if i == 0:
            t[p + "mlp.gate_proj.weight"] = _r(96, dim)
            t[p + "mlp.up_proj.weight"] = _r(96, dim)
            t[p + "mlp.down_proj.weight"] = _r(dim, 96)
            continue
        for gate in ("gate", "image_gate", "audio_gate"):
            t[p + f"mlp.{gate}.weight"] = _r(experts, dim)
            t[p + f"mlp.{gate}.expert_bias"] = _r(experts)
        for e in [*range(experts), "shared"]:
            q = p + ("mlp.shared_experts." if e == "shared" else f"mlp.experts.{e}.")
            t[q + "gate_proj.weight"] = _r(moe, dim)
            t[q + "up_proj.weight"] = _r(moe, dim)
            t[q + "down_proj.weight"] = _r(dim, moe)
    save_file(t, str(mllm / "model.safetensors"))

    connector = root / "connector"
    connector.mkdir()
    ccfg = {
        "model_type": "qwen2",
        "hidden_size": 64,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "intermediate_size": 96,
        "num_hidden_layers": 1,
        "rope_theta": 1000000.0,
        "rms_norm_eps": 1e-6,
    }
    (connector / "config.json").write_text(json.dumps(ccfg))
    f32 = torch.float32
    c = {"model.embed_tokens.weight": _r(96, 64, dtype=f32), "model.norm.weight": _r(64, dtype=f32)}
    p = "model.layers.0."
    for proj, rows in (("q_proj", 64), ("k_proj", 32), ("v_proj", 32)):
        c[p + f"self_attn.{proj}.weight"] = _r(rows, 64, dtype=f32)
        c[p + f"self_attn.{proj}.bias"] = _r(rows, dtype=f32)
    c[p + "self_attn.o_proj.weight"] = _r(64, 64, dtype=f32)
    c[p + "mlp.gate_proj.weight"] = _r(96, 64, dtype=f32)
    c[p + "mlp.up_proj.weight"] = _r(96, 64, dtype=f32)
    c[p + "mlp.down_proj.weight"] = _r(64, 96, dtype=f32)
    c[p + "input_layernorm.weight"] = _r(64, dtype=f32)
    c[p + "post_attention_layernorm.weight"] = _r(64, dtype=f32)
    save_file(c, str(connector / "model.safetensors"))

    mlp = root / "mlp"
    mlp.mkdir()
    (mlp / "config.json").write_text(
        json.dumps({"img_gen_scales": [4], "selected_hidden_states_layers": [1, 2]})
    )
    m = {
        "query_tokens_dict.4x4": _r(16, dim, dtype=f32),
        "proj_in.weight": _r(64, dim, dtype=f32),
        "proj_in.bias": _r(64, dtype=f32),
        "proj_out.weight": _r(64, 64, dtype=f32),
        "proj_out.bias": _r(64, dtype=f32),
        "proj_directvlm.0.weight": _r(2 * dim, dtype=f32),
        "proj_directvlm.1.weight": _r(96, 2 * dim, dtype=f32),
        "proj_directvlm.1.bias": _r(96, dtype=f32),
    }
    save_file(m, str(mlp / "model.safetensors"))

    dit = root / "transformer"
    dit.mkdir()
    dcfg = {
        "_class_name": "DiffusionTransformer",
        "dim": 96,
        "n_heads": 3,
        "n_kv_heads": 3,
        "n_layers": 1,
        "n_refiner_layers": 1,
        "axes_dims": [8, 12, 12],
        "axes_lens": [20480, 512, 512],
        "rope_theta": 256.0,
        "in_channels": 16,
        "cap_feat_dim": 64,
        "alignment_padding_mode": "zero_masked",
    }
    (dit / "config.json").write_text(json.dumps(dcfg))
    d = {}
    for group in ("layers.0.", "noise_refiner.0.", "context_refiner.0."):
        for proj in ("to_q", "to_k", "to_v", "to_out.0"):
            d[group + f"attention.{proj}.weight"] = _r(96, 96)
        d[group + "attention.norm_q.weight"] = _r(32)
        d[group + "attention.norm_k.weight"] = _r(32)
        d[group + "feed_forward.w1.weight"] = _r(256, 96)
        d[group + "feed_forward.w3.weight"] = _r(256, 96)
        d[group + "feed_forward.w2.weight"] = _r(96, 256)
    d["cap_embedder.0.weight"] = _r(64)
    save_file(d, str(dit / "diffusion_pytorch_model.safetensors"))

    vae = root / "vae"
    vae.mkdir()
    (vae / "config.json").write_text(json.dumps({"_class_name": "AutoencoderKLQwenImage"}))
    v = {
        "decoder.conv_in.weight": _r(32, 16, 3, 3, 3),
        "decoder.conv_in.bias": _r(32),
        "decoder.norm_out.gamma": _r(32, 1, 1, 1),
        "decoder.up_blocks.0.upsamplers.0.time_conv.weight": _r(64, 32, 3, 1, 1),
        "encoder.conv_in.weight": _r(32, 3, 3, 3, 3),
        "post_quant_conv.weight": _r(16, 16, 1, 1, 1),
        "quant_conv.weight": _r(32, 32, 1, 1, 1),
    }
    save_file(v, str(vae / "diffusion_pytorch_model.safetensors"))
    sched = root / "scheduler"
    sched.mkdir()
    (sched / "scheduler_config.json").write_text(
        json.dumps({"_class_name": "FlowMatchEulerDiscreteScheduler", "shift": 6.0})
    )
    return root, t


def _load(component):
    index = json.loads((component / packed.INDEX).read_text())["weight_map"]
    pack = component / packed.PACK_JSON
    records = json.loads(pack.read_text())["tensors"] if pack.exists() else {}
    out = {}
    for name, shard in index.items():
        with safe_open(component / shard, framework="pt") as f:
            value = f.get_tensor(name)
        out[name] = packed.unpack_tensor(value, records[name]) if name in records else value
    return out, records


@pytest.mark.parametrize("variant", ["bfp8", "mixed"])
def test_ming_image_export(tmp_path, variant):
    src, source = make_tiny(tmp_path / "src")
    cfg = export.load_config(ROOT / "configs" / "ming-image-0.2-design.toml")
    out = ming_image.export_ming_image(cfg, src, tmp_path / "out", variant)
    root = json.loads((out / "config.json").read_text())
    assert root["model_type"] == "bailingmm_moe_v2_lite"
    assert root["precision_recipe"] == variant
    assert set(root["components"]) == set(ming_image.COMPONENTS)
    manifest = json.loads((out / "manifest.json").read_text())["files"]
    assert "mllm/rotary.safetensors" in manifest and "transformer/layout.json" in manifest

    mllm, records = _load(out / "mllm")
    assert "model.lm_head.weight" not in mllm and not any("audio" in k for k in mllm)
    experts = mllm["model.layers.1.mlp.experts.gate_proj.weight"]
    assert experts.shape == (8, 32, 64)
    fmt = "bfp4" if variant == "mixed" else "bfp8"
    assert records["model.layers.1.mlp.experts.gate_proj.weight"]["format"] == fmt
    stacked = torch.stack(
        [source[f"model.model.layers.1.mlp.experts.{e}.gate_proj.weight"] for e in range(8)]
    )
    rounded = packed.unpack_tensor(*_pack_record(stacked, fmt))
    assert torch.equal(experts, rounded)
    # Q rows: lanes 0-31, 64-95, 32-63, 96-127 of each source head.
    qkv = mllm["model.layers.0.attention.query_key_value.weight"]
    raw = source["model.model.layers.0.attention.query_key_value.weight"]
    on_grid = packed.unpack_tensor(*_pack_record(raw, "bfp8"))
    assert torch.equal(qkv[32:64], on_grid[64:96]) and torch.equal(qkv[64:96], on_grid[32:64])
    assert torch.equal(qkv[384:], on_grid[384:])  # V keeps its order
    gain = source["model.model.layers.0.attention.q_norm.weight"]
    assert torch.equal(mllm["model.layers.0.attention.q_norm.weight"][32:64], gain[64:96])

    with safe_open(out / "mllm" / "rotary.safetensors", framework="pt") as f:
        cos, sin, w = f.get_tensor("cos"), f.get_tensor("sin"), f.get_tensor("w_lanes")
    zero = ming_image.POSITION_OFFSET
    assert torch.equal(cos[zero, :32], torch.ones(32)) and torch.equal(sin[zero], torch.zeros(128))
    assert torch.equal(cos[:, 32:64], torch.ones_like(cos[:, 32:64]))
    assert w[0, :24].tolist() == [i % 2 for i in range(24)] and w[0, 24:64].sum() == 0

    vae, _ = _load(out / "vae")
    conv = source_vae(src)["decoder.conv_in.weight"]
    assert torch.equal(vae["decoder.conv_in.weight"], conv[:, :, -1])
    assert vae["decoder.norm_out.gamma"].shape == (32,)
    assert "decoder.post_quant_conv.weight" in vae
    assert not any("time_conv" in k or k.startswith("encoder") for k in vae)

    condition, _ = _load(out / "condition")
    assert condition["query_tokens"].dtype == torch.bfloat16
    dit, dit_records = _load(out / "transformer")
    assert dit_records["layers.0.feed_forward.w1.weight"]["format"] == fmt
    assert dit_records["layers.0.attention.to_q.weight"]["format"] == "bfp8"
    assert "cap_embedder.0.weight" not in dit_records
    scheduler = json.loads((out / "scheduler" / "scheduler_config.json").read_text())
    assert scheduler["schedule_version"] == "fixed-shift-inclusive-zero-v1"


def source_vae(src):
    with safe_open(src / "vae" / "diffusion_pytorch_model.safetensors", framework="pt") as f:
        return {k: f.get_tensor(k) for k in f.keys()}  # noqa: SIM118


def _pack_record(value, fmt):
    tiles, record = packed.pack_tensor(value, fmt, at_pack=True)
    return tiles, record
