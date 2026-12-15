# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Unit tests for LemonDecider-4B-preview BFP exporter."""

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


def _make_tiny_lemon(root):
    root.mkdir(parents=True, exist_ok=True)
    dim, mlp_h, hv, _dv = 64, 128, 16, 16
    cfg = {
        "model_type": "lemondecider",
        "backbone_type": "qwen3_5",
        "attention_mode": "noncausal_full_attention",
        "num_hidden_layers": 2,
        "hidden_size": dim,
        "intermediate_size": mlp_h,
        "max_options": 255,
    }
    (root / "config.json").write_text(json.dumps(cfg))
    gen = torch.Generator().manual_seed(41)

    def r(*s):
        return (torch.randn(s, generator=gen) * 0.1).to(torch.bfloat16)

    tensors = {
        "backbone.visual.blocks.0.attn.qkv.weight": r(32, 32),
        "backbone.language_model.embed_tokens.weight": r(64, dim),
        "backbone.language_model.norm.weight": r(dim),
        "readout.weight": r(255, dim),
        # Layer 0: GDN
        "backbone.language_model.layers.0.linear_attn.in_proj_qkv.weight": r(3 * dim, dim),
        "backbone.language_model.layers.0.linear_attn.in_proj_z.weight": r(dim, dim),
        "backbone.language_model.layers.0.linear_attn.in_proj_a.weight": r(hv, dim),
        "backbone.language_model.layers.0.linear_attn.in_proj_b.weight": r(hv, dim),
        "backbone.language_model.layers.0.linear_attn.out_proj.weight": r(dim, dim),
        "backbone.language_model.layers.0.linear_attn.conv1d.weight": r(3 * dim, 1, 4),
        "backbone.language_model.layers.0.mlp.gate_proj.weight": r(mlp_h, dim),
        "backbone.language_model.layers.0.mlp.up_proj.weight": r(mlp_h, dim),
        "backbone.language_model.layers.0.mlp.down_proj.weight": r(dim, mlp_h),
        # Layer 1: non-causal full attention
        "backbone.language_model.layers.1.self_attn.q_proj.weight": r(2 * dim, dim),
        "backbone.language_model.layers.1.self_attn.k_proj.weight": r(dim, dim),
        "backbone.language_model.layers.1.self_attn.v_proj.weight": r(dim, dim),
        "backbone.language_model.layers.1.self_attn.o_proj.weight": r(dim, dim),
        "backbone.language_model.layers.1.mlp.gate_proj.weight": r(mlp_h, dim),
        "backbone.language_model.layers.1.mlp.up_proj.weight": r(mlp_h, dim),
        "backbone.language_model.layers.1.mlp.down_proj.weight": r(dim, mlp_h),
    }
    save_file(tensors, str(root / "model.safetensors"))
    return root


@pytest.mark.parametrize("variant", ["bfp8", "bfp4"])
def test_lemondecider_strips_visual_and_keeps_ab_bfp8(tmp_path, variant):
    src = _make_tiny_lemon(tmp_path / "src")
    out = tmp_path / f"out_{variant}"
    cfg = export.load_config(ROOT / "configs" / "lemondecider-4b.toml")
    cfg["quant"]["sweeps"] = 2

    export.export(cfg, src, out, variant, device="cpu")
    man = json.loads((out / "quant4.json").read_text())
    assert man["dropped_visual_tensors"] == 1
    assert man["quantized_tensors"] == 15

    # In bfp4 variant, GDN in_proj_a and in_proj_b stay in bfloat8_b.
    assert (
        man["formats"]["backbone.language_model.layers.0.linear_attn.in_proj_a.weight"]
        == "bfloat8_b"
    )
    assert (
        man["formats"]["backbone.language_model.layers.0.linear_attn.in_proj_b.weight"]
        == "bfloat8_b"
    )
    expected_main = "bfloat4_b" if variant == "bfp4" else "bfloat8_b"
    assert man["formats"]["backbone.language_model.layers.0.mlp.gate_proj.weight"] == expected_main
    assert "readout.weight" not in man["formats"]

    with safe_open(str(out / "model.safetensors"), framework="pt") as f:
        keys = set(f.keys())
        assert "backbone.visual.blocks.0.attn.qkv.weight" not in keys
        assert "readout.weight" in keys
        for name, fmt_long in man["formats"].items():
            short = "bfp4" if fmt_long == "bfloat4_b" else "bfp8"
            assert bfp.on_grid(f.get_tensor(name), short)
    assert (out / "MANIFEST").is_file()
