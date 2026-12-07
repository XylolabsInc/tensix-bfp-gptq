# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Xylolabs
"""Tests for FLUNG-8B classification, trajectory Hessian collection, and BFP export."""

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from tensix_bfp import export as E
from tensix_bfp import flung
from tensix_bfp.bfp import on_grid

ROOT = Path(__file__).resolve().parents[1]


def test_classify_exact_210_matrices():
    trunk = [
        f"blocks.{i}.{p}.weight"
        for i in range(34)
        for p in ("mod1.lin", "mod2.lin", "attn.qkv", "attn.proj", "mlp.0", "mlp.2")
    ]
    cond = sorted(flung.CONDITIONING_LINEARS)
    assert len(trunk) == 204 and len(cond) == 6
    for name in trunk:
        assert flung.classify_matrix(name, "bfp8") == "bfp8"
        assert flung.classify_matrix(name, "bfp4") == "bfp4"
    for name in cond:
        assert flung.classify_matrix(name, "bfp8") == "bfp8"
        assert flung.classify_matrix(name, "bfp4") == "bfp8"
    for excluded in (
        "embed_table.weight",
        "output_head.proj.weight",
        "output_head.proj.bias",
        "blocks.0.attn.norm.query_norm.scale",
        "blocks.0.attn.norm.key_norm.scale",
        "time_embed.mlp.in_layer.bias",
        "flow_velocity_head.bias",
    ):
        assert flung.classify_matrix(excluded, "bfp4") is None


@pytest.mark.parametrize("variant", ["bfp8", "bfp4"])
def test_export_flung_tiny_and_copies_modeling_files(tmp_path, variant):
    src = tmp_path / "flung_src"
    src.mkdir()
    (src / "config.json").write_text(json.dumps({"model_type": "flung", "d_model": 32, "depth": 1}))
    for pyfile in ("configuration_flung.py", "modeling_flung.py", "generation_flung.py"):
        (src / pyfile).write_text(f"# stub {pyfile}\n")
    gen = torch.Generator().manual_seed(11)

    def r(*shape):
        return torch.randn(shape, generator=gen, dtype=torch.bfloat16)

    tensors = {
        "embed_table.weight": r(64, 32),
        "output_head.proj.weight": r(64, 32),
        "output_head.proj.bias": r(64),
        "self_cond_proj.weight": r(32, 64),
        "self_cond_proj.bias": r(32),
        "time_embed.mlp.in_layer.weight": r(32, 32),
        "time_embed.mlp.in_layer.bias": r(32),
        "time_embed.mlp.out_layer.weight": r(32, 32),
        "time_embed.mlp.out_layer.bias": r(32),
        "ref_time_embed.mlp.in_layer.weight": r(32, 32),
        "ref_time_embed.mlp.out_layer.weight": r(32, 32),
        "flow_velocity_head.weight": r(32, 32),
        "flow_velocity_head.bias": r(32),
        "blocks.0.mod1.lin.weight": r(96, 32),
        "blocks.0.mod2.lin.weight": r(96, 32),
        "blocks.0.attn.qkv.weight": r(96, 32),
        "blocks.0.attn.proj.weight": r(32, 32),
        "blocks.0.mlp.0.weight": r(64, 32),
        "blocks.0.mlp.2.weight": r(32, 32),
        "blocks.0.attn.norm.query_norm.scale": r(32),
    }
    save_file(tensors, str(src / "model.safetensors"))
    out = tmp_path / variant
    cfg_path = ROOT / "configs/flung-8b.toml"
    assert (
        E.main(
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
            ]
        )
        == 0
    )
    manifest = json.loads((out / "quant4.json").read_text())
    assert manifest["quantized_tensors"] == 12
    assert manifest["formats"]["self_cond_proj.weight"] == "bfloat8_b"
    assert manifest["formats"]["blocks.0.attn.qkv.weight"] == (
        "bfloat4_b" if variant == "bfp4" else "bfloat8_b"
    )
    for pyfile in ("configuration_flung.py", "modeling_flung.py", "generation_flung.py"):
        assert (out / pyfile).read_text() == f"# stub {pyfile}\n"
    saved = load_file(str(out / "model.safetensors"))
    assert torch.equal(saved["embed_table.weight"], tensors["embed_table.weight"])
    assert torch.equal(saved["output_head.proj.weight"], tensors["output_head.proj.weight"])
    for name, ttnn_fmt in manifest["formats"].items():
        short = "bfp4" if ttnn_fmt == "bfloat4_b" else "bfp8"
        assert on_grid(saved[name], short), name
