# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Unit tests for Kandinsky-ImageSR-2.0 DiT exporter."""

import json
import sys
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tensix_bfp import bfp, export, kandinsky_sr2  # noqa: E402


def _make_tiny_ksr2(root):
    root.mkdir(parents=True, exist_ok=True)
    dim, ff, patch_dim = 64, 128, 64
    cfg = {
        "model_dim": dim,
        "ff_dim": ff,
        "num_visual_blocks": 1,
        "axes_dims": [16, 24, 24],
        "baked_timesteps": [0.05, 0.15, 0.244],
    }
    (root / "config.json").write_text(json.dumps(cfg))
    gen = torch.Generator().manual_seed(29)

    def r(*s):
        return (torch.randn(s, generator=gen) * 0.1).to(torch.bfloat16)

    tensors = {
        "visual_embeddings.in_layer.weight": r(dim, patch_dim),
        "visual_embeddings.in_layer.bias": r(dim),
        "out_layer.out_layer.weight": r(patch_dim, dim),
        "out_layer.out_layer.bias": r(patch_dim),
        "out_layer.modulation.out_layer.weight": r(2 * dim, dim),
        "out_layer.modulation.out_layer.bias": r(2 * dim),
        "time_embed_table": r(3, dim),
        "visual_transformer_blocks.0.self_attention.to_query.weight": r(dim, dim),
        "visual_transformer_blocks.0.self_attention.to_query.bias": r(dim),
        "visual_transformer_blocks.0.self_attention.to_key.weight": r(dim, dim),
        "visual_transformer_blocks.0.self_attention.to_key.bias": r(dim),
        "visual_transformer_blocks.0.self_attention.to_value.weight": r(dim, dim),
        "visual_transformer_blocks.0.self_attention.to_value.bias": r(dim),
        "visual_transformer_blocks.0.self_attention.query_norm.weight": r(64),
        "visual_transformer_blocks.0.self_attention.key_norm.weight": r(64),
        "visual_transformer_blocks.0.self_attention.out_layer.weight": r(dim, dim),
        "visual_transformer_blocks.0.self_attention.out_layer.bias": r(dim),
        "visual_transformer_blocks.0.feed_forward.in_layer.weight": r(ff, dim),
        "visual_transformer_blocks.0.feed_forward.out_layer.weight": r(dim, ff),
        "visual_transformer_blocks.0.visual_modulation_table": r(3, 6 * dim),
        "visual_transformer_blocks.0.xattn_bias_table": r(3, dim),
    }
    save_file(tensors, str(root / "diffusion_pytorch_model.safetensors"))
    return root


def test_kandinsky_sr2_classify_and_config():
    cfg = export.load_config(ROOT / "configs" / "kandinsky-imagesr-2.0.toml")
    assert cfg["model"]["family"] == "kandinsky_sr2"
    assert kandinsky_sr2.classify_matrix(
        "visual_transformer_blocks.49.feed_forward.in_layer.weight"
    ) == (
        "49",
        "feed_forward.in_layer",
    )
    assert kandinsky_sr2.classify_matrix("visual_embeddings.in_layer.weight") is None
    assert (
        kandinsky_sr2.classify_matrix("visual_transformer_blocks.0.visual_modulation_table") is None
    )


@pytest.mark.parametrize("variant", ["bfp8", "bfp4"])
def test_kandinsky_sr2_export_roundtrip(tmp_path, variant):
    src = _make_tiny_ksr2(tmp_path / "src")
    out = tmp_path / f"out_{variant}"
    cfg = export.load_config(ROOT / "configs" / "kandinsky-imagesr-2.0.toml")
    cfg["quant"]["sweeps"] = 2

    export.export(cfg, src, out, variant, device="cpu")
    man = json.loads((out / "quant4.json").read_text())
    assert man["quantized_tensors"] == 6
    with safe_open(str(out / "diffusion_pytorch_model.safetensors"), framework="pt") as f:
        for name in man["formats"]:
            assert bfp.on_grid(f.get_tensor(name), variant)
    assert (out / "MANIFEST").is_file()
