# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Tests for Inkling-2-Mini / Varloop NVFP4 dequantization, stripping, and export.json emission."""

import hashlib
import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from tensix_bfp import export as E
from tensix_bfp import inkling2
from tensix_bfp.bfp import on_grid

ROOT = Path(__file__).resolve().parents[1]


def test_dequantize_nvfp4_exact_e2m1_values():
    # Low nibble 0x2 -> 1.0, high nibble 0xA (sign=1, mag=2) -> -1.0; next byte 0x7 -> 6.0, 0xE -> -4.0
    packed = torch.tensor([[0xA2, 0xE7] * 4], dtype=torch.uint8)  # 16 elements
    scale = torch.tensor([[0.5]], dtype=torch.float32)
    scale2 = torch.tensor(2.0, dtype=torch.float32)
    out = inkling2.dequantize_nvfp4(packed, scale, scale2, block_size=16)
    want = torch.tensor([[1.0, -1.0, 6.0, -4.0] * 4], dtype=torch.float32)
    torch.testing.assert_close(out, want, rtol=0, atol=0)


@pytest.mark.parametrize(
    "cfg_name,expected_fmt,is_varloop",
    [
        ("inkling-2-mini.toml", "inkling-upload-grid-v1", False),
        ("tml-d24-varloop.toml", "varloop-upload-grid-v1", True),
    ],
)
def test_export_inkling2_tiny_strips_mtp_vision_and_snaps_grids(
    tmp_path, cfg_name, expected_fmt, is_varloop
):
    src = tmp_path / "src"
    src.mkdir()
    config = {
        "model_type": "inkling2_loop",
        "quantization_config": {"quant_algo": "NVFP4"},
        "text_config": {
            "model_type": "inkling2_loop_text",
            "hidden_size": 32,
            "num_hidden_layers": 1,
            "loop_config": {
                "core_start": 0,
                "core_end": 1,
                "num_passes": 3,
                "gate_rank": 16,
                "is_varloop": is_varloop,
            },
        },
    }
    (src / "config.json").write_text(json.dumps(config))
    gen = torch.Generator().manual_seed(29)

    def r(*shape):
        return torch.randn(shape, generator=gen, dtype=torch.bfloat16)

    tensors = {
        "embed.weight": r(64, 32),
        "embed_norm.weight": r(32),
        "norm.weight": r(32),
        "unembed.weight": r(48, 32),
        "attn_res.output_query": r(32).float(),
        "middle_cycle_cross_pass_queries": r(4, 32).float(),
        "middle_cycle_cross_pass_kv_queries": r(4, 32).float(),
        # Layer 0 tensors, including one NVFP4-encoded attention linear
        "layers.0.attn.wq_du.weight": torch.full((32, 16), 0x32, dtype=torch.uint8),
        "layers.0.attn.wq_du.weight_scale": torch.full((32, 2), 0.25, dtype=torch.bfloat16),
        "layers.0.attn.wq_du.weight_scale_2": torch.tensor(1.0, dtype=torch.float32),
        "layers.0.attn.wo_ud.weight": r(32, 32),
        "layers.0.mlp.experts.gate_up": r(2, 64, 32),
        "layers.0.mlp.experts.down": r(2, 32, 32),
        "layers.0.mlp.gate.weight": r(2, 32),
        "layers.0.mlp.gate.bias": r(2).float(),
        "layers.0.attn_sconv.weight": r(32, 1, 4),
        # Must be stripped for text-only export:
        "vision.patch.weight": r(16, 16),
        "mtp.head.weight": r(32, 32),
    }
    save_file(tensors, str(src / "model.safetensors"))
    out = tmp_path / "out"
    assert (
        E.main(
            [
                "--config",
                str(ROOT / "configs" / cfg_name),
                "--model",
                str(src),
                "--out",
                str(out),
                "--variant",
                "bfp4",
                "--device",
                "cpu",
            ]
        )
        == 0
    )
    meta = json.loads((out / "export.json").read_text())
    assert meta["format"] == expected_fmt
    by_path = {f["path"]: f for f in meta["files"]}
    assert set(by_path) == {"top.safetensors", "layers-00.safetensors"}
    for path, rec in by_path.items():
        raw = (out / path).read_bytes()
        assert rec["size"] == len(raw)
        assert rec["sha256"] == hashlib.sha256(raw).hexdigest()
    top = load_file(str(out / "top.safetensors"))
    layer0 = load_file(str(out / "layers-00.safetensors"))
    assert not any(k.startswith(("vision.", "mtp.")) for k in (*top, *layer0))
    assert top["attn_res.output_query"].dtype == torch.float32
    assert layer0["mlp.gate.bias"].dtype == torch.float32
    assert on_grid(top["unembed.weight"], "bfp8")
    assert on_grid(layer0["attn.wq_du.weight"], "bfp8")
    assert on_grid(layer0["attn.wo_ud.weight"], "bfp8")
    for e in range(2):
        assert on_grid(layer0["mlp.experts.gate_up"][e], "bfp4")
        assert on_grid(layer0["mlp.experts.down"][e], "bfp8")
