# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Tests for GR00T-N1.7-3B matrix classification, Spectral-Gram CD calibration, and export."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from tensix_bfp import export as E
from tensix_bfp import gr00t
from tensix_bfp.bfp import on_grid

ROOT = Path(__file__).resolve().parents[1]


def test_classify_exact_432_matrices():
    names = []
    # Vision encoder: 24 blocks * 4 + 3 deepstack * 2 + 1 merger * 2 = 104
    for i in range(24):
        for p in ("attn.qkv", "attn.proj", "mlp.linear_fc1", "mlp.linear_fc2"):
            names.append(f"backbone.model.model.visual.blocks.{i}.{p}.weight")
    for j in range(3):
        for p in ("linear_fc1", "linear_fc2"):
            names.append(f"backbone.model.model.visual.deepstack_merger_list.{j}.{p}.weight")
    for p in ("linear_fc1", "linear_fc2"):
        names.append(f"backbone.model.model.visual.merger.{p}.weight")
    # LM backbone: 16 layers * 7 = 112
    for i in range(16):
        for p in (
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.o_proj",
            "mlp.gate_proj",
            "mlp.up_proj",
            "mlp.down_proj",
        ):
            names.append(f"backbone.model.model.language_model.layers.{i}.{p}.weight")
    # VL self-attention: 4 blocks * 6 = 24
    for i in range(4):
        for p in (
            "attn1.to_q",
            "attn1.to_k",
            "attn1.to_v",
            "attn1.to_out.0",
            "ff.net.0.proj",
            "ff.net.2",
        ):
            names.append(f"action_head.vl_self_attention.transformer_blocks.{i}.{p}.weight")
    # DiT action head: 32 blocks * 6 = 192
    for i in range(32):
        for p in (
            "attn1.to_q",
            "attn1.to_k",
            "attn1.to_v",
            "attn1.to_out.0",
            "ff.net.0.proj",
            "ff.net.2",
        ):
            names.append(f"action_head.model.transformer_blocks.{i}.{p}.weight")

    counts = {sub: 0 for sub in gr00t.SUBSYSTEMS}
    for n in names:
        sub = gr00t.classify_matrix(n)
        assert sub is not None, n
        counts[sub] += 1
    assert counts == {
        "vision_encoder": 104,
        "language_backbone": 112,
        "vl_self_attention": 24,
        "dit_action_head": 192,
    }
    assert sum(counts.values()) == 432

    excluded = (
        "backbone.model.model.visual.patch_embed.proj.weight",
        "backbone.model.model.visual.pos_embed.weight",
        "backbone.model.model.language_model.embed_tokens.weight",
        "backbone.model.lm_head.weight",
        "action_head.vlln.weight",
        "action_head.state_encoder.layer1.W",
        "action_head.action_encoder.W2.W",
        "action_head.action_decoder.layer2.W",
        "action_head.position_embedding.weight",
        "action_head.model.timestep_encoder.timestep_embedder.linear_1.weight",
        "action_head.model.transformer_blocks.0.norm1.linear.weight",
        "action_head.model.proj_out_1.weight",
        "action_head.model.proj_out_2.weight",
    )
    assert all(gr00t.classify_matrix(n) is None for n in excluded)


@pytest.mark.parametrize("fmt", ["bfp8", "bfp4"])
def test_calibrate_matrix_strict_monotonic_and_on_grid(fmt):
    gen = torch.Generator().manual_seed(17)
    w = torch.randn(64, 32, generator=gen, dtype=torch.bfloat16)
    # Inject a few mild outliers so shift search and CD can improve on RTN.
    w[0, 0] = 6.0
    w[16, 3] = -5.5
    q, metrics = gr00t.calibrate_matrix(w, fmt)
    assert q.dtype == torch.bfloat16 and q.shape == w.shape
    assert on_grid(q, fmt)
    assert metrics["won"] is True
    assert metrics["out_l2_opt"] <= metrics["out_l2_rtn"] + 1e-6
    assert metrics["out_pcc_opt"] >= metrics["out_pcc_rtn"] - 1e-6


@pytest.mark.parametrize("variant", ["bfp8", "bfp4"])
def test_export_gr00t_tiny_and_verify_grid(tmp_path, variant):
    src = tmp_path / "src"
    src.mkdir()
    (src / "config.json").write_text(json.dumps({"model_type": "Gr00tN1d7", "select_layer": 1}))
    (src / "embodiment_id.json").write_text(json.dumps({"gr1_unified": 0}))
    gen = torch.Generator().manual_seed(7)

    def r(*shape):
        return torch.randn(shape, generator=gen, dtype=torch.bfloat16)

    tensors = {
        "backbone.model.model.visual.blocks.0.attn.qkv.weight": r(96, 32),
        "backbone.model.model.visual.merger.linear_fc1.weight": r(32, 32),
        "backbone.model.model.language_model.layers.0.self_attn.q_proj.weight": r(32, 32),
        "backbone.model.model.language_model.layers.0.mlp.down_proj.weight": r(32, 32),
        "action_head.vl_self_attention.transformer_blocks.0.attn1.to_q.weight": r(32, 32),
        "action_head.model.transformer_blocks.0.attn1.to_q.weight": r(48, 32),
        "action_head.model.transformer_blocks.0.norm1.linear.weight": r(64, 32),
        "action_head.state_encoder.layer1.W": r(2, 16, 32),
    }
    save_file(tensors, str(src / "model.safetensors"))
    out = tmp_path / variant
    cfg_path = ROOT / "configs/gr00t-n17-3b.toml"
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
    report = json.loads((out / "quant_report.json").read_text())
    assert manifest["quantized_tensors"] == 6
    assert report["variants"][variant]["overall"]["wins"] == 6
    assert (out / "MANIFEST").is_file()
    saved = load_file(str(out / "model.safetensors"))
    assert torch.equal(
        saved["action_head.state_encoder.layer1.W"], tensors["action_head.state_encoder.layer1.W"]
    )
    assert torch.equal(
        saved["action_head.model.transformer_blocks.0.norm1.linear.weight"],
        tensors["action_head.model.transformer_blocks.0.norm1.linear.weight"],
    )
    check = subprocess.run(
        [sys.executable, "-I", str(ROOT / "tools/verify_grid.py"), str(out)],
        capture_output=True,
        text=True,
    )
    assert check.returncode == 0, check.stdout + check.stderr
    assert "6 matrices checked, 0 off the grid" in check.stdout


@pytest.mark.parametrize(
    "cfg_name,model_type,bb_prefix,extra_keys",
    [
        (
            "gr00t-n16-3b.toml",
            "Gr00tN1d6",
            "backbone.model.",
            ["backbone.model.mlp1.1.weight", "backbone.model.mlp1.3.weight"],
        ),
        (
            "gr00t-n15-3b.toml",
            "Gr00tN1d5",
            "backbone.eagle_model.",
            [
                "backbone.eagle_model.mlp1.0.weight",
                "action_head.vl_self_attention.transformer_blocks.0.attn1.to_q.weight",
            ],
        ),
        (
            "gr00t-n1-2b.toml",
            "GR00T_N1",
            "backbone.model.",
            ["backbone.model.mlp1.1.weight", "backbone.linear.weight"],
        ),
    ],
)
def test_export_gr00t_eagle_variants(tmp_path, cfg_name, model_type, bb_prefix, extra_keys):
    src = tmp_path / f"src_{model_type}"
    src.mkdir()
    (src / "config.json").write_text(json.dumps({"model_type": model_type}))
    gen = torch.Generator().manual_seed(19)

    def r(*s):
        return torch.randn(s, generator=gen, dtype=torch.bfloat16)

    tensors = {
        f"{bb_prefix}vision_model.vision_model.encoder.layers.0.self_attn.q_proj.weight": r(32, 32),
        f"{bb_prefix}vision_model.vision_model.encoder.layers.0.mlp.fc1.weight": r(64, 32),
        f"{bb_prefix}language_model.model.layers.0.self_attn.q_proj.weight": r(32, 32),
        f"{bb_prefix}language_model.model.layers.0.mlp.down_proj.weight": r(32, 32),
        "action_head.model.transformer_blocks.0.attn1.to_q.weight": r(48, 32),
        "action_head.model.transformer_blocks.0.norm1.linear.weight": r(64, 32),
    }
    for k in extra_keys:
        tensors[k] = r(32, 32)
    save_file(tensors, str(src / "model.safetensors"))
    out = tmp_path / f"out_{model_type}"
    cfg = E.load_config(ROOT / "configs" / cfg_name)
    cfg["quant"]["sweeps"] = 2
    E.export(cfg, src, out, "bfp8", device="cpu")

    man = json.loads((out / "quant4.json").read_text())
    assert man["quantized_tensors"] == 5 + len(extra_keys)
    assert "0" in man["layers"]
    saved = load_file(str(out / "model.safetensors"))
    for name in man["formats"]:
        assert on_grid(saved[name], "bfp8")
    assert (out / "MANIFEST").is_file()
