# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Granite-Embedding-748M-Vision-R2 exporter on a tiny random checkpoint."""

import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tensix_bfp import bfp, export, granite_vision  # noqa: E402


def _make_tiny(root):
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(json.dumps({"model_type": granite_vision.MODEL_TYPE}))
    (root / "tokenizer.json").write_text("{}")
    gen = torch.Generator().manual_seed(7)

    def r(*s):
        return (torch.randn(s, generator=gen) * 0.1).to(torch.bfloat16)

    t, v, h = 32, 32, 64
    qf = "connector.qformer.encoder.layer.0."
    tensors = {
        "text_model.embeddings.tok_embeddings.weight": r(50, t),
        "text_model.embeddings.norm.weight": r(t),
        "text_model.layers.0.attn.Wqkv.weight": r(3 * t, t),
        "text_model.layers.0.attn.Wo.weight": r(t, t),
        "text_model.layers.0.mlp.Wi.weight": r(2 * h, t),
        "text_model.layers.0.mlp.Wo.weight": r(t, h),
        "text_model.layers.0.mlp_norm.weight": r(t),
        "vision_model.embeddings.patch_embedding.weight": r(v, 48),
        "vision_model.encoder.layers.0.self_attn.q_proj.weight": r(v, v),
        "vision_model.encoder.layers.0.self_attn.q_proj.bias": r(v),
        "vision_model.encoder.layers.0.mlp.fc1.weight": r(h, v),
        "vision_model.encoder.layers.0.mlp.fc2.weight": r(v, h),
        qf + "attention.attention.query.weight": r(v, v),
        qf + "crossattention.output.dense.weight": r(v, v),
        qf + "intermediate_query.dense.weight": r(h, v),
        qf + "output_query.dense.weight": r(v, h),
        qf + "output_query.LayerNorm.weight": r(v),
        "connector.out_linear.weight": r(t, v),
        "connector.pos_embed": r(16, t),
    }
    save_file(tensors, str(root / "model.safetensors"))
    (root / "2_Dense").mkdir()
    save_file(
        {"linear.weight": torch.randn(16, t, generator=gen)},
        str(root / "2_Dense" / "model.safetensors"),
    )
    return root


def test_granite_vision_classify():
    assert granite_vision.classify_matrix("text_model.layers.21.attn.Wqkv.weight")
    assert granite_vision.classify_matrix("vision_model.encoder.layers.26.mlp.fc2.weight")
    assert granite_vision.classify_matrix(
        "connector.qformer.encoder.layer.0.crossattention.attention.key.weight"
    )
    assert granite_vision.classify_matrix("connector.out_linear.weight")
    assert not granite_vision.classify_matrix("text_model.embeddings.tok_embeddings.weight")
    assert not granite_vision.classify_matrix("vision_model.embeddings.patch_embedding.weight")
    assert not granite_vision.classify_matrix("text_model.layers.0.mlp_norm.weight")


def test_granite_vision_export(tmp_path):
    src = _make_tiny(tmp_path / "src")
    out = tmp_path / "out"
    cfg = export.load_config(ROOT / "configs" / "granite-embedding-748m-vision-r2.toml")
    cfg["quant"]["sweeps"] = 1
    export.export(cfg, src, out, "bfp8", device="cpu")
    man = json.loads((out / "quant4.json").read_text())
    assert man["family"] == "granite_vision" and man["quantized_tensors"] == 12
    assert man["layers"]["qformer.0"]["intermediate_query.dense"]["format"] == "bfp8"
    assert set(man["layers"]) == {"text.0", "vision.0", "qformer.0", "connector"}
    with (
        safe_open(str(out / "model.safetensors"), framework="pt") as f,
        safe_open(str(src / "model.safetensors"), framework="pt") as g,
    ):
        for name in man["formats"]:
            assert bfp.on_grid(f.get_tensor(name), "bfp8")
        for name in ("connector.pos_embed", "text_model.embeddings.tok_embeddings.weight"):
            assert torch.equal(f.get_tensor(name), g.get_tensor(name))
    with safe_open(str(out / "2_Dense" / "model.safetensors"), framework="pt") as f:
        assert f.get_tensor("linear.weight").dtype == torch.bfloat16
    assert json.loads((out / "embedding.json").read_text())["pooling"] == "cls"
    assert (out / "tokenizer.json").is_file() and (out / "MANIFEST").is_file()
