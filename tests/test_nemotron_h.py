# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""The dense Nemotron-H (Nemotron-3-Nano-4B) exporter on a tiny synthetic checkpoint."""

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
from tensix_bfp.nemotron_h import classify_matrix  # noqa: E402

PATTERN = "M-*"


def _make_tiny(root, pattern=PATTERN):
    root.mkdir(parents=True, exist_ok=True)
    d, inner, conv, heads, mlp, q, kv = 64, 128, 128 + 2 * 32, 32, 96, 64, 32
    (root / "config.json").write_text(
        json.dumps({"model_type": "nemotron_h", "hybrid_override_pattern": pattern})
    )
    (root / "tokenizer.json").write_text("{}")
    gen = torch.Generator().manual_seed(7)

    def r(*s):
        return (torch.randn(s, generator=gen) * 0.1).to(torch.bfloat16)

    t = {
        "backbone.embeddings.weight": r(32, d),
        "backbone.norm_f.weight": r(d),
        "lm_head.weight": r(32, d),
    }
    for i, kind in enumerate(pattern):
        p = f"backbone.layers.{i}."
        t[p + "norm.weight"] = r(d)
        if kind == "M":
            t[p + "mixer.in_proj.weight"] = r(inner + conv + heads, d)
            t[p + "mixer.out_proj.weight"] = r(d, inner)
            t[p + "mixer.conv1d.weight"] = r(conv, 1, 4)
            t[p + "mixer.conv1d.bias"] = r(conv)
            t[p + "mixer.norm.weight"] = r(inner)
            for k in ("A_log", "D", "dt_bias"):
                t[p + "mixer." + k] = r(heads)
        elif kind == "-":
            t[p + "mixer.up_proj.weight"] = r(mlp, d)
            t[p + "mixer.down_proj.weight"] = r(d, mlp)
        elif kind == "*":
            for n, shape in (("q", (q, d)), ("k", (kv, d)), ("v", (kv, d)), ("o", (d, q))):
                t[p + f"mixer.{n}_proj.weight"] = r(*shape)
        else:
            t[p + "mixer.experts.0.up_proj.weight"] = r(mlp, d)
    save_file(t, str(root / "model.safetensors"))
    return root, t


def test_classify():
    assert classify_matrix("backbone.layers.3.mixer.up_proj.weight", "bfp4") == (
        "3",
        "mixer.up_proj",
        "bfp4",
    )
    assert classify_matrix("backbone.layers.0.mixer.out_proj.weight", "bfp4")[2] == "bfp8"
    assert classify_matrix("backbone.layers.2.mixer.k_proj.weight", "bfp4")[2] == "bfp8"
    assert classify_matrix("backbone.layers.0.mixer.conv1d.weight", "bfp8") is None
    assert classify_matrix("lm_head.weight", "bfp8") is None
    with pytest.raises(ValueError, match="variants"):
        classify_matrix("lm_head.weight", "bfp2")


@pytest.mark.parametrize("variant", ["bfp8", "bfp4"])
def test_export(tmp_path, variant):
    src, raw = _make_tiny(tmp_path / "src")
    cfg = export.load_config(ROOT / "configs" / "nemotron-3-nano-4b.toml")
    cfg["quant"]["sweeps"] = 1
    out = export.export(cfg, src, tmp_path / variant, variant, device="cpu")
    man = json.loads((out / "quant4.json").read_text())
    assert man["family"] == "nemotron_h" and man["lm_head"] == "bf16"
    assert man["online_signs"] is None and man["online_block"] == 0
    low = "bfp4" if variant == "bfp4" else "bfp8"
    assert man["layers"] == {
        "0": {
            "mixer.in_proj": {"format": low, "online": False},
            "mixer.out_proj": {"format": "bfp8", "online": False},
        },
        "1": {
            "mixer.up_proj": {"format": low, "online": False},
            "mixer.down_proj": {"format": low, "online": False},
        },
        "2": {f"mixer.{p}_proj": {"format": "bfp8", "online": False} for p in "qkvo"},
    }
    index = json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]
    assert set(index) == set(raw)
    with safe_open(str(out / "model.safetensors"), framework="pt") as f:
        for name, value in raw.items():
            got = f.get_tensor(name)
            assert got.dtype == torch.bfloat16
            if name in man["formats"]:
                fmt = "bfp4" if man["formats"][name] == "bfloat4_b" else "bfp8"
                assert bfp.on_grid(got, fmt)
                if variant == "bfp8":  # the control rounds to nearest
                    want = bfp.bfp_weight(value.float(), 7).to(torch.bfloat16)
                    assert torch.equal(got, want)
            else:
                assert torch.equal(got, value), name
    assert (out / "tokenizer.json").is_file() and (out / "MANIFEST").is_file()
    report = json.loads((out / "quant_report.json").read_text())["variants"][variant]
    assert report["quantized_tensors"] == 8 and report["max_relative_error"] < 0.2


def test_refuses_routed_experts(tmp_path):
    src, _ = _make_tiny(tmp_path / "src", pattern="ME")
    cfg = export.load_config(ROOT / "configs" / "nemotron-3-nano-4b.toml")
    with pytest.raises(NotImplementedError, match="experts"):
        export.export(cfg, src, tmp_path / "out", "bfp8", device="cpu")
