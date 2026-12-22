# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Tiny Inkling-2 checkpoints with the published tensor names and expert encodings."""

import hashlib
import json
import re
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from tensix_bfp import export as E
from tensix_bfp import inkling2

ROOT = Path(__file__).resolve().parents[1]
PREFIX = "model.llm."
HIDDEN, INTERMEDIATE, EXPERTS = 32, 64, 2
VOCAB, UNPADDED = 64, 39


def _expert_source(shape, encoding):
    experts, rows, columns = shape
    expert = torch.arange(experts)[:, None, None]
    row = torch.arange(rows)[None, :, None]
    col = torch.arange(columns)[None, None, :]
    magnitude = 1 + (expert + 3 * (row // 2) + col) % 7
    negative = (row + col) % 2
    if encoding == "nvfp4":
        nibbles = (magnitude + 8 * negative).to(torch.uint8)
        packed = nibbles[..., ::2] + 16 * nibbles[..., 1::2]
        block = torch.arange(columns // 16)[None, None, :]
        scales = (2 + (block + row + expert) % 4) / 8
        # In the first output block, some values round differently after a BF16 cast.
        scales[0, :32, 0] = 0.25
        return {
            "": packed,
            "_scale": scales.to(torch.float8_e4m3fn),
            "_amax": torch.tensor([5.002, 9.7], dtype=torch.float32),
            "_outer_scale_denominator": torch.tensor([4.0], dtype=torch.float32),
        }
    values = torch.where(negative.bool(), -magnitude, magnitude).float() / 4
    if encoding == "mxfp8":
        block = torch.arange(columns // 32)[None, None, :]
        scales = 124 + (block + row + expert) % 7
        return {"": values.to(torch.float8_e4m3fn), "_scale": scales.to(torch.uint8)}
    return {"": values}


def _checkpoint(encoding):
    config = {
        "model_type": "inkling2_loop",
        "text_config": {
            "model_type": "inkling2_loop_text",
            "hidden_size": HIDDEN,
            "intermediate_size": INTERMEDIATE,
            "n_routed_experts": EXPERTS,
            "vocab_size": VOCAB,
            "unpadded_vocab_size": UNPADDED,
            "num_hidden_layers": 3,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "swa_num_attention_heads": 4,
            "swa_num_key_value_heads": 2,
            "swa_head_dim": 8,
            "d_rel": 4,
            "rel_extent": 12,
            "sliding_window_size": 16,
            "local_layer_ids": [0, 1],
            "sconv_kernel_size": 4,
            "n_layers_per_attn_res_block": 1,
            "use_gate_bias": True,
            "loop_config": {"core_start": 1, "core_end": 2, "num_passes": 3, "gate_rank": 3},
        },
    }
    if encoding == "nvfp4":
        config["quantization_config"] = {"quant_method": "modelopt", "quant_algo": "NVFP4"}
    gen = torch.Generator().manual_seed(29)

    def rand(*shape, dtype=torch.bfloat16):
        return torch.randn(shape, generator=gen, dtype=dtype)

    top = {
        "embed.weight": rand(VOCAB, HIDDEN),
        "embed_norm.weight": rand(HIDDEN),
        "norm.weight": rand(HIDDEN),
        "unembed.weight": rand(VOCAB, HIDDEN),
        "attn_res.output_query": rand(HIDDEN, dtype=torch.float32),
        "attn_res.attn_queries.0": rand(HIDDEN, dtype=torch.float32),
        "attn_res.attn_queries.1": rand(3, HIDDEN, dtype=torch.float32),
        "middle_cycle_cross_pass_queries": rand(2, HIDDEN, dtype=torch.float32),
        "middle_cycle_cross_pass_kv_queries": rand(2, HIDDEN, dtype=torch.float32),
    }
    top["unembed.weight"][UNPADDED:] = 64
    for i in range(3):
        top[f"attn_res.mlp_queries.{i}"] = rand(HIDDEN, dtype=torch.float32)
    tensors = {PREFIX + name: value for name, value in top.items()}
    tensors.update(
        {
            "model.visual.backbone.embeddings.patch_embedding.weight": rand(2, 2),
            "model.llm.vision.patch.weight": rand(2, 2),
            "visual.proj_out.weight": rand(2, 2),
            "mtp.embed.weight": rand(2, 2),
            "model.mtp.embed.weight": rand(2, 2),
            "model.llm.mtp.embed.weight": rand(2, 2),
            "model.audio_tower.proj.weight": rand(2, 2),
            "model.llm.audio.proj.weight": rand(2, 2),
        }
    )
    for i in range(3):
        prefix = f"{PREFIX}layers.{i}."
        layer = {
            "attn.attn_sink_proj.weight": rand(4, HIDDEN),
            "attn.gate_attn.weight": rand(32, HIDDEN),
            "attn.q_l2_clip.scale": rand(4, 8),
            "attn.rel_l2_clip.scale": rand(4, 4),
            "attn.rel_logits_proj.proj": rand(4, 12 if i == 2 else 16),
            "attn.wk_dv.weight": rand(16, HIDDEN),
            "attn.wo_ud.weight": rand(HIDDEN, 32),
            "attn.wq_du.weight": rand(32, HIDDEN),
            "attn.wr_du.weight": rand(16, HIDDEN),
            "attn.wv_dv.weight": rand(16, HIDDEN),
            "attn_sconv.weight": rand(HIDDEN, 1, 4),
            "mlp.gate.bias": rand(EXPERTS, dtype=torch.float32),
            "mlp.gate.weight": rand(EXPERTS, HIDDEN),
            "mlp_norm.weight": rand(HIDDEN),
            "mlp_sconv.weight": rand(HIDDEN, 1, 4),
        }
        if i == 2:
            for projection in "kv":
                layer[f"attn.{projection}_sconv.static_w"] = rand(4, 16)
                layer[f"attn.{projection}_sconv.weight_proj"] = rand(8, HIDDEN)
            for projection in "qkv":
                layer[f"{projection}_input_norm.weight"] = rand(HIDDEN)
        else:
            layer["attn_norm.weight"] = rand(HIDDEN)
            layer["attn.k_sconv.weight"] = rand(16, 1, 4)
            layer["attn.v_sconv.weight"] = rand(16, 1, 4)
        if i == 1:
            for controller in ("attn", "k", "v", "mlp"):
                layer[f"controllers.{controller}.down_weight"] = rand(3, 2 * HIDDEN)
                layer[f"controllers.{controller}.forget_weight"] = rand(HIDDEN, 3)
                layer[f"controllers.{controller}.gain_weight"] = rand(HIDDEN, 3)
        for name, shape in (
            ("w13_weight", (EXPERTS, 2 * INTERMEDIATE, HIDDEN)),
            ("w2_weight", (EXPERTS, HIDDEN, INTERMEDIATE)),
        ):
            for suffix, value in _expert_source(shape, encoding).items():
                layer[f"mlp.experts.{name}{suffix}"] = value
        tensors.update({prefix + name: value for name, value in layer.items()})
    return config, tensors


def _save_checkpoint(src, config, tensors):
    src.mkdir()
    (src / "config.json").write_text(json.dumps(config))
    items = list(tensors.items())
    weight_map = {}
    for i in range(2):
        shard = f"model-{i + 1:05d}-of-00002.safetensors"
        stored = dict(items[i::2])
        save_file(stored, str(src / shard))
        weight_map.update(dict.fromkeys(stored, shard))
    (src / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))


def _reference_dequantize(tensors, key):
    """Restate the upstream dequantization using a scale lookup for each input column."""
    raw = tensors[key]
    if key + "_amax" in tensors:
        packed = raw.long()
        codes = torch.empty((*raw.shape[:-1], 2 * raw.shape[-1]), dtype=torch.long)
        codes[..., ::2] = packed % 16
        codes[..., 1::2] = packed // 16
        magnitudes = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
        numbers = magnitudes[codes % 8]
        values = torch.where(codes < 8, numbers, -numbers)
        groups = torch.arange(values.shape[-1]) // 16
        scales = tensors[key + "_scale"].float()[..., groups]
        factor = tensors[key + "_amax"] / tensors[key + "_outer_scale_denominator"]
        return (values * scales) * factor[:, None, None]
    if key + "_scale" in tensors:
        groups = torch.arange(raw.shape[-1]) // 32
        exponents = tensors[key + "_scale"].int()[..., groups] - 127
        return raw.float() * (2.0**exponents)
    return raw.float()


def _reference_gate_up(weight):
    # The forward pass identifies even rows as gate after deinterleaving. Put up first on disk.
    order = list(range(1, weight.shape[1], 2)) + list(range(0, weight.shape[1], 2))
    return weight[:, order, :].permute(0, 2, 1)


def _reference_snap(matrix, bits):
    """Each block of 16 columns on the grid of its largest exponent or the next finer one,
    whichever has the smaller squared error; the coarser on a tie."""
    columns = matrix.shape[-1]
    padded = torch.nn.functional.pad(matrix.double(), (0, -columns % 16))
    blocks = padded.reshape(-1, 16)
    largest = blocks.abs().amax(1, keepdim=True)
    step = 2.0 ** (torch.floor(torch.log2(largest.clamp_min(1e-30))) - (bits - 1))
    top = 2**bits - 1
    coarse = (blocks / step).round().clamp(-top, top) * step
    fine = (blocks / (step / 2)).round().clamp(-top, top) * (step / 2)
    better = (fine - blocks).square().sum(1) < (coarse - blocks).square().sum(1)
    snapped = torch.where(better[:, None], fine, coarse)
    return snapped.reshape(padded.shape)[..., :columns].bfloat16()


def _check_layer(layer, tensors, i, layered_queries):
    prefix = f"{PREFIX}layers.{i}."
    ordinary = {
        key.removeprefix(prefix)
        for key in tensors
        if key.startswith(prefix) and not key.startswith(prefix + "mlp.experts.")
    }
    if layered_queries:
        ordinary.add("mlp_q")
        torch.testing.assert_close(layer["mlp_q"], tensors[f"{PREFIX}attn_res.mlp_queries.{i}"])
        if i:
            ordinary.add("attn_q")
            torch.testing.assert_close(
                layer["attn_q"], tensors[f"{PREFIX}attn_res.attn_queries.{i - 1}"]
            )
    assert layer.keys() == ordinary | {"mlp.experts.gate_up", "mlp.experts.down"}
    w13 = _reference_dequantize(tensors, prefix + "mlp.experts.w13_weight")
    w2 = _reference_dequantize(tensors, prefix + "mlp.experts.w2_weight")
    gate_up = _reference_snap(_reference_gate_up(w13), 3)
    down = _reference_snap(w2.permute(0, 2, 1), 7)
    torch.testing.assert_close(layer["mlp.experts.gate_up"], gate_up, rtol=0, atol=0)
    torch.testing.assert_close(layer["mlp.experts.down"], down, rtol=0, atol=0)
    assert layer["mlp.gate.bias"].dtype == torch.float32
    query_weight = tensors[prefix + "attn.wq_du.weight"]
    torch.testing.assert_close(layer["attn.wq_du.weight"], _reference_snap(query_weight.T, 7).T)


@pytest.mark.parametrize(
    "encoding,cfg_name,expected_format",
    [
        ("nvfp4", "inkling-2-mini.toml", "inkling-upload-grid-v1"),
        ("mxfp8", "tml-d24-varloop.toml", "varloop-upload-grid-v1"),
        ("float", "inkling-2-mini.toml", "inkling-upload-grid-v1"),
    ],
)
def test_export_published_layout(tmp_path, encoding, cfg_name, expected_format):
    src, out = tmp_path / "src", tmp_path / "out"
    config, tensors = _checkpoint(encoding)
    _save_checkpoint(src, config, tensors)
    (src / "tiktoken").mkdir()
    (src / "tiktoken/tokenizer.model").write_bytes(b"test tokenizer")
    if encoding == "float":
        out.mkdir()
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
    manifest = json.loads((out / "export.json").read_text())
    assert manifest["format"] == expected_format
    layered_queries = expected_format == "varloop-upload-grid-v1"
    by_path = {rec["path"]: rec for rec in manifest["files"]}
    weight_files = ["top.safetensors", *(f"layers-{i:02d}.safetensors" for i in range(3))]
    expected_paths = set(weight_files)
    if layered_queries:
        assert manifest["mixed_expert_down"] is True
        expected_paths.update({"config.json", "tiktoken/tokenizer.model"})
    else:
        assert manifest["experts_gate_up"] == "bfloat4_b"
        assert manifest["experts_down"] == "bfloat8_b"
        assert manifest["attn"] == manifest["head"] == "bfloat8_b"
        assert manifest["embed"] == "bf16"
    assert set(by_path) == expected_paths
    assert (out / "tiktoken/tokenizer.model").read_bytes() == b"test tokenizer"
    for path, rec in by_path.items():
        raw = (out / path).read_bytes()
        assert rec["size"] == len(raw)
        assert rec["sha256"] == hashlib.sha256(raw).hexdigest()
    assert manifest["packed_weight_bytes"] == sum(
        rec["packed_bytes"] for path in weight_files for rec in by_path[path]["tensors"].values()
    )

    top = load_file(str(out / "top.safetensors"))
    expected_top = {
        "embed.weight",
        "embed_norm.weight",
        "norm.weight",
        "unembed.weight",
        "attn_res.output_query",
        "middle_cycle_cross_pass_queries",
        "middle_cycle_cross_pass_kv_queries",
    }
    if not layered_queries:
        for kind, count in (("attn", 2), ("mlp", 3)):
            for i in range(count):
                key = f"attn_res.{kind}_queries.{i}"
                expected_top.add(key)
                torch.testing.assert_close(top[key], tensors[PREFIX + key])
    assert set(top) == expected_top
    assert top["attn_res.output_query"].dtype == torch.float32
    embed = tensors[PREFIX + "embed.weight"][: UNPADDED if layered_queries else None]
    torch.testing.assert_close(top["embed.weight"], embed)
    head = _reference_snap(tensors[PREFIX + "unembed.weight"][:UNPADDED].float().T, 7).T
    torch.testing.assert_close(top["unembed.weight"], head, rtol=0, atol=0)
    assert by_path["top.safetensors"]["tensors"]["unembed.weight"]["shape"] == [UNPADDED, HIDDEN]
    for i, path in enumerate(weight_files[1:]):
        layer = load_file(str(out / path))
        _check_layer(layer, tensors, i, layered_queries)
        records = by_path[path]["tensors"]
        assert layer.keys() == records.keys()
        assert records["mlp.experts.gate_up"]["precision"] == "bfloat4_b"
        assert records["mlp.experts.down"]["precision"] == "bfloat8_b"
        assert records["mlp.gate.bias"]["dtype"] == "F32"
        if i == 2:
            precision = "bfloat8_b" if layered_queries else "bf16"
            assert records["attn.k_sconv.weight_proj"]["precision"] == precision

    if encoding == "nvfp4":
        w13 = _reference_dequantize(tensors, PREFIX + "layers.0.mlp.experts.w13_weight")
        layout = _reference_gate_up(w13)
        assert not torch.equal(_reference_snap(layout, 3), _reference_snap(layout.bfloat16(), 3))


def test_convert_one_layer():
    config, tensors = _checkpoint("mxfp8")

    def read(name):
        assert name.startswith(PREFIX + "layers.1.")
        return tensors[name]

    layer = inkling2.convert_layer(read, 1, tensors, config["text_config"])
    _check_layer(layer, tensors, 1, layered_queries=False)


@pytest.mark.parametrize(
    "suffix,change",
    [
        ("attn.wk_dv.weight", "missing"),
        ("attn.k_sconv.static_w", "missing"),
        ("controllers.k.down_weight", "unknown"),
        ("mlp.experts.w2_weight_amax", "missing"),
        ("mlp.experts.w13_weight_outer_scale_denominator", "missing"),
        ("mlp.experts.w13_weight_scale_2", "unknown"),
        ("mlp.experts.w13_weight", "bad shape"),
        ("mlp.experts.w13_weight_scale", "bad shape"),
        ("mlp.experts.w2_weight_amax", "bad shape"),
        ("mlp.experts.w2_weight_outer_scale_denominator", "bad shape"),
    ],
)
def test_invalid_layer_does_not_publish(tmp_path, suffix, change):
    config, tensors = _checkpoint("nvfp4")
    key = PREFIX + "layers.2." + suffix
    if change == "missing":
        del tensors[key]
    elif change == "unknown":
        tensors[key] = torch.ones(1)
    else:
        tensors[key] = tensors[key].flatten()[:1].reshape(1, 1).contiguous()
    src, out = tmp_path / "src", tmp_path / "out"
    _save_checkpoint(src, config, tensors)
    cfg = {"model": {"name": "Inkling-2-Mini"}}
    with pytest.raises(ValueError, match=re.escape(suffix)):
        inkling2.export_inkling2(cfg, src, out)
    assert not out.exists()
