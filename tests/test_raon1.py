# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Raon-1-mini grid checks and tiny exports, with optional upstream comparisons."""

import json
import os
import random
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file

from tensix_bfp import answers, packed, raon1
from tensix_bfp.bfp import quantize
from tensix_bfp.export import Model, export, load_config, parse
from tensix_bfp.gptq import gptq, gptq_prep

ROOT = Path(__file__).resolve().parents[1]
RECIPE = ROOT / "configs/raon-1-mini.toml"


@pytest.fixture
def upstream(tmp_path):
    path = os.environ.get("RAON1_MODEL_DIR")
    ref = Path(path) if path else ROOT / "Raon-1-mini"
    files = ("configuration_raon1_mini.py", "modeling_raon1_mini.py")
    if not all((ref / name).is_file() for name in files):
        if path:
            pytest.fail(f"{ref}: missing Raon modeling or configuration code")
        pytest.skip("set RAON1_MODEL_DIR to a local Raon-1-mini snapshot")
    src = tmp_path / "upstream"
    src.mkdir()
    for name in files:
        shutil.copyfile(ref / name, src / name)
    tc = {
        "model_type": "raon1_mini",
        "auto_map": {
            "AutoConfig": "configuration_raon1_mini.Raon1MiniConfig",
            "AutoModel": "modeling_raon1_mini.Raon1MiniModel",
            "AutoModelForCausalLM": "modeling_raon1_mini.Raon1MiniForCausalLM",
        },
        "vocab_size": 64,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 3,
        "num_attention_heads": 2,
        "head_dim": 16,
        "num_experts": 4,
        "num_experts_per_token": 2,
        "moe_intermediate_size": 32,
        "q_lora_rank": 32,
        "kv_lora_rank": 32,
        "qk_nope_head_dim": 16,
        "qk_rope_head_dim": 32,
        "v_head_dim": 16,
        "rda_decay_rank": 32,
        "rda_config": {"rda_layers": [1, 3], "mla_layers": [2]},
        "reasoning_effort_steering": {"default": "high", "alpha": {"high": 0.05}, "layers": [1]},
        "pad_token_id": 0,
        "eos_token_id": [0],
        "dtype": "bfloat16",
    }
    (src / "config.json").write_text(json.dumps(tc))
    native = raon1.FAMILY.config(src)
    return src, tc, native, raon1.load_modeling(src, native)


@pytest.fixture
def tiny_moe():
    class MoE(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.experts = torch.nn.ModuleList(torch.nn.Identity() for _ in range(3))
            for i, expert in enumerate(self.experts):
                expert.gate_proj = SimpleNamespace(weight=torch.tensor([[i + 1.0, 1.0]]))
                expert.up_proj = SimpleNamespace(weight=torch.tensor([[1.0, -i - 2.0]]))
                expert.gate_beta = i + 1.0
                expert.value_beta = i + 2.0

        def forward(self, hidden):
            rows = hidden.flatten(0, -2)
            positive = rows[:, 0] > 0
            self.experts[0](rows[positive])
            self.experts[1](rows[~positive])

    class Layer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.moe = MoE()

        def forward(self, stream, **_):
            self.moe(stream[:, :, 0])
            return stream

    hf = SimpleNamespace(
        routed_linear=lambda proj, rows: torch.nn.functional.linear(rows, proj.weight.to(rows)),
        situ_glu=lambda gate, up, gb, vb: (gate.float() + gb) * (up.float() - vb),
    )
    return Layer(), hf


def _streams(*sequences):
    return [
        rows.bfloat16()[None, :, None, :].expand(-1, -1, 4, -1).contiguous() for rows in sequences
    ]


def test_recipe_formats():
    cfg = load_config(RECIPE)
    variant = parse(cfg["quant"]["variants"][0], raon1.FAMILY, cfg["quant"]["damp"])
    assert variant.gptq and variant.damp == 0.1 and cfg["quant"]["bfp8"] == "rtn"
    for layer in range(1, 25):
        for expert in (0, 127):
            prefix = f"moe.experts.{expert}"
            for p in ("gate_proj", "up_proj", "down_proj"):
                pr = raon1.projection(f"{prefix}.{p}")
                want = "bfp4" if 4 <= layer <= 20 and p != "down_proj" else "bfp8"
                assert variant.of(pr.group, layer) == want
    assert variant.of("lm_head") == "bfp8"
    assert {variant.of(proj.group, 0) for proj in raon1.FAMILY.linears.values()} == {"bfp8"}
    for name in ("moe.gate", "self_attn.o_norm", "self_attn.q_conv1d", "mlp_raon_mhc.phi_post"):
        assert raon1.projection(name) is None


def test_prior_recipe():
    cfg = load_config(RECIPE.with_stem("raon-1-mini-prior"))
    assert cfg["quant"] == load_config(RECIPE)["quant"]
    assert set(cfg["calib"]["texts"]) == {
        f"{prefix}_{lang}" for prefix in ("calib", "calib2", "calib3") for lang in ("en", "ko")
    }
    assert cfg["calib"]["tokens"] == 270336
    assert cfg["calib"]["prior_rows"] == 8192 and cfg["calib"]["prior_weight"] == 128


def test_prior_mixes_per_row_second_moments(tiny_moe):
    layer, hf = tiny_moe
    rows = torch.tensor([[1.0, 2.0], [-3.0, 2.0], [2.0, -1.0], [-1.0, 3.0], [3.0, 1.0]])
    site = "moe.experts.0.gate_proj"
    stats = raon1.collect_hessians(
        layer, hf, _streams(rows[:2], rows[2:]), {site}, prior_rows=8, prior_weight=7
    )[site]
    assert stats.n == 3 and stats.prior_rows == len(rows)

    own_sum = sum(torch.outer(row, row) for row in rows if row[0] > 0)
    layer_sum = sum(torch.outer(row, row) for row in rows)
    expected = (own_sum + (7 / len(rows)) * layer_sum) / (3 + 7)
    torch.testing.assert_close(stats.get(), expected)


def test_down_prior_uses_each_experts_own_glu(tiny_moe):
    layer, hf = tiny_moe
    rows = torch.tensor([[1.0, 2.0], [-3.0, 2.0], [2.0, -1.0]])
    sites = [f"moe.experts.{i}.down_proj" for i in range(3)]
    stats = raon1.collect_hessians(
        layer, hf, _streams(rows), set(sites), prior_rows=3, prior_weight=5
    )
    routes = (rows[:, 0] > 0, rows[:, 0] < 0, rows[:, 0] == 0)
    for i, (site, routed) in enumerate(zip(sites, routes, strict=True)):
        gate = (i + 1) * rows[:, 0] + rows[:, 1]
        up = rows[:, 0] - (i + 2) * rows[:, 1]
        squared = ((gate + i + 1) * (up - i - 2)).bfloat16().float().square()
        n = int(routed.sum())
        expected = (squared[routed].sum() + 5 * squared.mean()) / (n + 5)
        assert stats[site].n == n
        torch.testing.assert_close(stats[site].get(), expected.reshape(1, 1))


def test_zero_row_expert_uses_gptq(tiny_moe, monkeypatch):
    layer, hf = tiny_moe
    gate, up, down = (f"moe.experts.2.{proj}" for proj in ("gate_proj", "up_proj", "down_proj"))
    sites = {f"{gate}.weight": gate, f"{up}.weight": gate, f"{down}.weight": down}
    rows = torch.tensor([[1.0, 2.0], [-3.0, 2.0], [2.0, -1.0]])
    stats = raon1.collect_hessians(layer, hf, _streams(rows), set(sites.values()), prior_rows=3)
    assert stats[gate].n == stats[down].n == 0
    weight = torch.linspace(-0.94, 0.89, 32).reshape(16, 2)
    raw = {f"{gate}.weight": weight, f"{up}.weight": -weight, f"{down}.weight": weight[:, :1]}
    formats = {name: "bfp8" if name.endswith("down_proj.weight") else "bfp4" for name in raw}
    prepared = []

    def prepare(h, **kwargs):
        prepared.append(h)
        return gptq_prep(h, **kwargs)

    monkeypatch.setattr(raon1, "gptq_prep", prepare)
    records = raon1._convert_layer(
        raw, formats, sites, stats, SimpleNamespace(damp=0.1), 128, "cpu", "gptq", "gptq"
    )
    assert len(prepared) == 2
    torch.testing.assert_close(prepared[0], rows.T @ rows / len(rows))
    assert records == {
        site: {
            "format": formats[f"{site}.weight"],
            "online": False,
            "calibration_rows": 0,
            "prior_rows": 3,
            "prior_weight": 128,
        }
        for site in (gate, up, down)
    }


def test_without_prior_keeps_legacy_rounding(tiny_moe):
    layer, hf = tiny_moe
    gate, cold = (f"moe.experts.{i}.gate_proj" for i in (0, 1))
    sites = {f"{site}.weight": site for site in (gate, cold)}
    rows = torch.tensor([[1.0, 2.0], [-3.0, 2.0], [2.0, 3.0]])
    stats = raon1.collect_hessians(layer, hf, _streams(rows), set(sites.values()))
    assert stats[gate].h.dtype == torch.float64
    weight = torch.linspace(-0.94, 0.89, 32).reshape(16, 2)
    raw = dict.fromkeys(sites, weight)
    records = raon1._convert_layer(
        raw,
        dict.fromkeys(sites, "bfp4"),
        sites,
        stats,
        SimpleNamespace(damp=0.1),
        2,
        "cpu",
        "gptq",
        "rtn",
    )

    own = rows[[0, 2]]
    expected, _, _ = gptq(weight, own.T @ own / len(own), "bfp4", damp=0.1)
    rounded = quantize(weight, "bfp4").bfloat16()
    assert torch.equal(raw[f"{gate}.weight"], expected.bfloat16())
    assert torch.equal(raw[f"{cold}.weight"], rounded)
    assert not torch.equal(raw[f"{gate}.weight"], rounded)
    assert records[gate] == {"format": "bfp4", "online": False}
    assert records[cold] == {
        "format": "bfp4",
        "online": False,
        "rounding": "rtn",
        "calibration_rows": 1,
        "fallback": "too_few_rows",
    }


def test_prior_samples_a_fixed_set_across_sequences(tiny_moe):
    layer, hf = tiny_moe
    rows = torch.arange(1, 23, dtype=torch.float32).reshape(11, 2)
    site = "moe.experts.2.gate_proj"
    state = random.getstate()
    first = raon1.collect_hessians(layer, hf, _streams(rows[:4], rows[4:]), {site}, prior_rows=4)[
        site
    ].get()
    second = raon1.collect_hessians(layer, hf, _streams(rows[:6], rows[6:]), {site}, prior_rows=4)[
        site
    ].get()
    assert random.getstate() == state
    picked = rows[random.Random(raon1.PRIOR_SEED).sample(range(len(rows)), 4)]
    torch.testing.assert_close(first, picked.T @ picked / len(picked))
    assert torch.equal(first, second)


@pytest.mark.parametrize(
    "scale_dtype", [torch.uint8, getattr(torch, "float8_e8m0fnu", None)], ids=["uint8", "e8m0"]
)
def test_decode_mxfp8_scale_blocks(scale_dtype):
    if scale_dtype is None:
        pytest.skip("torch has no E8M0 dtype")
    weight = torch.tensor([0x3C, 0xC0, 0x01, 0x81] * 16, dtype=torch.uint8)
    weight = weight.repeat(2, 1).view(torch.float8_e4m3fn)
    scale = torch.tensor([[127, 129], [126, 128]], dtype=torch.uint8).view(scale_dtype)
    values = torch.tensor([1.5, -2.0, 2.0**-9, -(2.0**-9)] * 16)
    factors = torch.tensor([[1.0, 4.0], [0.5, 2.0]])
    expected = values * factors.repeat_interleave(32, dim=1)
    torch.testing.assert_close(raon1.decode_mxfp8(weight, scale), expected, rtol=0, atol=0)


def test_decode_matches_upstream(upstream):
    _, _, _, hf = upstream
    rng = torch.Generator().manual_seed(39)
    w = torch.randn(9, 64, generator=rng).to(torch.float8_e4m3fn)
    scale = torch.randint(100, 140, (9, 2), dtype=torch.uint8, generator=rng)
    got = raon1.decode_mxfp8(w, scale)
    assert got.dtype == torch.float32
    assert torch.equal(got, hf.dequantize_mxfp8(w, scale, torch.float32))


def test_export_preserves_bfp4_gate_and_up(tmp_path, monkeypatch):
    src = tmp_path / "source"
    src.mkdir()
    (src / "config.json").write_text(
        json.dumps(
            {
                "model_type": "raon1_mini",
                "num_hidden_layers": 1,
                "quantization_config": {"quant_method": "mxfp8"},
            }
        )
    )
    gate, up = "moe.experts.0.gate_proj", "moe.experts.0.up_proj"
    weights, scales, expected = {}, {}, {}
    for proj, value, byte, factor in ((gate, 1.125, 127, 1.0), (up, -1.625, 128, 2.0)):
        name = f"{proj}.weight"
        weights[name] = torch.full((16, 32), value).to(torch.float8_e4m3fn)
        scales[f"{name}_scale_inv"] = torch.full((16, 1), byte, dtype=torch.uint8)
        expected[proj] = torch.full((16, 32), value * factor)
    save_file(
        {
            **{f"model.layers.0.{name}": w for name, w in (weights | scales).items()},
            "lm_head.weight": torch.ones(1, 32, dtype=torch.bfloat16),
            "model.norm.weight": torch.ones(32, dtype=torch.bfloat16),
            "model.embed_tokens.weight": torch.ones(1, 32, dtype=torch.bfloat16),
        },
        src / "model.safetensors",
    )

    layer = SimpleNamespace(state_dict=lambda: weights)
    hf = SimpleNamespace(Raon1MiniDecoderLayer=lambda *_: layer)
    monkeypatch.setattr(raon1.FAMILY, "config", lambda _: None)
    monkeypatch.setattr(raon1, "load_modeling", lambda *_: hf)
    # A diagonal Hessian makes GPTQ round each input column independently.
    hessian = SimpleNamespace(n=32, get=lambda: torch.eye(32))
    calibration = SimpleNamespace(record={}, min_rows=1, layer=lambda *_: {gate: hessian})
    monkeypatch.setattr(raon1, "Calibration", lambda *_: calibration)

    cfg = load_config(RECIPE)
    out = export(cfg, src, tmp_path / "export", "experts_gate_up=bfp4,gptq")
    manifest = json.loads((out / "quant4.json").read_text())
    saved = load_file(out / "layers-00.safetensors")
    for proj, other in ((gate, up), (up, gate)):
        record = manifest["layers"]["0"][proj]
        assert record["format"] == "bfp4" and "fallback" not in record
        weight = saved[f"model.layers.0.{proj}.weight"]
        assert weight.dtype == torch.bfloat16
        rounded = weight.float()
        torch.testing.assert_close(rounded, expected[proj], rtol=0.15, atol=0)
        assert not torch.allclose(rounded, expected[other], rtol=0.15, atol=0)


@pytest.mark.parametrize("corruption", ["tamper", "e4m3"])
def test_grid_proof_rejects_changed_file(tmp_path, corruption):
    name = "model.layers.4.moe.experts.7.gate_proj.weight"
    shard = "layer.safetensors"
    index = {name: shard}
    manifest = {"layers": {"4": {"moe.experts.7.gate_proj": {"format": "bfp4"}}}}
    w = torch.zeros(32, 32, dtype=torch.bfloat16)
    w[0, 0], w[0, 1], w[1, 1] = 1.0, 7 * 2.0**-18, 5 * 2.0**-18
    save_file({name: w}, tmp_path / shard)
    assert raon1.verify_grids(tmp_path, manifest, index) == 1

    if corruption == "tamper":
        w[1, 0] = 0.27
    else:
        # One MXFP8 scale per row here. E4M3 rounds [0, 1] up to 8 * 2**-18.
        # The Tensix block's exponent rises and the unchanged [1, 1] is off its new grid.
        factor = torch.full((32, 1), 2.0**-8)
        factor[1] = 2.0**-24
        w = ((w.float() / factor).to(torch.float8_e4m3fn).float() * factor).bfloat16()
        assert w[0, 1] == 8 * 2.0**-18
    save_file({name: w}, tmp_path / shard)
    with pytest.raises(ValueError, match="off the bfp4 grid"):
        raon1.verify_grids(tmp_path, manifest, index)


@torch.no_grad()
def test_hessians_see_exactly_the_routed_rows(upstream):
    _, _, native, hf = upstream
    rng = torch.Generator().manual_seed(8)
    layer = hf.Raon1MiniDecoderLayer(native, 1).eval()
    layer.self_attn.o_proj.weight.zero_()
    layer.moe.gate.weight.zero_()
    layer.moe.gate.weight[1, 0] = 1
    layer.moe.gate.weight[2, 0] = -1
    layer.moe.gate.e_score_correction_bias.copy_(torch.tensor([2.0, 0.0, 0.0, -2.0]))
    stream = torch.randn(1, 11, native.raon_mhc_streams, native.hidden_size, generator=rng)
    stream[:, ::2, :, 0] = -2
    stream[:, 1::2, :, 0] = 2
    routed = []
    handle = layer.moe.gate.register_forward_hook(
        lambda _m, args, result: routed.append((args[0], result[0]))
    )
    sites = {
        f"moe.experts.{e}.{p}"
        for e in range(native.num_experts)
        for p in ("gate_proj", "down_proj")
    }
    hessians = raon1.collect_hessians(layer, hf, [stream], sites)
    handle.remove()
    hidden, ids = routed[0]
    for e, count in enumerate((11, 5, 6, 0)):
        p = f"moe.experts.{e}"
        rows = hidden[(ids == e).any(-1)]
        assert len(rows) == count
        if not count:
            assert f"{p}.gate_proj" not in hessians and f"{p}.down_proj" not in hessians
            continue
        expert = layer.moe.experts[e]
        down = hf.situ_glu(
            expert.gate_proj(rows), expert.up_proj(rows), expert.gate_beta, expert.value_beta
        )
        for proj, x in (("gate_proj", rows), ("down_proj", down)):
            stats = hessians[f"{p}.{proj}"]
            assert stats.n == count
            assert torch.equal(stats.h, (x.T @ x).double())


def _write_source(upstream):
    src, tc, native, hf = upstream
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(37)
        model = hf.Raon1MiniForCausalLM(native).eval()
        model.model.layers[1].moe.gate.e_score_correction_bias.copy_(
            torch.tensor([4.0, 3.0, -3.0, -4.0])
        )
        model.model.layers[1].moe.reasoning_effort_steering.fill_(0.1)
    weights, scales = {}, {}
    for name, w in model.state_dict().items():
        if ".moe.experts." in name:
            weights[name], scales[name + "_scale_inv"] = hf.quantize_mxfp8(w)
        elif name.endswith(
            ("A_log", "dt_bias", "eta", "e_score_correction_bias", "reasoning_effort_steering")
        ):
            weights[name] = w
        else:
            weights[name] = w.bfloat16()
    index = {}
    for file, tensors in (("weights.safetensors", weights), ("scales.safetensors", scales)):
        save_file(tensors, src / file, {"format": "pt"})
        index.update(dict.fromkeys(tensors, file))
    (src / packed.INDEX).write_text(json.dumps({"weight_map": index}))
    (src / "config.json").write_text(
        json.dumps({**tc, "quantization_config": {"quant_method": "mxfp8"}})
    )
    return weights, scales


def test_tiny_raon_export(upstream, tmp_path, capsys, monkeypatch):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit

    src, _, _, hf = upstream
    weights, scales = _write_source(upstream)
    tok = Tokenizer(WordLevel({f"w{i}": i for i in range(64)}, unk_token="w0"))
    tok.pre_tokenizer = WhitespaceSplit()
    tok.save(str(src / "tokenizer.json"))
    (tmp_path / "calib.txt").write_text(" ".join(f"w{i}" for i in range(1, 17)))
    (tmp_path / "short.txt").write_text("w17")
    cfg = load_config(RECIPE)
    cfg["calib"] = {
        "texts": ["calib", "short"],
        "tokens": 24,
        "slice_tokens": 32,
        "seq": 8,
        "min_expert_rows": 4,
    }
    cfg["eval"].update(texts=["calib"], tokens=8)
    out = export(
        cfg, src, tmp_path / "export", "all=bfp8,experts_gate_up@1=bfp4,gptq", data_dir=tmp_path
    )
    reported = capsys.readouterr()
    assert "Raon calibration uses 16 tokens (2 sequences of 8)" in reported.out
    assert "warning: Raon calibration uses 16 of 24 requested tokens" in reported.err
    index = answers.export_files_clean(out)
    manifest = json.loads((out / "quant4.json").read_text())
    assert set(index) == set(weights)
    assert "quantization_config" not in json.loads((out / "config.json").read_text())
    assert manifest["rounding"]["method"] == "exp" and manifest["rounding"]["damp"] == 0.1
    assert manifest["calibration"]["moe_backend"] == "dequantize"
    assert manifest["calibration"]["reasoning_effort"] == "high"
    assert manifest["calibration"]["tokens"] == 16
    declared = dict(packed.declared_tensors(manifest, index))
    assert declared == {
        name: (
            "bfp4"
            if name.startswith("model.layers.1.moe.experts.")
            and name.endswith((".gate_proj.weight", ".up_proj.weight"))
            else "bfp8"
        )
        for name in weights
        if name == "lm_head.weight" or name.endswith(("_proj.weight", "kv_a_proj_with_mqa.weight"))
    }
    for e in range(4):
        for p in ("gate_proj", "up_proj"):
            record = manifest["layers"]["1"][f"moe.experts.{e}.{p}"]
            if e >= 2:
                assert record["rounding"] == "rtn" and record["calibration_rows"] == 0
            else:
                assert "fallback" not in record

    for shard in set(index.values()):
        for name, w in load_file(out / shard).items():
            if name not in declared:
                assert torch.equal(w, weights[name]) and w.dtype == weights[name].dtype
            elif name + "_scale_inv" in scales and declared[name] == "bfp8":
                decoded = hf.dequantize_mxfp8(
                    weights[name], scales[name + "_scale_inv"], torch.float32
                )
                assert torch.equal(w, quantize(decoded, "bfp8").bfloat16())
            else:
                assert w.dtype == torch.bfloat16

    dst = tmp_path / "packed"
    records, kept = packed.pack(out, dst)
    assert set(kept) == {
        f"model.layers.{i}.self_attn.{p}.weight" for i in (0, 2) for p in ("b_proj", "rda_w_proj")
    }
    assert set(records) == declared.keys() - set(kept)
    assert packed.verify(dst) == ([], len(records))

    assert Model(cfg, src, data_dir=tmp_path).eval_tokens()[1] == [list(range(1, 9))]
    model, _ = answers.load_hf(out, "cpu")
    answers.weights_check(model.state_dict(), out, src)
    assert model.model.layers[1].effort_alpha == 0.05
    monkeypatch.setattr(answers, "load_hf", lambda *_: (model, type(model).__name__))
    monkeypatch.setattr(answers, "run_items", lambda *_: {})
    with torch.no_grad():
        assert torch.isfinite(
            model(input_ids=torch.tensor([[1, 2, 3]]), use_cache=False).logits
        ).all()
        for thinking, alpha in ((False, 0.1), (True, 0.05)):
            answers.host_run(out, out, "cpu", thinking=thinking)
            assert model.model.layers[1].effort_alpha == alpha
