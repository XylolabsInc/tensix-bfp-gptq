# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""End-to-end export of tiny random Qwen3 and Llama models built in memory (torch and
transformers, CPU): every rounded matrix on its grid by verify_grid's rule, the manifest and a
self-contained index written, the export loadable by transformers, and a second run identical."""

import hashlib
import json
import random
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from tensix_bfp import answers, packed, rldx
from tensix_bfp import chronos3 as C
from tensix_bfp import export as E
from tensix_bfp import gigachat4 as G
from tensix_bfp.bfp import on_grid
from tensix_bfp.gptq import Hessian

ROOT = Path(__file__).resolve().parents[1]
WORDS = [f"w{i}" for i in range(200)]


def test_raon1_tiny_rda_partial_block(tmp_path):
    from tensix_bfp import raon1

    name = "model.layers.0.self_attn.rda_w_proj.weight"
    w = torch.randn(40, 32, generator=torch.Generator().manual_seed(3))
    q = raon1._round_bf16(w, "bfp8", None, "exp", "rtn", "cpu")
    assert q.shape == w.shape and q.dtype == torch.bfloat16
    assert on_grid(q[:32], "bfp8")
    assert on_grid(torch.cat((q[32:], torch.zeros_like(q[32:]))), "bfp8")

    shard = "layers-00.safetensors"
    save_file({name: q}, tmp_path / shard)
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {name: shard}})
    )
    (tmp_path / "quant4.json").write_text(
        json.dumps({"layers": {"0": {"self_attn.rda_w_proj": {"format": "bfp8"}}}})
    )
    result = subprocess.run(
        [sys.executable, str(ROOT / "tools/verify_grid.py"), str(tmp_path)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "1 matrices checked, 0 off the grid" in result.stdout


@pytest.mark.parametrize("experts", ["bfp8", "bfp4"])
def test_gigachat4_tiny_export(tmp_path, experts):
    from safetensors.torch import load_file, save_file

    src = tmp_path / "giga"
    src.mkdir()
    (src / "config.json").write_text(
        json.dumps({"model_type": "gigachat4", "num_hidden_layers": 2})
    )
    (src / "tokenizer_config.json").write_text("{}")
    rng = torch.Generator().manual_seed(12)
    groups = {
        "model.layers.0.self_attn.in_proj_qkvz.weight": "bfp8",
        "model.layers.0.self_attn.out_proj.weight": "bfp8",
        "model.layers.0.self_attn.in_proj_ba.weight": "bf16",
        "model.layers.1.self_attn.q_b_proj.weight": "bfp8",
        "model.layers.1.self_attn.gate_proj.weight": "bfp8",
        "model.layers.1.self_attn.q_a_layernorm.gate_up_projection.weight": "bf16",
        "model.layers.1.self_attn.indexer.wq_b.weight": "bf16",
        "model.layers.1.mlp.gate.weight": "bf16",
        "model.layers.1.mlp.experts.0.gate_proj.weight": experts,
        "model.layers.1.mlp.experts.0.down_proj.weight": experts,
        "model.layers.1.mlp.shared_experts.up_proj.weight": "bfp8",
        "model.layers.2.eh_proj.weight": "bf16",
        "model.norm.gate_up_projection.weight": "bf16",
        "model.embed_tokens.weight": "bf16",
        "lm_head.weight": "bfp8",
    }
    original = {key: torch.randn(32, 32, generator=rng, dtype=torch.bfloat16) for key in groups}
    original["model.layers.1.mlp.gate.e_score_correction_bias"] = torch.randn(32, generator=rng)
    save_file(original, src / "model.safetensors")
    out = tmp_path / "export"
    cfg = E.load_config(ROOT / "configs/gigachat4-37b-a4b.toml")
    E.export(cfg, src, out, f"all=bfp8,experts={experts}", source_revision="test-revision")
    index = json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]
    manifest = json.loads((out / "quant4.json").read_text())
    assert index.keys() == original.keys()
    assert manifest["source_revision"] == "test-revision"
    assert manifest["lm_head"] == "bfp8"
    assert manifest["layers"]["1"]["mlp.experts.0.gate_proj"]["format"] == experts
    assert "mlp.gate" not in manifest["layers"]["1"]
    for key, weight in original.items():
        stored = load_file(out / index[key])[key]
        fmt = groups.get(key, "bf16")
        if fmt == "bf16":
            torch.testing.assert_close(stored, weight, atol=0, rtol=0)
        else:
            assert on_grid(stored, fmt)
            assert not torch.equal(stored, weight)


def test_gigachat4_gptq_hooks_see_only_rows_sent_to_each_expert():
    from torch import nn

    class Expert(nn.Module):
        def __init__(self):
            super().__init__()
            for name in G.GLU:
                setattr(self, name, nn.Linear(2, 2, bias=False))

        def forward(self, x):
            return self.down_proj(self.gate_proj(x) * self.up_proj(x))

    class RoutedLayer(nn.Module):
        def __init__(self, *_):
            super().__init__()
            self.mlp = nn.Module()
            self.mlp.experts = nn.ModuleList(Expert() for _ in range(3))

        def forward(self, x, **_):
            return torch.cat((self.mlp.experts[0](x[:, :1]), self.mlp.experts[1](x[:, 1:])), dim=1)

    layer = RoutedLayer()
    for param in layer.parameters():
        param.data.copy_(torch.eye(2))
    inputs = torch.tensor([[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]])
    cal = object.__new__(G.Calibration)
    cal.decoder, cal.cfg, cal.device = RoutedLayer, None, "cpu"
    cal.rotary, cal.hidden = lambda *_: None, [inputs]
    sites = {G.projection(k.removesuffix(".weight")).site for k in layer.state_dict()}
    actual = cal.layer(0, layer.state_dict(), sites)
    for i, x in enumerate((inputs[:, :1], inputs[:, 1:])):
        for proj, rows in (("gate_proj", x), ("down_proj", x.square())):
            h = actual[f"mlp.experts.{i}.{proj}"]
            assert h.n == rows.shape[1]
            torch.testing.assert_close(h.get(), (rows[0].T @ rows[0]) / h.n)
    assert not any(k.startswith("mlp.experts.2.") for k in actual)


def test_gigachat4_gptq_manifest_marks_each_unvisited_projection(tmp_path, monkeypatch):
    class Calibration:
        def __init__(self, *_):
            pass

        def layer(self, i, raw, sites):
            assert i == 0
            assert sites == {
                f"mlp.experts.{e}.{p}" for e in (0, 1) for p in ("gate_proj", "down_proj")
            }
            covered = Hessian(32)
            covered.add(torch.eye(32))
            return {site: covered for site in sites if site.startswith("mlp.experts.0.")}

    monkeypatch.setattr(G, "Calibration", Calibration)
    src, dst = tmp_path / "source", tmp_path / "out"
    src.mkdir()
    (src / "config.json").write_text(
        json.dumps({"model_type": "gigachat4", "num_hidden_layers": 1})
    )
    weights = {
        f"model.layers.0.mlp.experts.{i}.{p}.weight": torch.eye(32) for i in (0, 1) for p in G.GLU
    }
    weights["lm_head.weight"] = torch.eye(32)
    save_file(weights, src / "model.safetensors")
    cfg = E.load_config(ROOT / "configs/gigachat4-37b-a4b.toml")
    E.export(cfg, src, dst, "all=bfp8,experts=bfp4,gptq", method="gptq")
    manifest = json.loads((dst / "quant4.json").read_text())
    assert manifest["rounding"]["method"] == "gptq"
    for p in G.GLU:
        assert "rounding" not in manifest["layers"]["0"][f"mlp.experts.0.{p}"]
        entry = manifest["layers"]["0"][f"mlp.experts.1.{p}"]
        assert (entry["format"], entry["rounding"], entry["calibration_rows"]) == ("bfp4", "rtn", 0)


def test_export_keeps_family_specific_positional_arguments(monkeypatch):
    calls = []
    monkeypatch.setattr(rldx, "export_policy", lambda *args: calls.append(args))
    monkeypatch.setattr(E, "Checkpoint", lambda *args: "checkpoint")
    monkeypatch.setattr(E, "export_chronos3", lambda *args: calls.append(args))
    policy = {"model": {"family": "rldx"}, "quant": {"gptq_decoder": {"damp": 0.01}}}
    E.export(policy, "model", "out", "bfp4", "cpu", None, "exp", "rtn", 2, True, "proc", "tiles")
    assert calls[0][5:8] == ("proc", (), "tiles")
    chronos = {"model": {"family": "chronos3"}}
    E.export(chronos, "model", "out", "bfp8", "cpu", None, "exp", "rtn", 2, True, "revision")
    assert calls[1][-1] == "revision"


@pytest.mark.parametrize("variant", ["bfp8", "bfp4"])
def test_rldx_policy_tiles(tmp_path, variant):
    """Check source orientation, partial tiles and the manifest through the public export CLI."""
    from safetensors.torch import save_file

    src = tmp_path / "gr1"
    src.mkdir()
    (src / "config.json").write_text(json.dumps({"model_type": "RLDX-1", "select_layer": 1}))
    (src / "processor").mkdir()
    for path in ("LICENSE.md", "NOTICE", "embodiment_id", "processor_config", "statistics"):
        p = src / path if "." in path or path == "NOTICE" else src / "processor" / (path + ".json")
        p.write_text("{}")
    rng = torch.Generator().manual_seed(123)

    def rand(*shape):
        return torch.randn(shape, generator=rng, dtype=torch.bfloat16)

    layer = rldx.LANGUAGE + "layers.0.layer."
    conv = rldx.VISUAL + "patch_embed.proj.weight"
    emb = "action_model.state_encoder.layer1.W"
    merger = rldx.VISUAL + "deepstack_merger_list.2.linear_fc1.weight"
    tensors = {k: rand(32, 64) for k in rldx.TABLES}
    tensors.update({layer + p + ".weight": rand(32, 64) for p in E.FAMILIES["qwen3"].linears})
    tensors.update(
        {
            conv: rand(36, 3, 2, 2, 2),
            emb: rand(2, 20, 40),
            merger: rand(32, 64),
            rldx.LM_HEAD: rand(32, 64),
        }
    )
    save_file(tensors, src / "model.safetensors")
    out = tmp_path / variant
    config = ROOT / "configs/rldx-1.1-ft-gr1.toml"
    args = ["--config", str(config), "--model", str(src)]
    expected_decoder = {}
    if variant == "bfp4":
        with pytest.raises(ValueError, match="requires --calibrated-decoder"):
            E.main([*args, "--out", str(out), "--variant", variant, "--device", "cpu"])
        cache = tmp_path / "calibrated"
        cache.mkdir()
        cached_tiles, recs = {}, {}
        for k in tensors:
            if k.startswith(layer):
                expected_decoder[k] = torch.ones_like(tensors[k])
                cached_tiles[k], recs[k] = packed.pack_tensor(expected_decoder[k], "bfp4")
        save_file(cached_tiles, cache / "model.safetensors")
        (cache / packed.PACK_JSON).write_text(
            json.dumps(
                {
                    "format": packed.FORMAT,
                    "format_version": packed.FORMAT_VERSION,
                    "tile": [32, 32],
                    "face": [16, 16],
                    "tensors": recs,
                }
            )
        )
        rounding = {
            "method": "gptq",
            "damp": 0.01,
            "projection_damp": {},
            "calibration_revision": "ea7ac0b68f87da62f1e726771bba0fe74300802f",
            "calibration_cases": [{"episode": 998}],
        }
        (cache / "rounding.json").write_text(json.dumps(rounding))
        args.extend(["--calibrated-decoder", str(cache)])
        with pytest.raises(ValueError, match="disagree with the configured"):
            E.main([*args, "--out", str(out), "--variant", variant, "--device", "cpu"])
        rounding["projection_damp"] = {"mlp.down_proj": 0.001}
        (cache / "rounding.json").write_text(json.dumps(rounding))
    if variant == "bfp8":
        processor = tmp_path / "backbone"
        processor.mkdir()
        for name, data in {
            "config.json": '{"model_type":"qwen3_vl"}',
            "tokenizer_config.json": "{}",
            "tokenizer.json": "{}",
            "preprocessor_config.json": "{}",
            "chat_template.jinja": "template",
            "model.safetensors": "unused",
        }.items():
            (processor / name).write_text(data)
        args.extend(["--processor", str(processor)])
    assert E.main([*args, "--out", str(out), "--variant", variant, "--device", "cpu"]) == 0
    if variant == "bfp8":
        assert (out / "backbone_processor/chat_template.jinja").read_text() == "template"
        assert not (out / "backbone_processor/model.safetensors").exists()
    decoded = packed.load_bf16(out)
    records = packed.read_manifest(out)["tensors"]
    assert decoded.keys() == tensors.keys() - {rldx.LM_HEAD}
    man = json.loads((out / "quant4.json").read_text())
    assert man["global_linears"][merger]["format"] == "bfp8"
    assert man["global_linears"][emb]["format"] == ("bf16" if variant == "bfp8" else "bfp8")
    raw_parameters = rldx.TABLES | ({emb} if variant == "bfp8" else set())
    for name in raw_parameters:
        assert torch.equal(decoded[name], tensors[name])
        assert name not in records
    for name, rec in records.items():
        fmt = variant if name.startswith(layer) else "bfp8"
        assert rec["format"] == fmt
        if name in expected_decoder:
            assert torch.equal(decoded[name], expected_decoder[name])
            continue
        source = tensors[name]
        mat = source.transpose(1, 2) if name == emb else source.flatten(1)
        padded = torch.nn.functional.pad(mat, (0, -mat.shape[-1] % 32, 0, -mat.shape[-2] % 32))
        want = (
            E.quantize(padded, fmt)
            if padded.ndim == 2
            else torch.stack([E.quantize(m, fmt) for m in padded])
        )
        assert torch.equal(decoded[name], want)
    check = subprocess.check_output([sys.executable, ROOT / "tools/verify_grid.py", out], text=True)
    assert f"{9 if variant == 'bfp8' else 10} matrices checked, 0 off the grid" in check
    with pytest.raises(ValueError, match="vision, motion and MSAT"):
        E.main([*args, "--out", str(out), "--variant", "vision=bfp4"])


def tokenizer_json(path):
    from tokenizers import Tokenizer, models, pre_tokenizers

    vocab = {"[UNK]": 0, "<s>": 1, "</s>": 2, **{w: i + 3 for i, w in enumerate(WORDS)}}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.save(str(path))


@pytest.mark.parametrize(
    "variant", ["all=bfp8,lm_head=bf16", "all=bfp4,mlp_gate_up=bfp8,lm_head=bf16,gptq"]
)
def test_glm4v_text_export(tmp_path, variant):
    from safetensors.torch import save_file
    from transformers.models.glm4v.configuration_glm4v import Glm4vTextConfig
    from transformers.models.glm4v.modeling_glm4v import Glm4vTextModel

    src, data = tmp_path / "source", tmp_path / "data"
    src.mkdir()
    data.mkdir()
    (data / "calib_en.txt").write_text(" ".join(WORDS * 4))
    cfg = Glm4vTextConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=256,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 500000,
            "partial_rotary_factor": 0.5,
            "mrope_section": [2, 3, 3],
        },
    )
    cfg._attn_implementation = "sdpa"
    torch.manual_seed(17)
    model = Glm4vTextModel(cfg).eval()
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "norm" in name:
                param.uniform_(0.5, 1.5)
            if name.endswith(".bias"):
                param.uniform_(-0.02, 0.02)
    prefix = "model.language_model."
    tensors = {prefix + name: t.bfloat16() for name, t in model.state_dict().items()}
    tensors["lm_head.weight"] = torch.randn(256, 64, dtype=torch.bfloat16) / 64
    tensors["model.visual.fake.weight"] = torch.ones(32, 32, dtype=torch.bfloat16)
    save_file(tensors, src / "model.safetensors")
    (src / "config.json").write_text(
        json.dumps(
            {"model_type": "glm4v", "text_config": cfg.to_dict(), "tie_word_embeddings": False}
        )
    )
    tokenizer_json(src / "tokenizer.json")

    family = "glm4v_text"
    recipe = config(tmp_path, family)
    md = E.Model(E.load_config(recipe), src, data_dir=data)
    raw = md.raw_layer(0)
    layer = md.build(0, {k: v.float() for k, v in raw.items()})
    x = md.embed([3, 4, 5, 6])
    rotary = md.rope(x.shape[1])
    parts = md.fam.run_layer(layer, x, rotary, parts=True)
    assert torch.equal(parts[-1], layer(x, position_embeddings=rotary))

    out = run(tmp_path, data, {family: src}, family, variant, tmp_path / "out")
    exported_cfg = json.loads((out / "config.json").read_text())
    assert exported_cfg["architectures"] == ["Glm4vTextModel"]
    assert exported_cfg["model_type"] == "glm4v_text"
    assert exported_cfg["hidden_size"] == cfg.hidden_size
    assert "vision_config" not in exported_cfg and "text_config" not in exported_cfg
    loaded = Glm4vTextModel.from_pretrained(
        out, key_mapping={r"^model\.language_model\.": ""}, local_files_only=True
    )
    manifest = json.loads((out / "quant4.json").read_text())
    fmts = manifest["layers"]["0"]
    assert len(fmts) == 6 and fmts["mlp.gate_up_proj"]["format"] == "bfp8"
    assert manifest["lm_head_tensor"] == "lm_head.weight" and manifest["lm_head"] == "bf16"
    written = E.Checkpoint(out, prefix)
    assert set(written.index) == tensors.keys() - {"model.visual.fake.weight"}
    for name, t in tensors.items():
        if name not in written.index:
            continue
        proj = name.removeprefix(prefix + "layers.0.").removesuffix(".weight")
        actual = written.get(name)
        if proj in fmts:
            assert on_grid(actual, fmts[proj]["format"])
            assert not torch.equal(actual, t)
        else:
            assert torch.equal(actual, t)
    for name, param in loaded.state_dict().items():
        assert torch.equal(param, written.get(prefix + name))


def tiny_model(d, family):
    import transformers as tf

    torch.manual_seed(0)
    common = dict(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=256,
        bos_token_id=1,
        eos_token_id=2,
    )
    if family == "qwen3":
        cfg = tf.Qwen3Config(tie_word_embeddings=True, **common)
        model = tf.Qwen3ForCausalLM(cfg)
    else:
        cfg = tf.LlamaConfig(tie_word_embeddings=False, **common)
        model = tf.LlamaForCausalLM(cfg)
    with torch.no_grad():  # norms away from 1, so that the norm weights matter
        for n, p in model.named_parameters():
            if "norm" in n:
                p.uniform_(0.5, 1.5)
    model.to(torch.bfloat16).save_pretrained(d)
    tokenizer_json(d / "tokenizer.json")


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    base = tmp_path_factory.mktemp("tiny")
    data = base / "data"
    data.mkdir()
    rnd = random.Random(0)
    (data / "calib_en.txt").write_text(" ".join(rnd.choice(WORDS) for _ in range(3000)))
    models = {}
    for family in ("qwen3", "llama"):
        d = base / family
        d.mkdir()
        tiny_model(d, family)
        models[family] = d
    return base, data, models


def config(base, family):
    p = base / f"{family}.toml"
    p.write_text(
        f'[model]\nname = "tiny-{family}"\nfamily = "{family}"\n'
        '[calib]\ntexts = ["calib_en"]\ntokens = 512\nseq = 64\n'
        "[quant]\ndamp = 0.1\n"
    )
    return p


def run(base, data, models, family, variant, out, *extra):
    argv = [
        "--config",
        str(config(base, family)),
        "--model",
        str(models[family]),
        "--out",
        str(out),
        "--variant",
        variant,
        "--device",
        "cpu",
        "--data",
        str(data),
        *extra,
    ]
    assert E.main(argv) == 0
    return out


def digest(d):
    return {f.name: hashlib.md5(f.read_bytes()).hexdigest() for f in sorted(d.iterdir())}


@pytest.mark.parametrize(
    "family,variant",
    [
        ("qwen3", "all=bfp4,lm_head=bf16,gptq"),
        ("llama", "attn_qkv=bfp8,attn_o=bfp8,mlp=bfp4,lm_head=bfp4,gptq"),
        ("llama", "all=bfp8"),
    ],
)
def test_export(setup, tmp_path, family, variant):
    base, data, models = setup
    out = run(base, data, models, family, variant, tmp_path / "out")
    v = E.parse(variant, E.FAMILIES[family], 0.1)

    # every rounded matrix on its grid, by the shipped checker
    r = subprocess.run(
        [sys.executable, str(ROOT / "tools/verify_grid.py"), str(out)],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stdout + r.stderr
    expected = 14 + (v.of("lm_head") in ("bfp4", "bfp8"))
    assert f"{expected} matrices checked, 0 off the grid" in r.stdout

    # the manifest
    man = json.loads((out / "quant4.json").read_text())
    assert list(man) == [
        "layers",
        "online_signs",
        "variant",
        "model",
        "online_block",
        "exponent_search",
        "rounding",
        "lm_head",
        "lm_head_tensor",
    ]
    assert man["variant"] == v.tag() and man["model"] == f"tiny-{family}"
    for i in ("0", "1"):
        assert list(man["layers"][i]) == list(E.FAMILIES[family].linears)
        for name, p in E.FAMILIES[family].linears.items():
            assert man["layers"][i][name] == {"format": v.of(p.group, int(i)), "online": False}
    if v.gptq:
        assert man["rounding"] == {
            "method": "exp",
            "damp": 0.1,
            "formats": ["bfp4"],
            "exponent_offsets": [-1, 0],
        }
        assert man["exponent_search"] is True
    else:
        assert man["rounding"] == {"method": "rtn"} and man["exponent_search"] is False
    tied = family == "qwen3"
    assert man["lm_head_tensor"] == ("model.embed_tokens.weight" if tied else "lm_head.weight")

    # a self-contained index that names every tensor of the original
    wm = answers.export_files_clean(out)
    orig = answers.weight_map(models[family])
    assert set(orig) <= set(wm) and "lm_head.weight" in wm
    assert not any(f.is_symlink() for f in out.iterdir())

    # transformers loads the export; its weights are the files' and differ from the original's
    m, _ = answers.load_hf(out, "cpu")
    rec = answers.weights_check(m.state_dict(), out, models[family])
    assert rec["differ_from_bf16"] > 0
    q = m.state_dict()["model.layers.0.self_attn.q_proj.weight"].float()
    assert on_grid(q, v.of("attn_qkv", 0))


def tiny_qwen35_moe(d, numbered):
    """A two-layer Qwen3.5 MoE checkpoint: one Gated DeltaNet and one attention layer, the experts
    stacked as transformers writes them or numbered as some fine-tunes store them."""
    from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as hf
    from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig

    torch.manual_seed(1)
    text = dict(
        vocab_size=256,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_num_key_heads=8,
        linear_num_value_heads=16,
        linear_key_head_dim=8,
        linear_value_head_dim=4,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        num_experts=6,
        num_experts_per_tok=2,
        layer_types=["linear_attention", "full_attention"],
        max_position_embeddings=256,
        tie_word_embeddings=False,
    )
    model = hf.Qwen3_5MoeForCausalLM(Qwen3_5MoeTextConfig(**text)).to(torch.bfloat16)
    state = {}
    for k, w in model.state_dict().items():
        k = k.replace("model.", "model.language_model.", 1) if k.startswith("model.") else k
        prefix, routed, last = k.rpartition("mlp.experts.")
        if routed:
            w = torch.randn_like(w.float()).mul(0.05).bfloat16()
        if routed and numbered:
            for e, x in enumerate(w):
                named = {"down_proj": {"down_proj": x}}.get(last) or dict(
                    zip(("gate_proj", "up_proj"), x.chunk(2), strict=True)
                )
                for n, y in named.items():
                    state[f"{prefix}mlp.experts.{e}.{n}.weight"] = y.clone()
        else:
            state[k] = w.clone()
    # an expert that the router never picks
    state["model.language_model.layers.0.mlp.gate.weight"][5] = 0
    save_file(state, d / "model.safetensors")
    model.config.save_pretrained(d)
    raw = json.loads((d / "config.json").read_text())
    config = {
        "model_type": "qwen3_5_moe",
        "architectures": ["Qwen3_5MoeForConditionalGeneration"],
        "text_config": raw,
        "tie_word_embeddings": False,
    }
    (d / "config.json").write_text(json.dumps(config))
    tokenizer_json(d / "tokenizer.json")
    return state


@pytest.mark.parametrize("numbered", [False, True])
@pytest.mark.parametrize("variant", ["all=bfp8,lm_head=bf16", "all=bfp4,ab=bfp4,lm_head=bf16,gptq"])
def test_qwen35_moe_export(setup, tmp_path, variant, numbered):
    base, data, _ = setup
    src = tmp_path / "src"
    src.mkdir()
    original = tiny_qwen35_moe(src, numbered)
    family = E.FAMILIES["qwen3_5_moe"]
    out = run(base, data, {"qwen3_5_moe": src}, "qwen3_5_moe", variant, tmp_path / "out")
    r = subprocess.run(
        [sys.executable, str(ROOT / "tools/verify_grid.py"), str(out)],
        capture_output=True,
        text=True,
    )
    # five GDN projections or four of attention, three of the shared expert, two expert stacks
    assert r.returncode == 0 and "19 matrices checked, 0 off the grid" in r.stdout, (
        r.stdout + r.stderr
    )
    v = E.parse(variant, family, 0.1)
    man = json.loads((out / "quant4.json").read_text())
    wm = answers.export_files_clean(out)
    from safetensors.torch import load_file

    got = {k: w for f in set(wm.values()) for k, w in load_file(out / f).items()}
    prefix = "model.language_model.layers."
    for i in ("0", "1"):
        for name, proj in {**family.linears, **family.experts}.items():
            key = f"{prefix}{i}.{name}" + ("" if name in family.experts else ".weight")
            if key in got:
                assert man["layers"][i][name] == {
                    "format": v.of(proj.group, int(i)),
                    "online": False,
                }
    assert man["layers"]["0"]["mlp.shared_expert_gate"]["format"] == "bf16"
    router = prefix + "0.mlp.gate.weight"
    assert torch.equal(got[router], original[router])
    # the stacked experts are close to the original ones, whichever way those were stored
    raw = {k: w for k, w in original.items() if k.startswith(prefix + "1.")}
    stacked = family.native(raw)
    for name, shape in (("gate_up_proj", (6, 64, 64)), ("down_proj", (6, 64, 32))):
        key = f"{prefix}1.mlp.experts.{name}"
        assert got[key].shape == shape and got[key].dtype == torch.bfloat16
        limit = 0.01 if "gptq" not in variant else 0.35
        assert E.rel(stacked[key].float(), got[key].float()) < limit
    assert not any(".experts.0." in k for k in got)

    # transformers loads the export, as the KL and answer checks do
    m, _ = answers.load_hf(out, "cpu")
    assert answers.weights_check(m.state_dict(), out, src)["differ_from_bf16"] > 0


def test_max_growth_reaches_rounding_and_manifest(setup, tmp_path, monkeypatch):
    base, data, models = setup
    cfg = E.load_config(config(base, "llama"))
    cfg["quant"]["max_growth"] = 2
    seen = []
    inner = E.round_proj

    def spy(w, fmt, prep, method, max_growth):
        seen.append(max_growth)
        return inner(w, fmt, prep, method, max_growth)

    monkeypatch.setattr(E, "round_proj", spy)
    E.export(cfg, models["llama"], tmp_path / "out", "all=bfp4,gptq", "cpu", data)
    assert len(seen) == 15 and set(seen) == {2}  # 14 projections and the head
    man = json.loads((tmp_path / "out" / "quant4.json").read_text())
    assert man["rounding"]["max_growth"] == 2


@pytest.mark.parametrize(
    "family,bound",
    [("whisper", 2), ("llama", 1), ("llama", True), ("llama", "2"), ("llama", float("inf"))],
)
def test_max_growth_refusals(family, bound):
    with pytest.raises(ValueError, match="max_growth"):
        E.check_max_growth({"quant": {"max_growth": bound}, "model": {"family": family}})


def test_max_growth_bounds_each_expert(monkeypatch):
    """One expert's grown channel goes back to plain rounding; the other experts keep theirs."""
    from types import SimpleNamespace

    family = E.FAMILIES["qwen3_5_moe"]
    g = torch.Generator().manual_seed(4)
    w = (torch.randn(3, 32, 16, generator=g) * 0.05).to(torch.bfloat16)
    grown = E.quantize(w.float().flatten(0, 1), "bfp4").view(3, 32, 16)
    grown[:, :, 5] = 0  # not what plain rounding gives, but within the bound
    grown[1, :, 5] = 1.0
    monkeypatch.setattr(E, "round_matrix", lambda x, *a: grown.flatten(0, 1) if len(x) == 96 else x)
    monkeypatch.setattr(E, "gptq_prep", lambda *a: None)
    fam = E.replace(
        family,
        linears={},
        experts={"mlp.experts.gate_up_proj": family.experts["mlp.experts.gate_up_proj"]},
    )
    v = E.parse("all=bfp4,gptq", family, 0.1)
    v.max_growth = 2
    raw = {
        "layers.0.mlp.experts.gate_up_proj": w,
        "layers.0.post_attention_layernorm.weight": torch.zeros(16),
    }
    md = SimpleNamespace(fam=fam, hf=None)
    q = E.convert_layer(md, v, 0, raw, {"mlp": torch.eye(16)}, {})[
        "layers.0.mlp.experts.gate_up_proj"
    ]
    assert torch.equal(q[1, :, 5], E.quantize(w[1].float(), "bfp4")[:, 5])
    keep = torch.ones_like(q, dtype=torch.bool)
    keep[1, :, 5] = False
    assert torch.equal(q[keep], grown[keep])


def test_qwen35_moe_refusals(setup, tmp_path):
    base, data, _ = setup
    family = E.FAMILIES["qwen3_5_moe"]
    for spec in ("all=bfp8,router=bfp8", "all=bfp8,router@0=bfp8"):
        with pytest.raises(ValueError, match="router stays bf16"):
            E.parse(spec, family, 0.1)
    state = tiny_qwen35_moe(tmp_path, True)
    raw = {
        k: w
        for k, w in state.items()
        if k != "model.language_model.layers.0.mlp.experts.3.up_proj.weight"
    }
    with pytest.raises(ValueError, match="missing"):
        family.native(raw)
    config_path = tmp_path / "config.json"
    raw_config = json.loads(config_path.read_text())
    raw_config["text_config"]["num_experts"] = 8
    config_path.write_text(json.dumps(raw_config))
    md = E.Model(E.load_config(config(base, "qwen3_5_moe")), tmp_path, "cpu", data)
    with pytest.raises(ValueError, match="6 experts, the config says 8"):
        md.raw_layer(0)


def test_qwen35_moe_experts_follow_transformers(setup, tmp_path):
    """The recorded forward gives the module's own output, and each expert's Hessian counts the tokens sent to it."""
    base, data, _ = setup
    tiny_qwen35_moe(tmp_path, False)
    cfg = E.load_config(config(base, "qwen3_5_moe"))
    with torch.no_grad():
        md = E.Model(cfg, tmp_path, "cpu", data)
        raw = md.raw_layer(1)
        h = torch.randn(1, 40, 64)
        m = md.build(1, {k: x.float() for k, x in raw.items()})
        want, picks = m.mlp(h), m.mlp.gate(h.view(-1, 64))[2]
        m = E.patch(md.build(1, {k: x.float() for k, x in raw.items()}))
        hessians = [Hessian(32) for _ in range(6)]
        md.fam.patch_experts(m, hessians)
        torch.testing.assert_close(m.mlp(h), want, atol=0.02, rtol=0.02)
    assert [x.n for x in hessians] == [int((picks == e).sum()) for e in range(6)]


@pytest.mark.parametrize("family", ["qwen3", "llama"])
def test_cpu_load_without_accelerate(setup, family, monkeypatch):
    """CPU loading must not request a device map when Accelerate is absent."""
    from transformers import AutoModelForCausalLM

    _, _, models = setup
    load = AutoModelForCausalLM.from_pretrained

    def load_on_cpu(*args, **kwargs):
        assert "device_map" not in kwargs
        return load(*args, **kwargs)

    monkeypatch.setitem(sys.modules, "accelerate", None)
    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained", load_on_cpu)
    model, name = answers.load_hf(models[family], "cpu")
    assert name == "AutoModelForCausalLM"
    assert model.device.type == "cpu"


def test_deterministic(setup, tmp_path):
    base, data, models = setup
    spec = "all=bfp4,lm_head=bf16,gptq"
    a = run(base, data, models, "qwen3", spec, tmp_path / "a", "--manifest-format", "1")
    b = run(base, data, models, "qwen3", spec, tmp_path / "b", "--manifest-format", "1")
    assert digest(a) == digest(b)
    man = json.loads((a / "quant4.json").read_text())
    assert "lm_head_tensor" not in man


@pytest.mark.parametrize(
    "omni,variant",
    [
        (False, "all=bfp8"),
        (True, "all=bfp8"),
        (False, "all=bfp4,attn_gate=bfp8,lm_head=bf16,gptq"),
    ],
)
def test_lfm3_export(tmp_path, omni, variant):
    from safetensors.torch import load_file, save_file

    from tensix_bfp import answers, kl

    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "Lfm3ForCausalLM"):
        pytest.skip("requires Transformers with native LFM3")
    torch.manual_seed(31)
    cfg = transformers.Lfm3Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=3,
        layer_types=["conv", "full_attention", "sliding_attention"],
        num_attention_heads=16,
        num_key_value_heads=2,
        head_dim=32,
        sliding_window=8,
        max_position_embeddings=128,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    model = transformers.Lfm3ForCausalLM(cfg).to(torch.bfloat16)
    raw = cfg.to_dict()
    raw["rope_parameters"]["full_attention"]["rope_type"] = "default"
    prefix = "model.language_model." if omni else "model."
    weights = {
        prefix + key.removeprefix("model.").replace(".g_proj.", ".gate_proj."): value
        for key, value in model.state_dict().items()
        if key != "lm_head.weight"
    }
    if omni:
        weights["model.audio_encoder.extra.weight"] = torch.zeros(32, 32).bfloat16()
        raw = {"model_type": "lfm3_omni", "text_config": raw, "tie_word_embeddings": True}
    src = tmp_path / "original"
    src.mkdir()
    (src / "config.json").write_text(json.dumps(raw))
    save_file(weights, src / "model.safetensors")
    tokenizer_json(src / "tokenizer.json")
    data = tmp_path / "data"
    data.mkdir()
    (data / "calib_en.txt").write_text(" ".join(WORDS))
    params = E.load_config(
        ROOT / "configs" / ("lfm3-omni-2b-text.toml" if omni else "lfm3-1.7b.toml")
    )
    params["calib"].update(texts=["calib_en"], tokens=64, seq=32)
    out = E.export(params, src, tmp_path / "out", variant, data_dir=data, source_revision="test")
    manifest = json.loads((out / "quant4.json").read_text())
    assert manifest["source_revision"] == "test"
    assert manifest["lm_head_tensor"] == prefix + "embed_tokens.weight"
    assert manifest["layers"]["1"]["self_attn.gate_proj"]["format"] == "bfp8"
    assert manifest["layers"]["2"]["feed_forward.w2"]["format"] == (
        "bfp4" if "gptq" in variant else "bfp8"
    )
    assert "self_attn.q_proj" not in manifest["layers"]["0"]
    assert "conv.in_proj" not in manifest["layers"]["1"]
    index = json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]
    assert index.keys() == {key for key in weights if key.startswith(prefix)}
    conv = prefix + "layers.0.conv.conv.weight"
    assert torch.equal(load_file(out / index[conv])[conv], weights[conv])
    for layer, declared in manifest["layers"].items():
        tensors = load_file(out / f"layers-{int(layer):02d}.safetensors")
        for proj, rec in declared.items():
            assert on_grid(tensors[f"{prefix}layers.{layer}.{proj}.weight"], rec["format"])
    result = subprocess.run(
        [sys.executable, str(ROOT / "tools/verify_grid.py"), str(out)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr

    base, _ = answers.load_hf(src, "cpu")
    loaded, _ = answers.load_hf(out, "cpu")
    for decoder in (base, loaded):
        rope = decoder.config.rope_parameters["full_attention"]
        assert rope["rope_type"] == "proportional"
        freq = decoder.model.rotary_emb.full_attention_inv_freq
        assert freq.device == decoder.device == torch.device("cpu")
        assert torch.count_nonzero(freq[freq.numel() // 2 :]) == 0
    gate = prefix + "layers.1.self_attn.gate_proj.weight"
    assert torch.equal(base.model.layers[1].self_attn.g_proj.weight, weights[gate])
    assert torch.equal(
        loaded.model.layers[1].self_attn.g_proj.weight, load_file(out / index[gate])[gate]
    )
    checked = answers.weights_check(loaded.state_dict(), out, src)
    assert checked["not_in_model"] == 0
    refs = kl.ref_logprobs(src, [[1, 3, 5]], [1], "cpu", tmp_path)
    ((positions, divergence, *_),) = kl.kl_rows(loaded, [[1, 3, 5]], [1], refs, "cpu")
    assert positions == 2 and 0 <= divergence < 1


def test_lfm3_rejects_old_transformers(tmp_path, monkeypatch):
    import transformers

    from tensix_bfp import answers

    (tmp_path / "config.json").write_text('{"model_type":"lfm3"}')
    monkeypatch.setattr(transformers, "__version__", "5.13.0")
    with pytest.raises(ImportError, match=r"LFM3.*transformers>=5\.25\.0"):
        answers.load_hf(tmp_path, "cpu")


def test_cli_empty_qwen_variant_exports_bf16(setup, tmp_path):
    base, data, models = setup
    cfg = config(base, "qwen3")
    with cfg.open("a") as file:
        file.write('variants = ["all=bfp4,gptq"]\n')
    out = tmp_path / "bf16"
    args = [
        "--config",
        str(cfg),
        "--model",
        str(models["qwen3"]),
        "--out",
        str(out),
        "--device",
        "cpu",
        "--variant",
        "",
        "--data",
        str(data),
    ]
    assert E.main(args) == 0
    recipe = json.loads((out / "quant4.json").read_text())
    assert {r["format"] for layer in recipe["layers"].values() for r in layer.values()} == {"bf16"}
    assert recipe["lm_head"] == "bf16"
    assert recipe["rounding"] == {"method": "rtn"}


@pytest.mark.parametrize(
    "family, args, variant, device",
    [
        ("z-image-turbo", [], "bfp8", "cpu"),
        ("z-image-turbo", ["--variant", "bfp8"], "bfp8", "cpu"),
        ("z-image-turbo", ["--variant", "mixed"], "mixed", "cuda:0"),
        ("z-image-turbo", ["--device", "cuda:0"], "bfp8", "cuda:0"),
        ("qwen3-0.6b", ["--variant", ""], "", "cuda:0"),
    ],
)
def test_cli_auto_device_respects_family_and_variant(monkeypatch, family, args, variant, device):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    calls = []
    monkeypatch.setattr(E, "export", lambda *args, **kwargs: calls.append(args[3:5]))
    path = ROOT / "configs" / f"{family}.toml"
    assert E.main(["--config", str(path), "--model", "model", "--out", "out", *args]) == 0
    assert calls == [(variant, device)]


def test_chronos3_fixture():
    groups = C.calibration_rows()
    assert len(groups) == 16
    assert sum(map(len, groups.values())) == 1024
    assert hashlib.sha256(C.holdout_csv()).hexdigest() == C.HOLDOUT_SHA256
    scales = C.quantile_scales()
    assert len(scales) == 103 and scales[51] == 0 and scales == scales[::-1]


@pytest.mark.parametrize("size,variant", [("tiny", "bfp4"), ("tiny", "bfp8"), ("small", "bfp4")])
def test_chronos3_export(tmp_path, monkeypatch, size, variant):
    from safetensors.torch import load_file, save_file

    mixed = size == "small"
    dims = {"num_layers": 2 if mixed else 1, "d_model": 32, "d_ff": 64, "num_heads": 1}
    monkeypatch.setitem(C.SIZES, size, tuple(dims.values()))
    rows = [list(C.values(i, 255)) for i in range(4)]
    visible = int(C.patch_inputs(torch.tensor(rows), 17)[3].sum())
    monkeypatch.setitem(C.CALIBRATION, "visible_rows", visible)
    monkeypatch.setattr(C, "calibration_rows", lambda: {(255, 17): rows})
    base = tmp_path / "base"
    base.mkdir()
    config = {
        **dims,
        "model_type": "chronos3",
        "dtype": "float16",
        "layer_norm_epsilon": 1e-6,
        "chronos_config": {"quantiles": list(C.QUANTILES)},
    }
    (base / "config.json").write_text(json.dumps(config))
    gen = torch.Generator().manual_seed(0)
    weights = {}

    def random(name, *shape):
        weights[name] = (torch.randn(shape, generator=gen) * 0.02).half()

    prefix = "encoder.block.0."
    for projection in C.ATTENTION:
        shape = (32, 64) if projection.endswith(".o") else (64, 32)
        random(prefix + projection + ".weight", *shape)
    random(prefix + "layer.2.mlp.wi.weight", 64, 32)
    random(prefix + "layer.2.mlp.wo.weight", 32, 64)
    for i in range(3):
        random(prefix + f"layer.{i}.layer_norm.weight", 32)
    time = prefix + "layer.0.self_attention."
    for name in ("q_norm.weight", "k_norm.weight"):
        random(time + name, 64)
    random(time + "logn_gain", 1)
    if mixed:
        weights.update(
            {
                name.replace(prefix, "encoder.block.1.", 1): tensor.clone()
                for name, tensor in weights.items()
            }
        )
    for name, inputs, outputs in (
        ("input_patch_embedding", 48, 32),
        ("frame.mlp", 11, 32),
        ("output_patch_embedding", 32, 1648),
    ):
        for layer, source, target in (
            ("hidden_layer", inputs, 64),
            ("output_layer", 64, outputs),
            ("residual_layer", inputs, outputs),
        ):
            random(f"{name}.{layer}.weight", target, source)
            random(f"{name}.{layer}.bias", target)
    random("shared.weight", 2, 32)
    random("text.sentinel.weight", 1, 32)
    random("text.tags.weight", 11, 1024)
    random("encoder.final_layer_norm.weight", 32)
    save_file(weights, base / "model.safetensors")
    out = tmp_path / variant
    revision = "1" * 40
    assert (
        E.main(
            [
                "--config",
                str(ROOT / f"configs/chronos-3-{size}.toml"),
                "--model",
                str(base),
                "--out",
                str(out),
                "--variant",
                variant,
                "--device",
                "cpu",
                "--source-revision",
                revision,
            ]
        )
        == 0
    )

    manifest = json.loads((out / "quant4.json").read_text())
    assert manifest["family"] == "chronos3" and manifest["source_revision"] == revision
    assert manifest["calibration"]["applied"] == (variant == "bfp4")
    assert ("recipe" in manifest) == mixed
    if mixed:
        assert manifest["recipe"] == C.SMALL_BFP4_RECIPE
        assert manifest["global_linears"] == {
            name: {"format": "bfp8", "online": False} for name in C.QUANTILE_HEAD
        }
        assert all(r["format"] == "bfp8" for r in manifest["layers"]["1"].values())
        assert all(manifest["layers"]["0"][p]["format"] == "bfp4" for p in C.MLP)
    index = json.loads((out / "model.safetensors.index.json").read_text())
    assert index["metadata"]["quant4"] == variant
    assert index["weight_map"].keys() == weights.keys()
    for shard in set(index["weight_map"].values()):
        for name, tensor in load_file(out / shard).items():
            assert tensor.dtype == torch.bfloat16 and tensor.shape == weights[name].shape
            if name.startswith("encoder.block."):
                _, _, layer, relative = name.split(".", 3)
                record = manifest["layers"][layer].get(relative.removesuffix(".weight"))
                assert shard == f"layers-{int(layer):02d}.safetensors"
                if record is not None:
                    assert on_grid(tensor, record["format"])
                else:
                    assert torch.equal(tensor, weights[name].bfloat16())
            elif mixed and name in {p + ".weight" for p in C.QUANTILE_HEAD}:
                assert on_grid(tensor, "bfp8") and not torch.equal(tensor, weights[name].bfloat16())
            else:
                assert torch.equal(tensor, weights[name].bfloat16())
    assert index["weight_map"]["output_patch_embedding.hidden_layer.weight"] == "head.safetensors"
    assert index["weight_map"]["text.tags.weight"] == "rest.safetensors"
    assert json.loads((out / "config.json").read_text()) == {**config, "dtype": "bfloat16"}
    result = subprocess.run(
        [sys.executable, str(ROOT / "tools/verify_grid.py"), str(out)],
        capture_output=True,
        text=True,
        check=True,
    )
    checked = 23 if mixed else 10
    assert result.stdout.strip() == f"{checked} matrices checked, 0 off the grid"


def test_refuses_nonempty_out(setup, tmp_path):
    base, data, models = setup
    (tmp_path / "x").write_text("x")
    with pytest.raises(SystemExit):
        run(base, data, models, "qwen3", "all=bfp8", tmp_path)


def test_variant_parse():
    fam = E.FAMILIES["qwen3_5"]
    v = E.parse("all=bfp4,ab=bfp4,lm_head=bf16,gptq,mlp@1-2+5=bfp8", fam, 0.1)
    assert v.of("gdn_in", 0) == "bfp4" and v.of("ab") == "bfp4" and v.of("lm_head") == "bf16"
    assert v.of("mlp_down", 2) == "bfp8" and v.of("mlp_down", 3) == "bfp4"
    assert v.tag() == (
        "ab=bfp4,attn_o=bfp4,attn_qkv=bfp4,gdn_in=bfp4,gdn_out=bfp4,lm_head=bf16,"
        "mlp_down=bfp4,mlp_gate_up=bfp4,router=bf16 gptq+damp0.1+mlp@1-2+5=bfp8"
    )
    with pytest.raises(ValueError):
        E.parse("all=int4", fam, 0.1)


def test_chat_chunks_cover_text_without_gaps():
    md = object.__new__(E.Model)
    md.cfg = {"eval": {"texts": ["text"], "formats": ["chat"], "tokens": 6, "chunks": 3}}
    md.bos_ids = lambda: []
    md.chat_prefix = lambda: [90, 91]
    md._text_ids = lambda: lambda text, prefix: list(range(20))
    _, seqs, first = md.eval_tokens()
    assert first == [2, 2, 2]
    assert [t for seq in seqs for t in seq[2:]] == list(range(12))
    md.cfg["eval"]["tokens"] = 2
    with pytest.raises(ValueError, match="prefix"):
        md.eval_tokens()


@pytest.mark.parametrize("fmt", ["bfp4", "bfp8"])
def test_tied_head_export_matches_loaded_embedding(setup, tmp_path, fmt):
    from safetensors.torch import load_file
    from transformers import Qwen3ForCausalLM

    base, data, models = setup
    out = tmp_path / "out"
    run(base, data, models, "qwen3", f"all=bf16,lm_head={fmt}", out)
    man = json.loads((out / "quant4.json").read_text())
    tensors = load_file(str(out / "head.safetensors"))
    name = man["lm_head_tensor"]
    assert name == "model.embed_tokens.weight"
    assert torch.equal(tensors[name], tensors["lm_head.weight"])
    assert on_grid(tensors[name].float(), fmt)
    model = Qwen3ForCausalLM.from_pretrained(out)
    assert torch.equal(model.lm_head.weight, tensors[name])
    assert torch.equal(model.model.embed_tokens.weight, tensors[name])


def test_hessian_normalization_uses_model_epsilon(setup, tmp_path, monkeypatch):
    import shutil

    base, data, models = setup
    model_dir = tmp_path / "llama"
    shutil.copytree(models["llama"], model_dir)
    config_path = model_dir / "config.json"
    cfg = json.loads(config_path.read_text())
    cfg["rms_norm_eps"] = 0.002
    config_path.write_text(json.dumps(cfg))
    seen = []
    original = E.plain_norm

    def record(x, eps=1e-6):
        seen.append(eps)
        return original(x, eps)

    monkeypatch.setattr(E, "plain_norm", record)
    run(
        base,
        data,
        {"llama": model_dir},
        "llama",
        "all=bf16,lm_head=bfp8,gptq",
        tmp_path / "out",
        "--bfp8",
        "gptq",
    )
    assert seen and set(seen) == {0.002}
    x = torch.tensor([[0.0001, 0.0002]])
    expected = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 0.002)
    assert torch.equal(original(x, 0.002), expected)


def test_tied_bf16_head_preserves_embedding(setup, tmp_path):
    from safetensors.torch import load_file
    from transformers import Qwen3ForCausalLM

    base, data, models = setup
    original = load_file(str(models["qwen3"] / "model.safetensors"))["model.embed_tokens.weight"]
    out = run(base, data, models, "qwen3", "all=bf16,lm_head=bf16", tmp_path / "out")
    index = json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]
    assert index["model.embed_tokens.weight"] == index["lm_head.weight"] == "head.safetensors"
    model = Qwen3ForCausalLM.from_pretrained(out)
    assert torch.equal(model.model.embed_tokens.weight, original)
    assert torch.equal(model.lm_head.weight, original)


def test_tied_gptq_head_matches_embedding(setup, tmp_path):
    from transformers import Qwen3ForCausalLM

    base, data, models = setup
    out = run(base, data, models, "qwen3", "all=bf16,lm_head=bfp4,gptq", tmp_path / "out")
    model = Qwen3ForCausalLM.from_pretrained(out)
    assert torch.equal(model.model.embed_tokens.weight, model.lm_head.weight)
    assert on_grid(model.lm_head.weight.float(), "bfp4")


@pytest.mark.parametrize(
    "variant", ["all=bfp8,lm_head=bf16", "all=bfp8,enc_fc1=bfp4,enc_fc2=bfp4,lm_head=bf16,gptq"]
)
def test_whisper_export(tmp_path, variant):
    """The two towers stay distinct, the biases survive, and HF restores the single tied table."""
    import wave

    import transformers as tf
    from safetensors.torch import load_file

    from tensix_bfp.packed import declared_tensors
    from tensix_bfp.whisper import TOKEN_TABLE, calibration_audio

    base, dest = tmp_path / "base", tmp_path / "out"
    config = tf.WhisperConfig(
        d_model=32,
        encoder_layers=2,
        decoder_layers=1,
        encoder_attention_heads=2,
        decoder_attention_heads=2,
        encoder_ffn_dim=64,
        decoder_ffn_dim=64,
        vocab_size=64,
        num_mel_bins=8,
        max_source_positions=50,
        max_target_positions=32,
        pad_token_id=0,
        decoder_start_token_id=1,
        eos_token_id=2,
        bos_token_id=1,
    )
    original = tf.WhisperForConditionalGeneration(config).half()
    with torch.no_grad():
        for name, param in original.named_parameters():
            if name.endswith(".bias"):
                param.uniform_(-0.25, 0.25)
    original.save_pretrained(base)
    tf.WhisperFeatureExtractor(feature_size=8, chunk_length=1).save_pretrained(base)
    audio = tmp_path / "clip.wav"
    with wave.open(str(audio), "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", ""))
        wav.writeframes(bytes(range(256)) * 8)
    calib = {
        "audio": [audio.name],
        "sha256": {audio.name: "bad"},
        "sample_rate": 16000,
        "window_seconds": 1,
    }
    with pytest.raises(ValueError, match="SHA-256"):
        list(calibration_audio(calib, tmp_path))
    calib["sha256"][audio.name] = hashlib.sha256(audio.read_bytes()).hexdigest()
    cfg = {
        "model": {
            "name": "tiny",
            "family": "whisper",
            "source": "tiny",
            "revision": "local",
            "license": "test",
        },
        "calib": calib,
        "quant": {"damp": 0.1},
    }
    E.export(cfg, base, dest, variant, "cpu", tmp_path)
    manifest = json.loads((dest / "quant4.json").read_text())
    index = json.loads((dest / "model.safetensors.index.json").read_text())
    wm = index["weight_map"]
    assert index["metadata"]["quant4"] == manifest["variant"]
    assert TOKEN_TABLE in wm and "proj_out.weight" not in wm
    assert manifest["calibration"]["sha256"] == calib["sha256"]
    assert manifest["lm_head_tensor"] == TOKEN_TABLE and manifest["rounding"]["bfp8"] == "rtn"
    declared = dict(declared_tensors(manifest, wm))
    assert len(declared) == 22
    assert len(manifest["layers"]["0"]) == 4 and len(manifest["extra"]) == 18
    for name, fmt in declared.items():
        expected = "bfp4" if "gptq" in variant and ".encoder." in name and ".fc" in name else "bfp8"
        assert fmt == expected and on_grid(load_file(dest / wm[name])[name], fmt)
    restored = tf.WhisperForConditionalGeneration.from_pretrained(dest, dtype=torch.bfloat16)
    assert restored.proj_out.weight is restored.model.decoder.embed_tokens.weight
    for name, value in original.named_parameters():
        if name not in declared:
            assert torch.equal(restored.get_parameter(name), value.bfloat16()), name


@pytest.mark.parametrize(
    "size,voice",
    [
        ("0b6", "custom_voice"),
        ("1b7", "custom_voice"),
        ("1b7", "voice_design"),
        ("0b6", "base"),
        ("1b7", "base"),
    ],
)
@pytest.mark.parametrize("fmt", ["bfp8", "bfp4"])
def test_speech_components(tmp_path, size, voice, fmt):
    """Both indices round-trip, even where the predictor and talker have identical suffixes."""
    from safetensors.torch import save_file

    from tensix_bfp import packed
    from tensix_bfp import qwen3_tts as speech

    width = 64 if size == "1b7" else 32
    talker = dict(
        hidden_size=width,
        num_hidden_layers=1,
        num_code_groups=16,
        code_predictor_config=dict(hidden_size=32, num_hidden_layers=1),
    )
    config = dict(
        model_type="qwen3_tts", talker_config=talker, tts_model_size=size, tts_model_type=voice
    )
    codec = dict(model_type="qwen3_tts_tokenizer_12hz", decoder_config=dict(num_hidden_layers=1))
    original, export = tmp_path / "source", tmp_path / "export"
    original.mkdir()
    export.mkdir()
    torch.manual_seed(7)

    def rand(n=32, m=32):
        return torch.randn(n, m)

    root = {
        speech.HEAD: rand(32, width),
        "talker.model.norm.weight": rand(width, 1).flatten(),
        "talker.code_predictor.model.norm.weight": rand(32, 1).flatten(),
    }
    for k in ("text", "codec"):
        root[f"talker.model.{k}_embedding.weight"] = rand(32, width)
    for p in ("talker.text_projection.linear_fc1", "talker.text_projection.linear_fc2"):
        root[p + ".weight"], root[p + ".bias"] = rand(), rand(1).flatten()
    for j in range(15):
        root[f"talker.code_predictor.model.codec_embedding.{j}.weight"] = rand(32, width)
        root[f"talker.code_predictor.lm_head.{j}.weight"] = rand()
    if size == "1b7":
        root["talker.code_predictor.small_to_mtp_projection.weight"] = rand(32, width)
        root["talker.code_predictor.small_to_mtp_projection.bias"] = rand(1).flatten()
    if voice == "base":
        root["speaker_encoder.fc.bias"] = rand(1, width).flatten()
    sub = {
        "decoder.pre_transformer.input_proj.weight": rand(),
        "decoder.pre_transformer.output_proj.weight": rand(),
        "decoder.pre_transformer.input_proj.bias": rand(1).flatten(),
        "decoder.pre_transformer.output_proj.bias": rand(1).flatten(),
        "encoder.buffer": torch.arange(8),
    }
    for stack, tensors in ((speech.TALKER, root), (speech.PREDICTOR, root), (speech.DECODER, sub)):
        for p in speech.PROJECTIONS:
            tensors[f"{stack}0.{p}.weight"] = rand()
    grams = {f"0.{p.site}": torch.eye(32) for p in speech.PROJECTIONS.values()}
    for part, conf, tensors in ((".", config, root), ("speech_tokenizer", codec, sub)):
        src, dst = original / part, export / part
        src.mkdir(exist_ok=True)
        (src / "config.json").write_text(json.dumps(conf))
        save_file(tensors, src / "model.safetensors")
        speech.write_component(dst, src, conf, {"variant": fmt}, fmt, "cpu", grams.__getitem__)
        man = json.loads((dst / "quant4.json").read_bytes())
        declared = dict(packed.declared_tensors(man, packed.shards(dst)))
        assert set(packed.shards(dst)) == tensors.keys()
        assert set(declared.values()) == ({"bfp8", fmt} if part == "." else {"bfp8"})
        for name, value in tensors.items():
            saved = E.Checkpoint(dst, "").get(name)
            if name in declared:
                assert on_grid(saved, declared[name])
            else:
                assert torch.equal(saved, value.bfloat16() if value.is_floating_point() else value)
    compressed, back = tmp_path / "packed", tmp_path / "back"
    packed.pack(export, compressed)
    assert packed.verify(compressed) == ([], 21)
    packed.unpack(compressed, back)
    for part in (".", "speech_tokenizer"):
        src, dst = E.Checkpoint(export / part, ""), E.Checkpoint(back / part, "")
        assert all(torch.equal(src.get(k), dst.get(k)) for k in src.index)
    nested = compressed / "speech_tokenizer" / packed.PACK_JSON
    rec = json.loads(nested.read_bytes())
    next(iter(rec["tensors"].values()))["bf16_sha256"] = "0" * 64
    nested.write_text(json.dumps(rec))
    assert any("bf16_sha256" in msg for msg in packed.verify(compressed)[0])


@pytest.fixture
def tiny_zimage(tmp_path, monkeypatch):
    from safetensors.torch import save_file

    from tensix_bfp import zimage_reference

    root = tmp_path / "source"
    rng = torch.Generator(device="cpu").manual_seed(12)

    def rand(*shape):
        return torch.randn(shape, generator=rng, device="cpu")

    def component(name, config):
        directory = root / name
        directory.mkdir(parents=True)
        filename = "config.json" if name != "scheduler" else "scheduler_config.json"
        (directory / filename).write_text(json.dumps(config))
        return directory

    tokenizer = root / "tokenizer"
    tokenizer.mkdir(parents=True)
    tokenizer_json(tokenizer / "tokenizer.json")
    (tokenizer / "tokenizer_config.json").write_text(
        json.dumps({"chat_template": "{{ messages }}"})
    )
    (tokenizer / "vocab.json").write_text("{}")
    (tokenizer / "merges.txt").write_text("#version: 0.2\n")
    component(
        "scheduler",
        dict(
            _class_name="FlowMatchEulerDiscreteScheduler",
            num_train_timesteps=1000,
            shift=3.0,
            use_dynamic_shifting=False,
        ),
    )
    text = {"model.embed_tokens.weight": rand(64, 64), "model.norm.weight": rand(64)}
    for i in range(2):
        for name, dims in {
            "self_attn.q_proj": (128, 64),
            "self_attn.k_proj": (64, 64),
            "self_attn.v_proj": (64, 64),
            "self_attn.o_proj": (64, 128),
            "self_attn.q_norm": (32,),
            "self_attn.k_norm": (32,),
            "mlp.gate_proj": (128, 64),
            "mlp.up_proj": (128, 64),
            "mlp.down_proj": (64, 128),
        }.items():
            text[f"model.layers.{i}.{name}.weight"] = rand(*dims)
    text = {name: value.bfloat16() for name, value in text.items()}
    directory = component(
        "text_encoder", dict(num_hidden_layers=2, head_dim=32, rope_theta=1000000)
    )
    save_file(text, directory / "model.safetensors")

    dit = {
        "x_pad_token": rand(1, 96),
        "cap_pad_token": rand(1, 96),
        "all_x_embedder.2-1.weight": rand(96, 64),
        "all_final_layer.2-1.linear.weight": rand(64, 96),
        "t_embedder.mlp.0.weight": rand(64, 32),
        "cap_embedder.1.weight": rand(96, 64),
    }
    for stack in ("layers", "noise_refiner", "context_refiner"):
        for name, dims in {
            "attention.to_q": (96, 96),
            "attention.to_k": (96, 96),
            "attention.to_v": (96, 96),
            "attention.to_out.0": (96, 96),
            "attention.norm_q": (32,),
            "attention.norm_k": (32,),
            "feed_forward.w1": (256, 96),
            "feed_forward.w3": (256, 96),
            "feed_forward.w2": (96, 256),
        }.items():
            dit[f"{stack}.0.{name}.weight"] = rand(*dims)
    directory = component(
        "transformer",
        dict(
            dim=96,
            n_heads=3,
            n_layers=1,
            n_refiner_layers=1,
            axes_dims=[8, 12, 12],
            axes_lens=[24, 12, 12],
            rope_theta=256.0,
        ),
    )
    weight_map = {}
    for i in range(2):
        shard = f"diffusion_pytorch_model-{i + 1:05d}-of-00002.safetensors"
        tensors = dict(list(dit.items())[i::2])
        save_file(tensors, directory / shard)
        weight_map.update(dict.fromkeys(tensors, shard))
    (directory / "diffusion_pytorch_model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map})
    )
    vae = {
        "encoder.conv_in.weight": rand(8, 3, 3, 3),
        "decoder.conv_in.weight": rand(8, 16, 3, 3),
        "decoder.conv_in.bias": rand(8),
        "decoder.conv_out.weight": rand(3, 8, 3, 3),
    }
    directory = component("vae", {"use_quant_conv": False, "use_post_quant_conv": False})
    save_file(vae, directory / "diffusion_pytorch_model.safetensors")
    (root / "model_index.json").write_text("{}")
    pins = {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in root.rglob("*")
        if path.is_file()
    }
    monkeypatch.setattr(zimage_reference, "SOURCE_FILES", pins, raising=False)
    return root, text, dit, vae


def test_zimage_bundle(tiny_zimage, tmp_path, monkeypatch):
    from safetensors.torch import load_file

    from tensix_bfp import zimage

    src, text, dit, vae = tiny_zimage
    out = tmp_path / "bfp8"
    monkeypatch.setattr(zimage, "SHARD_PAYLOAD_LIMIT", 100_000)
    build = zimage._write_component
    published = []

    def observe(src, stage, name, *args):
        assert {p.parent.name for p in out.glob("*/COMPLETE")} == set(published)
        published.append(name)
        return build(src, stage, name, *args)

    monkeypatch.setattr(zimage, "_write_component", observe)
    config = E.load_config(ROOT / "configs/z-image-turbo.toml")
    assert E.export(config, src, out, "bfp8") == out
    assert published == ["tokenizer", "scheduler", "text_encoder", "transformer", "vae"]
    root = json.loads((out / "config.json").read_bytes())
    assert root["model_type"] == "z_image_turbo"
    assert root["schema_version"] == 1
    assert root["source"]["model_revision"] == zimage.REVISION
    assert len(root["source"]["files_sha256"]) == 64
    assert root["runner_load_checks"]["qkv_order"]["transformer/layout.json"] == ["q", "k", "v"]
    assert root["runner_load_checks"]["qk_permutation"]["qk_order"] == zimage.QK_ORDER
    assert root["precision_recipe"] == "bfp8"
    assert root["max_text_positions"] == 512
    assert root["rng_version"] == "philox4x32-10-box-muller-v1"
    assert root["supported_shapes"] == [{"width": n, "height": n} for n in (256, 1024)]
    assert root["components"] == {name: name for name in published}
    manifest = json.loads((out / root["file_manifest"]).read_bytes())
    assert manifest["schema_version"] == 1
    assert manifest["files"].keys() == {
        p.relative_to(out).as_posix() for p in out.glob("*/*") if p.is_file()
    }
    for name, receipt in manifest["files"].items():
        data = (out / name).read_bytes()
        assert receipt == {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    for component in published:
        assert (out / component / "COMPLETE").read_bytes() == b""
    for name in zimage.TOKENIZER_FILES:
        assert (out / "tokenizer" / name).read_bytes() == (src / "tokenizer" / name).read_bytes()
    assert json.loads((out / "scheduler/scheduler_config.json").read_bytes()) == {
        "_class_name": "FlowMatchEulerDiscreteScheduler",
        "num_train_timesteps": 1000,
        "shift": 3.0,
        "use_dynamic_shifting": False,
        "schedule_version": "fixed-shift-inclusive-zero-v1",
    }

    for component, source, count in (("text_encoder", text, 14), ("transformer", dit, 21)):
        path = out / component
        quant = json.loads((path / "quant4.json").read_bytes())
        assert quant["default_format"] == "bf16"
        assert quant["rounding"] == {"method": "rtn"}
        declared = dict(packed.declared_tensors(quant, packed.shards(path)))
        assert len(declared) == count and set(declared.values()) == {"bfp8"}
        assert packed.verify(path) == ([], count)
        decoded = packed.load_bf16(path)
        records = packed.read_manifest(path)["tensors"]
        assert set(decoded) == set(source)
        for name, value in source.items():
            if component == "transformer" and name.split(".", 2)[-1] in zimage.QK_TENSORS:
                heads = value.shape[0] // 32
                order = torch.tensor(
                    [h * 32 + j for h in range(heads) for p in (0, 1) for j in range(p, 32, 2)]
                )
                moved = zimage.permute_qk(value, 32)
                assert torch.equal(
                    moved[order.argsort()].view(torch.int32), value.view(torch.int32)
                )
                value = value[order]
            if name in declared:
                assert records[name]["stored_shape"] == list(value.shape)
                assert records[name]["orientation"] == "transposed"
                value = E.quantize(value, "bfp8")
            assert torch.equal(decoded[name].view(torch.int16), value.bfloat16().view(torch.int16))

        index = json.loads((path / packed.INDEX).read_bytes())
        assert len(set(index["weight_map"].values())) > 1
        assert index["metadata"]["total_size"] == sum(
            records[name]["bytes"] if name in records else value.numel() * 2
            for name, value in source.items()
        )
    layout = json.loads((out / "transformer/layout.json").read_bytes())
    assert layout == {"qkv_order": ["q", "k", "v"], "qk_order": "per_head_even_then_odd"}
    text_rotary = load_file(out / "text_encoder/rotary.safetensors")
    for name, fn in (("cos", torch.cos), ("sin", torch.sin)):
        table = text_rotary[name]
        assert table.shape == (512, 32) and table.dtype == torch.float32
        assert torch.equal(table[:, :16], table[:, 16:])
        assert table[1, 0] == fn(torch.tensor(1.0))
    dit_rotary = load_file(out / "transformer/rotary.safetensors")
    for axis, shape in enumerate(((24, 4, 2), (12, 6, 2), (12, 6, 2))):
        table = dit_rotary[f"axis{axis}"]
        assert table.shape == shape and table.dtype == torch.float32
        assert table[0, 0].tolist() == [1, 0]
    vae_out = out / "vae"
    layout = json.loads((vae_out / "layout.json").read_bytes())
    assert layout == {
        "conv_source_layout": "OIHW",
        "conv_prepared_layout": "TILE_LAYOUT",
        "conv_preparer": "ttnn.prepare_conv_weights",
        "activation_layout": "NHWC",
    }
    decoded = load_file(vae_out / "model.safetensors")
    assert (
        set(decoded) == set(packed.shards(vae_out)) == {k for k in vae if k.startswith("decoder.")}
    )
    assert all(torch.equal(t, vae[k].bfloat16()) for k, t in decoded.items())


@pytest.mark.parametrize("file", ["tokenizer/vocab.json", "text_encoder/model.safetensors"])
def test_zimage_checks_source_pin_before_publish(tiny_zimage, tmp_path, file):
    from safetensors.torch import load_file, save_file

    src, *_ = tiny_zimage
    out = tmp_path / "bfp8"
    config = E.load_config(ROOT / "configs/z-image-turbo.toml")
    with pytest.raises(ValueError, match="requires GPTQ calibration"):
        E.export(config, src, out, "mixed")
    assert not out.exists()
    path = src / file
    if path.suffix == ".safetensors":
        weights = load_file(path)
        weights["model.norm.weight"] = torch.zeros_like(weights["model.norm.weight"])
        changed = path.with_suffix(".pending")
        save_file(weights, changed)
        changed.replace(path)
    else:
        path.write_text('{"ok": 0}')
    with pytest.raises(ValueError, match="SHA-256 differs from the pinned public revision"):
        E.export(config, src, out, "bfp8")
    assert not out.exists()


def test_zimage_resume_binds_source_and_verifies_published_files(
    tiny_zimage, tmp_path, monkeypatch
):
    from tensix_bfp import zimage, zimage_reference

    src, *_ = tiny_zimage
    out = tmp_path / "bfp8"
    config = E.load_config(ROOT / "configs/z-image-turbo.toml")
    build = zimage._write_component

    def interrupt(src, stage, name, *args):
        if name == "transformer":
            raise RuntimeError("interrupted")
        return build(src, stage, name, *args)

    with monkeypatch.context() as patch:
        patch.setattr(zimage, "_write_component", interrupt)
        with pytest.raises(RuntimeError, match="interrupted"):
            E.export(config, src, out, "bfp8")
    assert {p.parent.name for p in out.glob("*/COMPLETE")} == {
        "tokenizer",
        "scheduler",
        "text_encoder",
    }
    assert not (out / "transformer").exists()
    assert not (out / "vae").exists()
    markers = {marker: marker.stat().st_mtime_ns for marker in out.glob("*/COMPLETE")}

    filename = "tokenizer/vocab.json"
    original = (src / filename).read_bytes()
    replacement = b'{"replacement": 0}'
    (src / filename).write_bytes(replacement)
    with monkeypatch.context() as patch:
        # Simulate repinning a different valid source while reusing the same output directory.
        patch.setitem(
            zimage_reference.SOURCE_FILES, filename, hashlib.sha256(replacement).hexdigest()
        )
        with pytest.raises(FileExistsError, match="receipt differs in source"):
            E.export(config, src, out, "bfp8")
    (src / filename).write_bytes(original)

    vocab = out / "tokenizer/vocab.json"
    vocab.write_text("corrupted")
    with pytest.raises(ValueError, match="file size or SHA-256 differs"):
        E.export(config, src, out, "bfp8")
    vocab.write_bytes((src / "tokenizer/vocab.json").read_bytes())
    assert E.export(config, src, out, "bfp8") == out
    assert len(list(out.glob("*/COMPLETE"))) == 5
    assert all(marker.stat().st_mtime_ns == mtime for marker, mtime in markers.items())


def test_zimage_resume_recovers_process_exit_after_manifest_write(tiny_zimage, tmp_path):
    import fcntl

    from tensix_bfp import zimage, zimage_reference

    src, *_ = tiny_zimage
    out = tmp_path / "bfp8"
    cfg = ROOT / "configs/z-image-turbo.toml"
    script = """
import json
import os
import sys
from pathlib import Path
import torch
from tensix_bfp import export, zimage_reference

config, source, output, pins, threads, interop = sys.argv[1:]
torch.set_num_threads(int(threads))
torch.set_num_interop_threads(int(interop))
zimage_reference.SOURCE_FILES = json.loads(pins)
rename = Path.rename
def interrupt(self, target):
    if target == Path(output) / 'scheduler':
        os._exit(42)
    return rename(self, target)
Path.rename = interrupt
export.export(export.load_config(config), source, output, 'bfp8')
"""
    stopped = subprocess.run(
        [
            sys.executable,
            "-c",
            script,
            cfg,
            src,
            out,
            json.dumps(zimage_reference.SOURCE_FILES),
            str(torch.get_num_threads()),
            str(torch.get_num_interop_threads()),
        ],
        check=False,
    )
    assert stopped.returncode == 42
    marker = out / "tokenizer/COMPLETE"
    mtime = marker.stat().st_mtime_ns
    assert not (out / "scheduler/COMPLETE").exists()
    assert "scheduler/COMPLETE" in zimage._read_json(out / zimage.MANIFEST)["files"]
    assert E.export(E.load_config(cfg), src, out, "bfp8") == out
    assert marker.stat().st_mtime_ns == mtime
    assert len(list(out.glob("*/COMPLETE"))) == 5
    assert not (out / zimage.EXPORT_STAGING).exists()
    with (out / zimage.EXPORT_LOCK).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError):
            E.export(E.load_config(cfg), src, out, "bfp8")


@pytest.mark.parametrize(
    "damaged, error",
    [
        ("text_encoder/rotary.safetensors", "missing required rotary tables"),
        ("transformer/rotary.safetensors", "rotary table names, dtypes or shapes differ"),
        ("transformer/layout.json:qkv_order", "expected qkv_order"),
        ("transformer/layout.json:qk_order", "expected the per-head Q/K permutation"),
    ],
)
def test_zimage_quantization_preflight_checks_runner_assets(tiny_zimage, tmp_path, damaged, error):
    from safetensors.torch import save_file

    from tensix_bfp import zimage, zimage_quality

    source, *_ = tiny_zimage
    output = tmp_path / "bfp8"
    cfg = E.load_config(ROOT / "configs/z-image-turbo.toml")
    E.export(cfg, source, output, "bfp8")
    config = zimage._read_json(output / "config.json")
    source_sha256 = config["source"]["files_sha256"]
    zimage_quality.check_bundle(output, "bfp8", {}, None, source_sha256)

    file, _, key = damaged.partition(":")
    path = output / file
    manifest_path = output / zimage.MANIFEST
    manifest = zimage._read_json(manifest_path)
    if key:
        layout = zimage._read_json(path)
        layout[key] = ["k", "q", "v"] if key == "qkv_order" else "adjacent"
        zimage._write_json(path, layout)
    elif file.startswith("text_encoder/"):
        path.unlink()
    else:
        save_file({"axis0": torch.zeros(1)}, path)
    if path.is_file():
        manifest["files"][file] = zimage._file_record(path)
    else:
        del manifest["files"][file]
    zimage._write_json(manifest_path, manifest)
    with pytest.raises(ValueError, match=error):
        zimage_quality.check_bundle(output, "bfp8", {}, None, source_sha256)


def test_zimage_mixed_bundle_uses_captured_grams_and_promotions(tiny_zimage, tmp_path, monkeypatch):
    from tensix_bfp import zimage, zimage_reference
    from tensix_bfp.zimage_calibration import SCHEMA, Site
    from tensix_bfp.zimage_quality import check_bundle

    source, text, dit, _ = tiny_zimage
    output = tmp_path / "mixed"
    hessians = tmp_path / "capture"
    hessians.mkdir()
    config = ROOT / "configs/z-image-turbo.toml"
    specs, splits = zimage_reference.load_prompt_sets(config)
    sampling = zimage_reference.calibration_sampling(
        specs["calibration"], splits["calibration"], False
    )
    run = {
        **sampling,
        "schema": SCHEMA,
        "source": zimage_reference.source_receipt(source),
        "runtime": zimage_reference.runtime_receipt("cpu", "zimage_calibration"),
    }
    zimage._write_json(hessians / "run.json", run)
    fingerprint = zimage_reference.run_fingerprint(run)
    receipt = {}
    generator = torch.Generator().manual_seed(10)
    for component, proj, weights in (
        ("text_encoder", E.FAMILIES["qwen3"].linears, text),
        ("transformer", E.ZIMAGE_LINEARS, dit),
    ):
        model_config = zimage._read_json(source / component / "config.json")
        for key, names in zimage.projection_sites(component, model_config, proj).items():
            width = weights[f"{names[0]}.weight"].shape[1]
            stats = Site(width, component == "text_encoder", "cpu")
            stats.add(torch.randn((32, width), generator=generator).bfloat16())
            path = hessians / f"{key}.safetensors"
            stats.save(path, fingerprint, len(run["prompts"]))
            receipt[key] = {
                "width": width,
                "rows": stats.rows,
                "calls": stats.calls,
                "file": zimage._file_record(path),
            }
    zimage._write_json(hessians / "complete.json", {"run_sha256": fingerprint, "sites": receipt})
    cfg = E.load_config(config)
    cfg["quant"]["promotions"] = {"transformer.noise_refiner.0": ["mlp_down"]}
    assert E.export(cfg, source, output, "mixed", hessians=hessians) == output
    records = packed.read_manifest(output / "transformer")["tensors"]
    assert records["noise_refiner.0.feed_forward.w2.weight"]["format"] == "bfp8"
    assert records["context_refiner.0.feed_forward.w2.weight"]["format"] == "bfp4"
    assert records["layers.0.feed_forward.w1.weight"]["format"] == "bfp4"
    assert records["layers.0.attention.to_q.weight"]["format"] == "bfp8"
    assert packed.verify(output / "transformer") == ([], 21)
    assert packed.verify(output / "text_encoder") == ([], 14)
    dequant = packed.load_bf16(output / "transformer")
    name = "layers.0.attention.to_q.weight"
    expected = E.quantize(zimage.permute_qk(dit[name], 32), "bfp8").bfloat16()
    assert torch.equal(
        zimage.undo_qk_permutation(dequant[name], 32), zimage.undo_qk_permutation(expected, 32)
    )
    name = "layers.0.feed_forward.w1.weight"
    assert not torch.equal(dequant[name], E.quantize(dit[name].bfloat16(), "bfp4").bfloat16())
    assert torch.equal(dequant["x_pad_token"], dit["x_pad_token"].bfloat16())
    bundle = zimage._read_json(output / "config.json")
    plan = zimage_reference.calibration_plan(sampling)
    assert bundle["calibration"]["run_sha256"] == fingerprint
    assert bundle["calibration"]["plan"] == plan
    source_sha256 = bundle["source"]["files_sha256"]
    check_bundle(output, "mixed", cfg["quant"]["promotions"], plan, source_sha256)
    changed_prompt = {**sampling["prompts"][0], "text": "A replacement prompt."}
    stale_plans = {
        "prompt_sha256": "0" * 64,
        "seeds": [1],
        "sizes": [1024],
        "steps": 2,
        "selected_prompts_sha256": zimage_reference.calibration_plan(
            {**sampling, "prompts": [changed_prompt, *sampling["prompts"][1:]]}
        )["selected_prompts_sha256"],
    }
    for key, value in stale_plans.items():
        bad_plan = {**plan, key: value}
        with pytest.raises(ValueError, match="captured calibration plan differs"):
            check_bundle(output, "mixed", cfg["quant"]["promotions"], bad_plan, source_sha256)

    runtime = bundle["export_runtime"]
    monkeypatch.setattr(E, "set_tf32", lambda *_: None)
    changed_runtime = {**runtime, "backend": {**runtime["backend"], "device": "cuda:0"}}
    monkeypatch.setattr(zimage_reference, "runtime_receipt", lambda *_: changed_runtime)
    with pytest.raises(FileExistsError, match="receipt differs in export_runtime"):
        E.export(cfg, source, output, "mixed", "cuda:0", hessians=hessians)
    changed_runtime = {**runtime, "implementation_sha256": "0" * 64}
    with pytest.raises(FileExistsError, match="receipt differs in export_runtime"):
        E.export(cfg, source, output, "mixed", hessians=hessians)


# --- MiniCPM5 MoE: numbered experts, the gated attention's q_proj, a dense first layer ----------


def tiny_minicpm5(d):
    """A two-layer MiniCPM5 MoE checkpoint in the published layout: q_proj (each head's query rows,
    then its gate rows), numbered experts, a float32 correction bias and an untied head."""
    import transformers as tf
    from safetensors.torch import save_file

    torch.manual_seed(0)
    cfg = tf.MiniCPM5MoeConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        moe_intermediate_size=32,
        n_routed_experts=8,
        num_experts_per_tok=2,
        n_shared_experts=1,
        routed_scaling_factor=2.5,
        max_position_embeddings=256,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    model = tf.MiniCPM5MoeForCausalLM(cfg)
    state = {}
    for name, p in model.state_dict().items():
        p = p.detach().clone()
        if "norm" in name:
            p.uniform_(0.5, 1.5)
        elif "e_score_correction_bias" in name:
            p.uniform_(-0.05, 0.05)
        elif p.is_floating_point():
            p.normal_(0, 0.05)
        if name.endswith("mlp.experts.gate_up_proj"):
            base = name.removesuffix("gate_up_proj")
            for e, w in enumerate(p):
                gate, up = w.chunk(2)
                state[f"{base}{e}.gate_proj.weight"] = gate
                state[f"{base}{e}.up_proj.weight"] = up
        elif name.endswith("mlp.experts.down_proj"):
            base = name.removesuffix("down_proj")
            for e, w in enumerate(p):
                state[f"{base}{e}.down_proj.weight"] = w
        else:
            state[name.replace("self_attn.q_gate_proj", "self_attn.q_proj")] = p
    state = {
        k: v if k.endswith("e_score_correction_bias") else v.to(torch.bfloat16)
        for k, v in state.items()
    }
    save_file(state, d / "model.safetensors")
    raw = cfg.to_dict()
    raw.update(architectures=["MiniCPM5MoEForCausalLM"], use_gated_attention=True)
    raw.pop("mlp_layer_types", None)
    raw["first_k_dense_replace"] = 1
    (d / "config.json").write_text(json.dumps(raw))
    tokenizer_json(d / "tokenizer.json")
    return state


@pytest.mark.parametrize("variant", ["all=bfp8", "all=bfp8,experts=bfp4,gptq"])
def test_minicpm5_export(setup, tmp_path, variant):
    from safetensors import safe_open

    from tensix_bfp import minicpm5 as M

    base, data, _ = setup
    src = tmp_path / "minicpm5"
    src.mkdir()
    state = tiny_minicpm5(src)
    out = run(base, data, {"minicpm5_moe": src}, "minicpm5_moe", variant, tmp_path / "out")
    v = E.parse(variant, M.FAMILY, 0.1)
    v.fmt.pop("ab")  # the generic default of a group this family does not have

    r = subprocess.run(
        [sys.executable, str(ROOT / "tools/verify_grid.py"), str(out)],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stdout + r.stderr
    # layer 0: q, k, v, o and the dense MLP; layer 1: q, k, v, o, the shared expert and 8 experts
    assert "39 matrices checked, 0 off the grid" in r.stdout

    man = json.loads((out / "quant4.json").read_text())
    assert man["family"] == "minicpm5_moe" and man["variant"] == v.tag()
    assert "ab=" not in man["variant"] and man["lm_head"] == "bfp8"
    assert man["lm_head_tensor"] == "lm_head.weight"
    assert set(man["layers"]["0"]) == {
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
        "mlp.gate_proj",
        "mlp.up_proj",
        "mlp.down_proj",
    }
    sparse = man["layers"]["1"]
    assert len(sparse) == 4 + 3 + 8 * 3 and "mlp.gate" not in sparse
    for name, record in sparse.items():
        want = "bfp4" if v.gptq and name.startswith("mlp.experts.") else "bfp8"
        assert record["format"] == want, name
    if v.gptq:
        assert man["rounding"]["method"] == "exp" and man["exponent_search"] is True
    else:
        assert man["rounding"] == {"method": "rtn"}

    # the stored router, its float32 bias, norms and embedding come through unchanged
    wm = answers.export_files_clean(out)
    assert set(state) <= set(wm)
    for name in (
        "model.layers.1.mlp.gate.weight",
        "model.layers.1.mlp.gate.e_score_correction_bias",
        "model.layers.1.input_layernorm.weight",
        "model.embed_tokens.weight",
    ):
        with safe_open(str(out / wm[name]), "pt") as f:
            assert torch.equal(f.get_tensor(name), state[name]), name

    # transformers loads the export as its gated attention and stacked experts
    import transformers as tf

    m = tf.AutoModelForCausalLM.from_pretrained(out, dtype=torch.float32).eval()
    sd = m.state_dict()

    def stored(name):
        with safe_open(str(out / wm[name]), "pt") as f:
            return f.get_tensor(name).float()

    q = stored("model.layers.1.self_attn.q_proj.weight")
    assert torch.equal(sd["model.layers.1.self_attn.q_gate_proj.weight"], q)
    gate, up = sd["model.layers.1.mlp.experts.gate_up_proj"][5].chunk(2)
    assert torch.equal(gate, stored("model.layers.1.mlp.experts.5.gate_proj.weight"))
    assert torch.equal(up, stored("model.layers.1.mlp.experts.5.up_proj.weight"))
    assert on_grid(q, "bfp8") and not torch.equal(
        q, state["model.layers.1.self_attn.q_proj.weight"].float()
    )
    ids = torch.tensor([[1, 5, 9, 33, 70, 101, 200, 3]])
    with torch.no_grad():
        logits = m(input_ids=ids).logits
    assert torch.isfinite(logits).all()


def test_minicpm5_refuses_quantized_router(setup, tmp_path):
    base, data, _ = setup
    src = tmp_path / "minicpm5"
    src.mkdir()
    tiny_minicpm5(src)
    with pytest.raises(ValueError, match="router"):
        run(
            base,
            data,
            {"minicpm5_moe": src},
            "minicpm5_moe",
            "all=bfp8,router=bfp8",
            tmp_path / "o",
        )
