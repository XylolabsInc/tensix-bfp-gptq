# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Xylolabs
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

from tensix_bfp import answers, packed, rldx
from tensix_bfp import chronos3 as C
from tensix_bfp import export as E
from tensix_bfp.bfp import on_grid

ROOT = Path(__file__).resolve().parents[1]
WORDS = [f"w{i}" for i in range(200)]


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
