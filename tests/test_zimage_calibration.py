# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors import safe_open

from tensix_bfp import zimage_calibration, zimage_quality
from tensix_bfp.zimage_calibration import Site
from tensix_bfp.zimage_quality import case_path, pcc, psnr, score_cases, summarize
from tensix_bfp.zimage_reference import STEPS, Prompt, atomic_json

CONFIG = Path(__file__).resolve().parents[1] / "configs/z-image-turbo.toml"


@pytest.mark.parametrize("factors", [False, True])
def test_resumed_gram_preserves_rows_and_sum(tmp_path, factors):
    g = torch.Generator().manual_seed(77)
    first, second = [torch.randn((n, 65), generator=g).bfloat16() for n in (5, 9)]
    path = tmp_path / "site.safetensors"
    state = Site(65, factors, "cpu")
    state.add(first)
    state.save(path, "capture", 1)
    restored = Site.open(path, "capture", "cpu", for_update=True)
    assert (restored.rows, restored.calls, restored.progress) == (5, 1, 1)
    restored.add(second)
    restored.save(path, "capture", 2)
    final = Site.open(path, "capture", "cpu", for_update=False)
    expected = first.float().T @ first.float() + second.float().T @ second.float()
    torch.testing.assert_close(final.gram, expected)
    uninterrupted = Site(65, factors=False, device="cpu")
    uninterrupted.add(first)
    uninterrupted.add(second)
    if factors:
        torch.testing.assert_close(final.gram, uninterrupted.gram, rtol=0, atol=0)
    else:
        # The fp32_lower encoding stores the lower triangle and mirrors it on reload, while BLAS
        # addmm_ can differ by 1 ULP between symmetric off-diagonal entries on some CPU kernels.
        torch.testing.assert_close(final.gram.tril(), uninterrupted.gram.tril(), rtol=0, atol=0)
        torch.testing.assert_close(final.gram, final.gram.T, rtol=0, atol=0)
    assert (final.rows, final.calls, final.progress) == (14, 2, 2)


def test_quality_metrics_keep_bad_tail_and_clip_gap_direction():
    a = torch.arange(4).float()
    assert pcc(a, a * 2 + 1) == pytest.approx(1.0)
    assert psnr(torch.ones(4), torch.zeros(4)) == 0
    rows = [
        {"latent_pcc": 0.99, "rgb_psnr_db": 45.0, "clip_gap": -0.03},
        {"latent_pcc": 0.90, "rgb_psnr_db": 20.0, "clip_gap": 0.02},
    ]
    summary = summarize(rows)
    assert summary["fifth_percentile_final_latent_pcc"] == pytest.approx(0.9045)
    assert summary["mean_clip_gap"] == pytest.approx(-0.005)
    assert not summary["passed"]
    assert summary["tails"]["latent_pcc"][0] == rows[1]
    assert summary["failed_prompts"][0]["below_threshold"] == [
        "latent_pcc",
        "rgb_psnr_db",
        "clip_gap",
    ]


def test_quality_reports_failed_reference_and_missing_candidate(tmp_path):
    prompt = Prompt("held_out-001", "en", "short", "A pink cup.")
    target = case_path(tmp_path, "reference", prompt, 256, 0)
    target.parent.mkdir()
    atomic_json(target.with_suffix(".error.json"), {"error": "nonfinite final latent"})
    rows = score_cases(tmp_path, [(prompt, 256, 0)], "mixed", None)
    assert rows[0]["error"] == {
        "reference": "nonfinite final latent",
        "mixed": "missing paired BF16 reference",
    }


def test_quality_invalidates_candidate_when_reference_noise_changes(tmp_path, monkeypatch):
    prompt = Prompt("held_out-001", "zh", "short", "一只杯子。")
    cases = [(prompt, 32, 0)]
    noise = torch.arange(256, dtype=torch.float32).reshape(1, 16, 4, 4)
    pipeline_inputs = []

    def run(pipe, device, size, latent, **kwargs):
        pipeline_inputs.append(latent.clone())
        return latent + 1, torch.zeros((1, size, size, 3)), [1, 0], 0.0

    monkeypatch.setattr(zimage_quality, "initial_latent", lambda *_: noise)
    monkeypatch.setattr(zimage_quality, "run_pipeline", run)
    for variant in ("reference", "mixed"):
        zimage_quality.generate_cases(None, tmp_path, cases, variant, "cpu")
    zimage_quality.generate_cases(None, tmp_path, cases, "mixed", "cpu")
    assert len(pipeline_inputs) == 2

    noise = noise + 1
    case_path(tmp_path, "reference", *cases[0]).unlink()
    zimage_quality.generate_cases(None, tmp_path, cases, "reference", "cpu")
    stale = score_cases(tmp_path, cases, "mixed", None)[0]
    assert "initial latent differs" in stale["error"]["mixed"]
    zimage_quality.generate_cases(None, tmp_path, cases, "mixed", "cpu")
    assert len(pipeline_inputs) == 4
    assert torch.equal(pipeline_inputs[-1], noise)
    assert score_cases(tmp_path, cases, "mixed", None)[0]["latent_pcc"] == pytest.approx(1.0)


def test_quality_report_labels_pytorch_check_and_binds_runtime(tmp_path, monkeypatch):
    args = SimpleNamespace(
        config=CONFIG,
        device="cpu",
        threads=1,
        dry_run=False,
        model=tmp_path / "model",
        control=tmp_path / "bfp8",
        mixed=tmp_path / "mixed",
        clip=tmp_path / "clip",
        out=tmp_path / "quality",
    )
    for path in (args.control, args.mixed):
        path.mkdir()
        for file in ("config.json", "manifest.json"):
            (path / file).write_text("{}")
    args.clip.mkdir()
    (args.clip / "model.safetensors").write_bytes(b"clip")
    monkeypatch.setattr(zimage_quality, "CLIP_WEIGHTS_SHA256", hashlib.sha256(b"clip").hexdigest())
    monkeypatch.setattr(zimage_quality, "CLIP_ASSETS", {})
    monkeypatch.setattr(zimage_quality, "source_receipt", lambda *_: {"files": {}})
    monkeypatch.setattr(zimage_quality, "check_versions", lambda: {})
    monkeypatch.setattr(zimage_quality, "configure_runtime", lambda *_: None)
    monkeypatch.setattr(zimage_quality, "check_bundle", lambda *_: None)
    pipe = SimpleNamespace(tokenizer=None)
    monkeypatch.setattr(zimage_quality, "load_reference", lambda *a, **kw: pipe)
    monkeypatch.setattr(zimage_quality, "load_bundle", lambda *_: pipe)
    monkeypatch.setattr(zimage_quality, "validate_tokens", lambda *_: {})
    monkeypatch.setattr(zimage_quality, "generate_cases", lambda *_: None)
    monkeypatch.setattr(zimage_quality, "ClipScorer", lambda *_: None)

    def score(output, cases, variant, clip):
        return [
            {"size": size, "latent_pcc": 1.0, "rgb_psnr_db": 25.0, "clip_gap": 0.0}
            for _, size, _ in cases
        ]

    monkeypatch.setattr(zimage_quality, "score_cases", score)
    assert zimage_quality.evaluate(args) == 0
    report = json.loads((args.out / "report.json").read_bytes())
    assert report["check"] == "pytorch_quantization"
    assert report["quantization_passed"] is True and report["native_runner_required"] is True
    assert "release_passed" not in report
    assert set(report["run"]["bundles"]["mixed"]) == {"config.json", "manifest.json"}

    monkeypatch.setattr(torch.backends.cpu, "get_cpu_capability", lambda: "test backend")
    with pytest.raises(ValueError, match="quality inputs differ"):
        zimage_quality.evaluate(args)


def test_full_profile_captures_long_caption_and_large_image_grams(tmp_path, monkeypatch):
    positions = 489
    prompt = Prompt("calibration-001", "en", "near_limit", "A long caption.")
    plans = {
        "text_encoder": {"text_encoder.model.layers.0.in": ["model.proj"]},
        "transformer": {
            f"transformer.{block}.0.in": [block]
            for block in ("layers", "noise_refiner", "context_refiner")
        },
    }
    model = tmp_path / "model"
    for component in plans:
        (model / component).mkdir(parents=True)
        (model / component / "config.json").write_text("{}")

    class Caption(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Identity()
            self.proj.in_features = 2

        def forward(self, rows, *, attention_mask):
            return self.proj(rows)

    text = Caption()
    dit = torch.nn.Module()
    for module in plans["transformer"].values():
        proj = torch.nn.Identity()
        proj.in_features = 2
        dit.add_module(module[0], proj)

    def encode(prompt, **kwargs):
        rows = torch.ones((1, positions, 2), dtype=torch.bfloat16)
        return text(rows, attention_mask=torch.ones((1, positions), dtype=torch.bool))

    sizes_seen = []

    def run(pipe, device, size, latent, **kwargs):
        assert latent.shape == (1, 16, size // 8, size // 8)
        assert kwargs["embeds"].shape == (1, positions, 2)
        assert kwargs["terminal_forward"] is False
        sizes_seen.append(size)
        image, caption = (size // 16) ** 2, 512
        for _ in range(STEPS - 1):
            for name, rows in (
                ("layers", image + caption),
                ("noise_refiner", image),
                ("context_refiner", caption),
            ):
                dit.get_submodule(name)(torch.ones((rows, 2), dtype=torch.bfloat16))
        return None, None, None, 0.0

    pipe = SimpleNamespace(
        tokenizer=None, text_encoder=text, transformer=dit, _encode_prompt=encode
    )
    specs = {"calibration": {"sha256": "calibration", "seeds": [1729, 314159]}}
    monkeypatch.setattr(
        zimage_calibration, "load_prompt_sets", lambda *_: (specs, {"calibration": [prompt]})
    )
    monkeypatch.setattr(zimage_calibration, "load_reference", lambda *a, **kw: pipe)
    monkeypatch.setattr(zimage_calibration, "validate_tokens", lambda *_: {prompt.id: positions})
    monkeypatch.setattr(
        zimage_calibration, "projection_sites", lambda component, *_: plans[component]
    )
    monkeypatch.setattr(zimage_calibration, "run_pipeline", run)
    monkeypatch.setattr(zimage_calibration, "source_receipt", lambda *_: {})
    monkeypatch.setattr(zimage_calibration, "check_versions", lambda: {})
    monkeypatch.setattr(zimage_calibration, "configure_runtime", lambda *_: None)

    output = tmp_path / "capture"
    zimage_calibration.calibrate(CONFIG, model, output, "cpu", 1, 1, False)
    assert sizes_seen == [256, 256, 1024, 1024]
    with safe_open(output / "text_encoder.model.layers.0.in.safetensors", framework="pt") as f:
        assert f.metadata()["encoding"] == "fp32_lower"
        torch.testing.assert_close(f.get_tensor("lower"), torch.full((3,), float(positions)))
    complete = zimage_calibration.CompletedHessians(output)
    site = complete.done["sites"]["transformer.layers.0.in"]
    assert site["calls"] == 2 * 2 * (STEPS - 1)
    assert site["rows"] == 2 * (STEPS - 1) * (256 + 4096 + 2 * 512)

    monkeypatch.setattr(torch.backends.cpu, "get_cpu_capability", lambda: "test backend")
    with pytest.raises(ValueError, match="different source, prompts, runtime or sampling settings"):
        zimage_calibration.calibrate(CONFIG, model, output, "cpu", 1, 1, False)
