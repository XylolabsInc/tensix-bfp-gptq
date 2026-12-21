# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

import copy
import hashlib
import json
import math
import time

import pytest

from tensix_bfp.zimage_baseline import (
    SEEDS,
    Window,
    WorkLeft,
    main,
    make_report,
    measure,
    metric_verdict,
    read_json,
)
from tensix_bfp.zimage_quality import case_path
from tensix_bfp.zimage_reference import Prompt


@pytest.mark.parametrize("percentile", ("median", "fifth_percentile"))
def test_pcc_allowance_is_on_loss(percentile):
    metric = f"{percentile}_final_latent_pcc"
    assert metric_verdict(metric, 0.86, 0.9)["passed"]
    assert not metric_verdict(metric, 0.84, 0.9)["passed"]
    assert metric_verdict(metric, 1 + 1e-15, 1)["converted"] == 0


def test_psnr_allowance_is_on_the_error_ratio():
    metric = "median_rgb_psnr_db"
    limit_db = 30 - 10 * math.log10(1.5)
    passed = metric_verdict(metric, limit_db + 0.01, 30)
    assert passed["passed"] and passed["error_ratio_to_q4_k_m"] < 1.5
    assert not metric_verdict(metric, limit_db - 0.01, 30)["passed"]
    assert metric_verdict(metric, math.inf, math.inf)["passed"]
    assert not metric_verdict(metric, 70, math.inf)["passed"]


def test_clip_negative_q4_gap_is_clamped_before_allowance():
    metric = "mean_clip_gap"
    verdict = metric_verdict(metric, 0.003, -0.01, -0.003)
    assert verdict["passed"]
    assert verdict["q4_k_m_allowance"] == 0
    assert verdict["maximum"] == 0.003
    assert not metric_verdict(metric, 0.0031, -0.01, -0.003)["passed"]
    assert metric_verdict(metric, -0.009, -0.01, 0)["passed"]
    assert not metric_verdict(metric, 0.001, 0, 0)["passed"]


def test_clip_noise_floor_can_exceed_positive_q4_allowance():
    metric = "mean_clip_gap"
    verdict = metric_verdict(metric, 0.019, 0.01, -0.02)
    assert verdict["passed"]
    assert verdict["q4_k_m_allowance"] == 0.015
    assert verdict["noise_floor_magnitude"] == verdict["maximum"] == 0.02
    assert not metric_verdict(metric, 0.021, 0.01, -0.02)["passed"]
    assert not metric_verdict(metric, 0.016, 0.01, 0.001)["passed"]
    with pytest.raises(ValueError, match="noise floor"):
        metric_verdict(metric, 0, 0)


@pytest.fixture
def saved_scores():
    sizes = (256, 1024)
    cases = [
        {
            "prompt_id": f"p{prompt}",
            "prompt": f"Prompt {prompt}",
            "size": size,
            "seed": seed,
            "latent_pcc": 0.9,
            "rgb_psnr_db": 30,
            "clip_gap": 0.01,
        }
        for size in sizes
        for seed in SEEDS
        for prompt in range(3)
    ]
    noise = [{**row, "latent_pcc": 0.99, "rgb_psnr_db": 50, "clip_gap": -0.002} for row in cases]
    variant = [{**row, "latent_pcc": 0.96, "rgb_psnr_db": 32, "clip_gap": 0.005} for row in cases]
    run = {"sizes": list(sizes), "seeds": list(SEEDS), "case_count": len(cases)}
    return (
        run,
        {"noise_floor": noise, "q4_k_m": cases},
        {
            "bfp8": copy.deepcopy(variant),
            "mixed": copy.deepcopy(variant),
        },
        sizes,
    )


@pytest.mark.parametrize(
    ("field", "value", "affected_prompts", "metric"),
    (
        ("clip_gap", 0.021, ("p0", "p1", "p2"), "mean_clip_gap"),
        ("latent_pcc", 0.8, ("p0",), "fifth_percentile_final_latent_pcc"),
        ("latent_pcc", 0.8, ("p0", "p1", "p2"), "median_final_latent_pcc"),
        ("rgb_psnr_db", 27, ("p0", "p1", "p2"), "median_rgb_psnr_db"),
    ),
)
def test_each_size_seed_checks_all_metrics(saved_scores, field, value, affected_prompts, metric):
    run, baselines, variants, sizes = saved_scores
    for row in variants["mixed"]:
        if row["size"] == 256 and row["seed"] == 42 and row["prompt_id"] in affected_prompts:
            row[field] = value
    report = make_report(run, baselines, variants, sizes)
    mixed = report["variants"]["mixed"]
    assert report["variants"]["bfp8"]["passed"]
    assert not report["q4_k_m_gate"]["passed"] and not mixed["passed"]
    assert not mixed["sizes"]["256"]["passed"]
    assert not mixed["sizes"]["256"]["seeds"]["42"]["q4_k_m_gate"][metric]["passed"]
    assert mixed["sizes"]["256"]["seeds"]["0"]["passed"]
    assert mixed["sizes"]["1024"]["passed"]
    if metric in ("mean_clip_gap", "fifth_percentile_final_latent_pcc"):
        assert mixed["overall"]["passed"]
        assert mixed["sizes"]["256"]["aggregate_passed"]


def test_each_group_uses_its_own_noise_floor(saved_scores):
    run, baselines, variants, sizes = saved_scores
    for row in baselines["noise_floor"]:
        if row["size"] == 256 and row["seed"] == 42:
            row["clip_gap"] = -0.023
    for row in variants["mixed"]:
        if row["size"] == 256 and row["seed"] == 42:
            row["clip_gap"] = 0.021
    report = make_report(run, baselines, variants, sizes)
    verdict = report["variants"]["mixed"]["sizes"]["256"]["seeds"]["42"]["q4_k_m_gate"][
        "mean_clip_gap"
    ]
    assert verdict["passed"] and verdict["maximum"] == pytest.approx(0.023)
    assert report["variants"]["mixed"]["passed"]


def test_rejects_incomplete_or_unpaired_cases(saved_scores):
    run, baselines, variants, sizes = saved_scores
    variants["mixed"].pop()
    with pytest.raises(ValueError, match="case count"):
        make_report(run, baselines, variants, sizes)
    variants["mixed"] = copy.deepcopy(variants["bfp8"])
    del variants["mixed"][0]["clip_gap"]
    with pytest.raises(ValueError, match="paired cases or CLIP subsets"):
        make_report(run, baselines, variants, sizes)


def test_recompute_uses_saved_cases_without_overwriting_source(saved_scores, tmp_path):
    run, baselines, variants, _ = saved_scores
    source, output = tmp_path / "baseline-report.json", tmp_path / "baseline-report-v2.json"
    source.write_text(
        json.dumps(
            {
                "run": run,
                "comparisons": {name: {"cases": rows} for name, rows in baselines.items()},
                "variants": {name: {"cases": rows} for name, rows in variants.items()},
            }
        )
    )
    original = source.read_bytes()
    assert main(["--recompute-report", str(source), "--report-output", str(output)]) == 0
    assert source.read_bytes() == original
    report = read_json(output)
    assert report["schema"] == 2 and report["q4_k_m_gate"]["passed"]
    assert (
        report["q4_k_m_gate"]["recomputed_from"]["report_sha256"]
        == hashlib.sha256(original).hexdigest()
    )
    assert report["comparisons"]["q4_k_m"]["cases"] == baselines["q4_k_m"]
    assert report["variants"]["mixed"]["cases"] == variants["mixed"]
    with pytest.raises(ValueError, match="must not overwrite"):
        main(["--recompute-report", str(source), "--report-output", str(source)])


def test_resume_reuses_only_committed_cells(tmp_path, monkeypatch):
    suite, out = tmp_path / "suite", tmp_path / "out"
    out.mkdir()
    cases = [(Prompt(f"p{i}", "en", "short", f"Prompt {i}"), 256, 0) for i in (1, 2)]
    saved = [case_path(suite / "quality", "reference", *case) for case in cases]
    saved[0].parent.mkdir(parents=True)
    for path in saved:
        path.touch()

    now = time.time()
    epoch = int(now) + 3600
    monkeypatch.setenv("FILLER_KILL_EPOCH", str(epoch))
    first = out / "q4_k_m/256-0-p1.json"
    second = out / "q4_k_m/256-0-p2.json"
    clock = time.time
    monkeypatch.setattr(time, "time", lambda: epoch - 600 if first.exists() else now)
    seen = []

    def score(case, _saved):
        seen.append(case[0].id)
        return {"prompt_id": case[0].id}

    with pytest.raises(WorkLeft, match="cutoff"), Window() as window:
        measure(out, cases, "q4_k_m", suite, window, lambda _: score)
    assert seen == ["p1"] and first.is_file() and not second.exists()
    second.with_suffix(".pending").write_text("interrupted write")

    monkeypatch.setattr(time, "time", clock)
    with Window() as window:
        rows = measure(out, cases, "q4_k_m", suite, window, lambda _: score)
    assert [r["prompt_id"] for r in rows] == seen == ["p1", "p2"]
    assert read_json(second)["metrics"] == rows[1]
    assert not second.with_suffix(".pending").exists()

    saved[0].write_bytes(b"replaced")
    with pytest.raises(ValueError, match="changed after scoring"), Window() as window:
        measure(out, cases, "q4_k_m", suite, window, lambda _: score)
