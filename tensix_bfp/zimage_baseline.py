# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Measure the paired Diffusers baselines and apply the Q4_K_M gate to the frozen Z-Image suite."""

import argparse
import fcntl
import hashlib
import json
import math
import os
import signal
import time
from importlib.metadata import version
from pathlib import Path

GGUF = {
    "repo": "jayn7/Z-Image-Turbo-GGUF",
    "revision": "6e2dff8e3abd78051c1211fb5833a03818a2f3cc",
    "file": "z_image_turbo-Q4_K_M.gguf",
    "bytes": 4_981_532_736,
    "sha256": "745ec270db042409fde084d6b5cfccabf214a7fe5a494edf994a391125656afd",
    "license": "Apache-2.0",
    "credit": "jayn7 (GGUF quantization), Tongyi-MAI (original Z-Image-Turbo)",
    "base_model": "Tongyi-MAI/Z-Image-Turbo",
    "url": (
        "https://huggingface.co/jayn7/Z-Image-Turbo-GGUF/blob/"
        "6e2dff8e3abd78051c1211fb5833a03818a2f3cc/z_image_turbo-Q4_K_M.gguf"
    ),
}
SUITE_SHA256 = "d7737be3452f8fb3d504f09434feb8cc283217e0cd499abf6e3bad41735d4d6d"
COMPARISONS = {
    "noise_floor": {"reference": "Diffusers FP32", "candidate": "saved Diffusers BF16"},
    "q4_k_m": {"reference": "saved Diffusers BF16", "candidate": "Diffusers GGUF BF16 compute"},
}
VARIANTS = ("bfp8", "mixed")
SEEDS = (0, 42, 4294967295)
METRICS = {
    "median_final_latent_pcc": "max(0, 1 - median PCC)",
    "fifth_percentile_final_latent_pcc": "max(0, 1 - fifth-percentile PCC)",
    "median_rgb_psnr_db": "10 ** (-median PSNR / 10), normalized RGB squared error",
    "mean_clip_gap": "mean(reference cosine - candidate cosine) on short English prompts",
}
ALLOWANCE = 1.5


class WorkLeft(BaseException):
    """The filler can resume from the committed cells."""


class Window:
    def __init__(self):
        self.cutoff = int(os.environ["FILLER_KILL_EPOCH"]) - 600

    def check(self, reserve=1):
        remaining = self.cutoff - time.time()
        if remaining <= reserve:
            raise WorkLeft("filler cutoff")
        return remaining

    def __enter__(self):
        remaining = self.check()
        self.handlers = {
            sig: signal.signal(sig, self.stop) for sig in (signal.SIGTERM, signal.SIGALRM)
        }
        signal.setitimer(signal.ITIMER_REAL, remaining - 1)
        return self

    def __exit__(self, *_):
        signal.setitimer(signal.ITIMER_REAL, 0)
        for sig, handler in self.handlers.items():
            signal.signal(sig, handler)

    @staticmethod
    def stop(signum, _frame):
        raise WorkLeft("SIGTERM" if signum == signal.SIGTERM else "filler cutoff")


def identity(path):
    stat = path.stat()
    return [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]


def read_json(path):
    return json.loads(path.read_bytes())


def load_suite(path, config):
    from . import zimage_reference as ref
    from .zimage_quality import CLIP_ASSETS

    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SUITE_SHA256:
        raise ValueError("the completed suite report differs from the pinned report")
    report = json.loads(raw)
    run = report["run"]
    specs, prompts = ref.load_prompt_sets(config)
    plan = {
        "profile": "full",
        "prompt_sha256": specs["held_out"]["sha256"],
        "seeds": list(SEEDS),
        "sizes": list(ref.SIZES),
        "steps": ref.STEPS,
    }
    if (
        not report["scored_every_cell"]
        or any(run[key] != value for key, value in plan.items())
        or tuple(specs["held_out"]["seeds"]) != SEEDS
        or (run["source"]["model_id"], run["source"]["revision"]) != (ref.MODEL_ID, ref.REVISION)
        or {name: f["sha256"] for name, f in run["source"]["files"].items()} != ref.SOURCE_FILES
        or (run["clip"]["id"], run["clip"]["revision"]) != (ref.CLIP_ID, ref.CLIP_REVISION)
        or set(run["clip"]["files"]) != {"model.safetensors", *CLIP_ASSETS}
        or run["clip"]["files"]["model.safetensors"]["sha256"] != ref.CLIP_WEIGHTS_SHA256
    ):
        raise ValueError("the suite report does not match the frozen reference and evaluator")

    cases = [
        (prompt, size, seed)
        for size in ref.SIZES
        for prompt in prompts["held_out"]
        for seed in SEEDS
    ]
    variant_rows = {}
    for variant in VARIANTS:
        rows = report["variants"][variant]["cases"]
        expected = [(p.id, p.prompt, size, seed) for p, size, seed in cases]
        actual = [(r["prompt_id"], r["prompt"], r["size"], r["seed"]) for r in rows]
        if expected != actual or any("error" in row for row in rows):
            raise ValueError(f"{variant}: the suite report does not cover the frozen cases")
        if any(
            ("clip_gap" in r) != (p.language == "en" and p.length == "short")
            for r, (p, _, _) in zip(rows, cases, strict=True)
        ):
            raise ValueError(f"{variant}: the suite CLIP subset differs")
        variant_rows[variant] = rows
    return cases, variant_rows, run, report["source_commit"]


def verify_assets(args, suite, window):
    from .zimage_reference import atomic_json

    path = args.out / "verified-assets.json"
    verified = read_json(path) if path.is_file() else {}
    files = {
        **{args.model / name: record for name, record in suite["source"]["files"].items()},
        **{args.clip / name: record for name, record in suite["clip"]["files"].items()},
        args.gguf: {field: GGUF[field] for field in ("bytes", "sha256")},
    }
    for file, expected in files.items():
        window.check()
        before = identity(file)
        record = {"identity": before, **expected}
        if verified.get(str(file)) == record:
            continue
        digest = hashlib.sha256()
        with file.open("rb") as f:
            while chunk := f.read(16 << 20):
                window.check()
                digest.update(chunk)
        if before != identity(file) or (before[2], digest.hexdigest()) != (
            expected["bytes"],
            expected["sha256"],
        ):
            raise ValueError(f"{file}: file identity, size or SHA-256 differs")
        verified[str(file)] = record
        atomic_json(path, verified)


def load_pipeline(model, gguf, comparison, device):
    import torch
    from diffusers import GGUFQuantizationConfig, ZImagePipeline, ZImageTransformer2DModel

    dtype = torch.float32 if comparison == "noise_floor" else torch.bfloat16
    kwargs = {}
    if comparison == "q4_k_m":
        from diffusers.quantizers.gguf.utils import GGUFLinear

        transformer = ZImageTransformer2DModel.from_single_file(
            str(gguf),
            config=str(model),
            subfolder="transformer",
            torch_dtype=dtype,
            quantization_config=GGUFQuantizationConfig(compute_dtype=dtype),
            local_files_only=True,
        )
        if not any(isinstance(layer, GGUFLinear) for layer in transformer.modules()):
            raise ValueError("Diffusers did not attach any GGUF linear layers")
        kwargs["transformer"] = transformer
    pipe = ZImagePipeline.from_pretrained(
        model,
        torch_dtype=dtype,
        local_files_only=True,
        use_safetensors=True,
        low_cpu_mem_usage=True,
        **kwargs,
    ).to(device)
    pipe.set_progress_bar_config(disable=True)
    for component in (pipe.text_encoder, pipe.transformer, pipe.vae):
        component.eval()
        if any(p.is_floating_point() and p.dtype != dtype for p in component.parameters()):
            raise ValueError(f"{type(component).__name__}: unexpected floating-point weights")
    return pipe


def score_cell(case, saved, comparison, render, clip):
    import torch
    from safetensors import safe_open

    from .zimage_quality import initial_latent_sha256, pcc, psnr

    prompt, size, seed = case
    with safe_open(saved, framework="pt") as f:
        noise = f.get_tensor("initial_latent")
        bf16 = f.get_tensor("final_latent"), f.get_tensor("rgb")
        saved_sigmas = json.loads(f.metadata()["sigmas"])
    noise_sha = initial_latent_sha256(noise, size)
    latent, rgb, sigmas, seconds = render(case, noise)
    if saved_sigmas != sigmas:
        raise ValueError(f"{saved}: saved and current schedules differ")
    generated = latent, rgb
    for x, image in (bf16, generated):
        if (
            x.shape != noise.shape
            or x.dtype != torch.float32
            or image.shape != (1, size, size, 3)
            or image.dtype != torch.float32
            or not (torch.isfinite(x).all() and torch.isfinite(image).all())
            or not ((image >= 0).all() and (image <= 1).all())
        ):
            raise FloatingPointError(f"{saved}: invalid final latent or RGB")
    ref, cand = (generated, bf16) if comparison == "noise_floor" else (bf16, generated)
    row = {
        "prompt_id": prompt.id,
        "prompt": prompt.prompt,
        "size": size,
        "seed": seed,
        "initial_latent_sha256": noise_sha,
        "diffusers_seconds": seconds,
        "latent_pcc": pcc(ref[0], cand[0]),
        "rgb_psnr_db": psnr(ref[1], cand[1]),
    }
    if prompt.language == "en" and prompt.length == "short":
        ref_cos, cand_cos = clip.pair(prompt.prompt, ref[1], cand[1])
        row.update(
            reference_clip_cosine=ref_cos,
            candidate_clip_cosine=cand_cos,
            clip_gap=ref_cos - cand_cos,
        )
    return row


def measure(output, cases, comparison, suite, window, make_scorer):
    from .zimage_quality import case_path, json_metrics
    from .zimage_reference import atomic_json

    receipts = output / comparison
    receipts.mkdir(exist_ok=True)
    score = None
    rows = []
    reused = 0
    for case in cases:
        window.check()
        saved = case_path(suite / "quality", "reference", *case)
        before = identity(saved)
        dest = receipts / saved.with_suffix(".json").name
        if dest.is_file():
            cell = read_json(dest)
            if cell["reference_identity"] != before:
                raise ValueError(f"{saved}: BF16 reference changed after scoring")
            reused += 1
        else:
            if score is None:
                window.check(210 if comparison == "noise_floor" else 150)
                score = make_scorer(comparison)
            window.check(60 if case[1] == 1024 else 25)
            row = json_metrics(score(case, saved))
            if before != identity(saved):
                raise ValueError(f"{saved}: BF16 reference changed during scoring")
            cell = {"reference_identity": before, "metrics": row}
            atomic_json(dest, cell)
        rows.append(cell["metrics"])
    print(f"{comparison}: scored {len(rows) - reused}, reused {reused}", flush=True)
    return rows


def summarize_group(rows, label):
    from .zimage_quality import summarize as suite_summary

    converted = []
    for row in rows:
        if "error" in row:
            raise ValueError(f"{label}: incomplete metric coverage")
        # The suite represents +inf PSNR as "infinity" in JSON.
        psnr = float(row["rgb_psnr_db"])
        if (
            not math.isfinite(row["latent_pcc"])
            or not (math.isfinite(psnr) or psnr == math.inf)
            or ("clip_gap" in row and not math.isfinite(row["clip_gap"]))
        ):
            raise ValueError(f"{label}: invalid metric")
        converted.append({**row, "rgb_psnr_db": psnr})
    scores = suite_summary(converted)
    if not scores["clip_count"] or scores["scored"] != len(converted):
        raise ValueError(f"{label}: incomplete metric coverage")
    keys = ("case_count", "scored", "clip_count", *METRICS)
    return {key: scores[key] for key in keys}


def summarize(rows, sizes):
    def seeds_for(group, label):
        return {
            str(seed): summarize_group(
                [row for row in group if row["seed"] == seed], f"{label}, seed {seed}"
            )
            for seed in SEEDS
        }

    size_groups = {}
    for size in sizes:
        group = [row for row in rows if row["size"] == size]
        size_groups[str(size)] = {
            **summarize_group(group, f"size {size}"),
            "seeds": seeds_for(group, f"size {size}"),
        }
    return {
        "overall": summarize_group(rows, "overall"),
        "seeds": seeds_for(rows, "all sizes"),
        "sizes": size_groups,
    }


def metric_verdict(metric, value, rival, noise_floor=None):
    if metric.endswith("_pcc"):
        loss, baseline = max(0.0, 1 - value), max(0.0, 1 - rival)
    elif metric == "median_rgb_psnr_db":
        loss, baseline = 10 ** (-value / 10), 10 ** (-rival / 10)
    elif metric == "mean_clip_gap":
        if noise_floor is None:
            raise ValueError("the CLIP comparison requires the measured noise floor")
        loss, baseline = value, rival
    else:
        raise ValueError(f"unknown metric: {metric}")
    limit = (
        max(ALLOWANCE * max(0.0, baseline), abs(noise_floor))
        if metric == "mean_clip_gap"
        else ALLOWANCE * baseline
    )
    verdict = {
        "value": value,
        "q4_k_m_value": rival,
        "converted": loss,
        "q4_k_m_converted": baseline,
        "maximum": limit,
        "passed": loss <= limit,
    }
    if metric == "median_rgb_psnr_db":
        verdict["error_ratio_to_q4_k_m"] = (
            loss / baseline if baseline else (math.inf if loss else 1.0)
        )
    elif metric == "mean_clip_gap":
        verdict["noise_floor_value"] = noise_floor
        verdict["noise_floor_magnitude"] = abs(noise_floor)
        verdict["q4_k_m_allowance"] = ALLOWANCE * max(0.0, baseline)
    return verdict


def validate_cases(run, baselines, variants, sizes):
    if set(baselines) != set(COMPARISONS) or set(variants) != set(VARIANTS):
        raise ValueError("the report must include both baselines and both variants")
    if len(set(sizes)) != len(sizes) or not sizes:
        raise ValueError("the requested sizes are invalid")
    if "sizes" in run and list(sizes) != run["sizes"]:
        raise ValueError("the report sizes differ from the requested sizes")
    if "seeds" in run and list(SEEDS) != run["seeds"]:
        raise ValueError("the report seeds differ from the frozen seeds")

    expected = None
    for name, rows in (*baselines.items(), *variants.items()):
        cases = {}
        for row in rows:
            key = tuple(row[field] for field in ("prompt_id", "prompt", "size", "seed"))
            if key in cases:
                raise ValueError(f"{name}: duplicate case {key}")
            cases[key] = "clip_gap" in row
        if {key[2] for key in cases} != set(sizes) or {key[3] for key in cases} != set(SEEDS):
            raise ValueError(f"{name}: incomplete size or seed coverage")
        if "case_count" in run and len(cases) != run["case_count"]:
            raise ValueError(f"{name}: case count differs from the run")
        if expected is None:
            expected = cases
        elif cases != expected:
            raise ValueError(f"{name}: paired cases or CLIP subsets differ")


def make_report(run, baselines, variants, sizes):
    validate_cases(run, baselines, variants, sizes)
    comparisons = {
        name: {**COMPARISONS[name], "cases": rows, **summarize(rows, sizes)}
        for name, rows in baselines.items()
    }
    results = {}
    for name, rows in variants.items():
        summary = summarize(rows, sizes)
        q4 = comparisons["q4_k_m"]
        noise = comparisons["noise_floor"]

        def judge(metrics, rival, floor):
            verdicts = {
                key: metric_verdict(key, metrics[key], rival[key], floor["mean_clip_gap"])
                for key in METRICS
            }
            passed = all(v["passed"] for v in verdicts.values())
            metrics.update(q4_k_m_gate=verdicts, aggregate_passed=passed, passed=passed)

        judge(summary["overall"], q4["overall"], noise["overall"])
        for seed in map(str, SEEDS):
            judge(summary["seeds"][seed], q4["seeds"][seed], noise["seeds"][seed])
        for size, metrics in summary["sizes"].items():
            rival, floor = q4["sizes"][size], noise["sizes"][size]
            judge(metrics, rival, floor)
            for seed in map(str, SEEDS):
                judge(metrics["seeds"][seed], rival["seeds"][seed], floor["seeds"][seed])
            metrics["passed"] = metrics["aggregate_passed"] and all(
                seed["passed"] for seed in metrics["seeds"].values()
            )
        results[name] = {
            "cases": rows,
            **summary,
            "passed": (
                summary["overall"]["passed"]
                and all(s["passed"] for s in summary["seeds"].values())
                and all(s["passed"] for s in summary["sizes"].values())
            ),
        }
    return {
        "schema": 2,
        "run": run,
        "comparisons": comparisons,
        "variants": results,
        "q4_k_m_gate": {
            "allowance": ALLOWANCE,
            "conversions": METRICS,
            "comparison": "PCC loss and normalized RGB error must be <= 1.5 times Q4_K_M.",
            "psnr_error_ratio": "10 ** ((Q4_K_M median PSNR - variant median PSNR) / 10)",
            "clip": (
                "Mean CLIP gap <= max(1.5 * max(Q4_K_M mean gap, 0), "
                "abs(BF16-vs-FP32 mean gap)), within each group."
            ),
            "scope": "Overall, each size, each seed, and each size and seed must pass.",
            "passed": all(v["passed"] for v in results.values()),
        },
    }


def recompute_report(source, output):
    from .zimage_quality import json_metrics
    from .zimage_reference import SIZES, atomic_json

    if source.resolve() == output.resolve() or (
        output.exists() and os.path.samefile(source, output)
    ):
        raise ValueError("the recomputed report must not overwrite its source")
    source_bytes = source.read_bytes()
    report = json.loads(source_bytes)
    baselines = {name: entry["cases"] for name, entry in report["comparisons"].items()}
    variants = {name: entry["cases"] for name, entry in report["variants"].items()}
    updated = make_report(report["run"], baselines, variants, SIZES)
    updated["q4_k_m_gate"]["recomputed_from"] = {
        "report": str(source),
        "report_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "scorer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    atomic_json(output, json_metrics(updated))
    print(f"Saved {output}", flush=True)
    return 0


def setup_cuda():
    import torch

    from .zimage_reference import configure_runtime

    device = "cuda"
    if not os.environ.get("CUDA_VISIBLE_DEVICES") or torch.cuda.device_count() != 1:
        raise RuntimeError("the filler must expose exactly one CUDA device")
    cap = float(os.environ["FILLER_CAP_GB"])
    gib = 1 << 30
    total_gib = torch.cuda.get_device_properties(device).total_memory / gib
    if not math.isfinite(cap) or min(cap, total_gib) <= 6:
        raise ValueError("invalid filler memory cap")
    # Leave room for the CUDA context and allocations outside PyTorch.
    limit = min(cap, total_gib) - 6
    torch.cuda.set_per_process_memory_fraction(limit / total_gib)
    configure_runtime(device, 2)
    print(f"Allocator cap is {limit:g} GiB", flush=True)
    return device


def evaluate(args, window):
    import torch

    from . import zimage_reference as ref
    from .zimage_quality import ClipScorer, case_path, json_metrics

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / ".baseline.lock").open("a") as lock, torch.inference_mode():
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise WorkLeft("another baseline invocation holds the output lock") from None

        cases, variants, suite, suite_commit = load_suite(args.suite / "report.json", args.config)
        software = {**ref.check_versions(), "gguf": version("gguf")}
        if any(software[k] != suite["software"][k] for k in software if k != "gguf"):
            raise ValueError("the baseline environment differs from the suite")
        verify_assets(args, suite, window)

        window.check()
        device = setup_cuda()

        def reference_identity():
            records = []
            for case in cases:
                window.check()
                records.append(identity(case_path(args.suite / "quality", "reference", *case)))
            return ref.run_fingerprint(records)

        run = {
            "source_commit": "c4dde4a3097b9ac134d7cbbaa1bcb2843b401c8a",
            "suite_source_commit": suite_commit,
            "suite_report_sha256": SUITE_SHA256,
            "bf16_reference_identity_sha256": reference_identity(),
            "case_count": len(cases),
            **{
                key: suite[key]
                for key in ("source", "clip", "sizes", "seeds", "steps", "prompt_sha256")
            },
            "gguf": GGUF,
            "software": software,
            "terminal_forward": True,
            "runtime": ref.runtime_receipt(device, "zimage_baseline", "zimage_quality", "packed"),
        }
        receipt = args.out / "run.json"
        if receipt.is_file() and read_json(receipt) != run:
            raise ValueError("baseline settings changed since checkpointing")
        ref.atomic_json(receipt, run)
        clip = None

        def make_scorer(comparison):
            nonlocal clip
            pipe = load_pipeline(args.model, args.gguf, comparison, device)
            if clip is None:
                clip = ClipScorer(args.clip, device)
            print(f"{comparison}: loaded Diffusers pipeline", flush=True)

            def render(case, noise):
                prompt, size, _seed = case
                return ref.run_pipeline(
                    pipe, device, size, noise, prompt=prompt.prompt, rgb=True, terminal_forward=True
                )

            return lambda case, saved: score_cell(case, saved, comparison, render, clip)

        baselines = {}
        for comparison in COMPARISONS:
            baselines[comparison] = measure(
                args.out, cases, comparison, args.suite, window, make_scorer
            )
            if device == "cuda":
                torch.cuda.empty_cache()
        if reference_identity() != run["bf16_reference_identity_sha256"]:
            raise ValueError("the saved BF16 reference cases changed during the run")
        window.check()
        report = args.out / "baseline-report.json"
        ref.atomic_json(report, json_metrics(make_report(run, baselines, variants, ref.SIZES)))
        print(f"Saved {report}", flush=True)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("suite", "config", "model", "clip", "gguf", "out"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--recompute-report", type=Path, help="recompute from saved case scores")
    parser.add_argument("--report-output", type=Path, help="destination for the recomputed report")
    args = parser.parse_args(argv)
    render_args = ("suite", "config", "model", "clip", "gguf", "out")
    if args.recompute_report is not None:
        if args.report_output is None or any(
            getattr(args, name) is not None for name in render_args
        ):
            parser.error("--recompute-report requires --report-output and no rendering arguments")
        return recompute_report(args.recompute_report, args.report_output)
    if args.report_output is not None or any(getattr(args, name) is None for name in render_args):
        parser.error("rendering requires --suite, --config, --model, --clip, --gguf and --out")
    try:
        with Window() as window:
            return evaluate(args, window)
    except WorkLeft as exc:
        print(f"Work remains ({exc}). Exiting 75.", flush=True)
        return 75


if __name__ == "__main__":
    raise SystemExit(main())
