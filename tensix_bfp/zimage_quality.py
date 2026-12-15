# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Check Z-Image-Turbo quantization in PyTorch against the paired Diffusers BF16 reference."""

import argparse
import fcntl
import hashlib
import math
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from . import packed
from .bfp import EXP_OFFSETS
from .zimage import (
    COMPONENTS,
    MANIFEST,
    MODEL_ID,
    QK_TENSORS,
    REVISION,
    RUNNER_LOAD_CHECKS,
    TEXT_LIMIT,
    TensorInfo,
    _file_record,
    _header,
    _read_json,
    _verified_prefix,
    _weight_recipe,
    undo_qk_permutation,
)
from .zimage_reference import (
    CLIP_ID,
    CLIP_REVISION,
    CLIP_WEIGHTS_SHA256,
    SIZES,
    STEPS,
    atomic_json,
    calibration_plan,
    calibration_sampling,
    check_versions,
    configure_runtime,
    initial_latent,
    load_prompt_sets,
    load_reference,
    run_fingerprint,
    run_pipeline,
    runtime_receipt,
    source_receipt,
    validate_seeds,
    validate_tokens,
)

PCC_MEDIAN = 0.98
PCC_FIFTH = 0.95
PSNR_MEDIAN = 24.0
CLIP_GAP = 0.01
# Git blob digests for the processor, tokenizer and config at the pinned evaluator revision.
CLIP_ASSETS = {
    "config.json": "2c19f6666e0e163c7954df66cb901353fcad088e",
    "merges.txt": "76e821f1b6f0a9709293c3b6b51ed90980b3166b",
    "preprocessor_config.json": "5a12a1eb250987a4eee0e3e7d7338c4b22724be1",
    "special_tokens_map.json": "9bfb42aa97dcd61e89f279ccaee988bccb4fabae",
    "tokenizer.json": "580c79c6862f31d1f9bd08dd1a415ba0d0502cd9",
    "tokenizer_config.json": "702bb12920b291cade3706cf215c1604d2255d93",
    "vocab.json": "4297ea6a8d2bae1fea8f48b45e257814dcb11f69",
}


def check_runner_assets(root):
    for file, order in RUNNER_LOAD_CHECKS["qkv_order"].items():
        if _read_json(root / file).get("qkv_order") != order:
            raise ValueError(f"{root / file}: expected qkv_order {order}")
    permutation = RUNNER_LOAD_CHECKS["qk_permutation"]
    layout = root / permutation["declaration"]
    if _read_json(layout).get("qk_order") != permutation["qk_order"]:
        raise ValueError(f"{layout}: expected the per-head Q/K permutation")
    text = _read_json(root / "text_encoder/config.json")
    dit = _read_json(root / "transformer/config.json")
    axes = zip(dit["axes_lens"], dit["axes_dims"], strict=True)
    tables = {
        "text_encoder/rotary.safetensors": {
            name: TensorInfo("F32", (TEXT_LIMIT, text["head_dim"])) for name in ("cos", "sin")
        },
        "transformer/rotary.safetensors": {
            f"axis{i}": TensorInfo("F32", (length, width // 2, 2))
            for i, (length, width) in enumerate(axes)
        },
    }
    for file, expected in tables.items():
        path = root / file
        if not path.is_file():
            raise ValueError(f"{path}: missing required rotary tables")
        with safe_open(path, framework="pt") as weights:
            if _header(weights) != expected:
                raise ValueError(f"{path}: rotary table names, dtypes or shapes differ")


def check_bundle(root, variant, promotions, expected_calibration, source_sha256):
    config = _read_json(root / "config.json")
    source = config.get("source", {})
    if (
        config.get("model_type") != "z_image_turbo"
        or config.get("schema_version") != 1
        or config.get("components") != {name: name for name in COMPONENTS}
        or source.get("model_revision") != REVISION
        or source.get("model_id") != MODEL_ID
        or source.get("files_sha256") != source_sha256
        or config.get("precision_recipe") != variant
        or config.get("promotions", {}) != (promotions if variant == "mixed" else {})
    ):
        raise ValueError(f"{root}: bundle source, variant or promotions differ")
    if variant == "mixed" and (
        expected_calibration is None
        or config.get("calibration", {}).get("plan") != expected_calibration
    ):
        raise ValueError(f"{root}: captured calibration plan differs from the configured split")
    if config.get("runner_load_checks") != RUNNER_LOAD_CHECKS:
        raise ValueError(f"{root}: runner load requirements differ")
    files, components = _verified_prefix(root, config)
    if components != len(COMPONENTS) or files != _read_json(root / MANIFEST)["files"]:
        raise ValueError(f"{root}: the bundle is incomplete")
    check_runner_assets(root)


def read_weights(path, *, native):
    if native:
        yield from packed.iter_bf16(path)
        return
    weight_map = packed.shards(path)
    for shard in sorted(set(weight_map.values())):
        with safe_open(path / shard, framework="pt") as f:
            expected = {name for name, file in weight_map.items() if file == shard}
            if expected != set(f.keys()):
                raise ValueError(f"{shard}: VAE shard index differs from the stored weights")
            for name in f.keys():
                yield name, f.get_tensor(name)


def apply_weights(module, path, device, *, strip="", head_dim=None, native=True):
    from accelerate.utils import set_module_tensor_to_device

    missing = set(module.state_dict())
    for name, weight in read_weights(path, native=native):
        if head_dim is not None and name.split(".", 2)[-1] in QK_TENSORS:
            weight = undo_qk_permutation(weight, head_dim)
        mapped = name.removeprefix(strip)
        if mapped not in missing or weight.dtype != torch.bfloat16:
            raise ValueError(f"{path.name}: unexpected tensor {name} ({weight.dtype})")
        set_module_tensor_to_device(module, mapped, device, weight, dtype=torch.bfloat16)
        missing.remove(mapped)
    if missing:
        raise ValueError(f"{path.name}: missing tensors {sorted(missing)}")
    module.eval()


def load_bundle(root, device, variant, promotions):
    from accelerate import init_empty_weights
    from diffusers import (
        AutoencoderKL,
        FlowMatchEulerDiscreteScheduler,
        ZImagePipeline,
        ZImageTransformer2DModel,
    )
    from transformers import Qwen2Tokenizer, Qwen3Config, Qwen3Model

    from .export import FAMILIES, ZIMAGE_LINEARS

    text_path, dit_path, vae_path = (root / name for name in ("text_encoder", "transformer", "vae"))
    text_config = _read_json(text_path / "config.json")
    dit_config = _read_json(dit_path / "config.json")
    mixed = None
    if variant == "mixed":
        mixed = SimpleNamespace(
            promotions=promotions,
            rounding={
                "method": "gptq_exp",
                "bfp8": "rtn",
                "damp": 0.1,
                "act_order": True,
                "exponent_offsets": list(EXP_OFFSETS),
                "bfp4_source_dtype": "bf16",
            },
        )
    for path, config, projs in (
        (text_path, text_config, FAMILIES["qwen3"].linears),
        (dit_path, dit_config, ZIMAGE_LINEARS),
    ):
        recipe = _weight_recipe(path.name, config, variant, projs, mixed)
        records = packed.read_manifest(path)["tensors"]
        formats = dict(packed.declared_tensors(recipe, packed.shards(path)))
        if (
            _read_json(path / "quant4.json") != recipe
            or formats != {name: rec["format"] for name, rec in records.items()}
            or any(rec["orientation"] != "transposed" for rec in records.values())
        ):
            raise ValueError(f"{path}: projection formats or promotions differ from the recipe")
    tokenizer = Qwen2Tokenizer.from_pretrained(root / "tokenizer", local_files_only=True)
    schedule = _read_json(root / "scheduler" / "scheduler_config.json")
    if schedule.pop("schedule_version") != "fixed-shift-inclusive-zero-v1":
        raise ValueError("unknown bundle scheduler version")
    scheduler = FlowMatchEulerDiscreteScheduler.from_config(schedule)
    with init_empty_weights():
        text = Qwen3Model(Qwen3Config.from_dict(text_config))
        dit = ZImageTransformer2DModel.from_config(dit_config)
        vae = AutoencoderKL.from_config(_read_json(vae_path / "config.json"))
        vae.encoder = None
    apply_weights(text, text_path, device, strip="model.")
    apply_weights(dit, dit_path, device, head_dim=dit_config["dim"] // dit_config["n_heads"])
    apply_weights(vae, vae_path, device, native=False)
    pipe = ZImagePipeline(scheduler, vae, text, tokenizer, dit).to(device)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def pcc(a, b):
    x, y = a.flatten().double(), b.flatten().double()
    x, y = x - x.mean(), y - y.mean()
    denom = torch.linalg.vector_norm(x) * torch.linalg.vector_norm(y)
    if denom.item() == 0:
        raise FloatingPointError("PCC is undefined for a constant latent")
    return (torch.dot(x, y) / denom).item()


def psnr(a, b):
    error = ((a.double() - b.double()) ** 2).mean().item()
    return -10 * math.log10(error) if error else math.inf


class ClipScorer:
    def __init__(self, checkpoint, device):
        from transformers import CLIPModel, CLIPProcessor

        self.device = device
        self.processor = CLIPProcessor.from_pretrained(
            checkpoint, local_files_only=True, use_fast=False
        )
        self.model = (
            CLIPModel.from_pretrained(
                checkpoint, local_files_only=True, use_safetensors=True, torch_dtype=torch.float32
            )
            .eval()
            .to(device)
        )

    def pair(self, prompt, reference, candidate):
        data = self.processor(
            text=[prompt],
            images=[reference[0].numpy(), candidate[0].numpy()],
            return_tensors="pt",
            truncation=False,
            do_rescale=False,
            input_data_format="channels_last",
        ).to(self.device)
        if data.input_ids.shape[1] > self.model.config.text_config.max_position_embeddings:
            raise ValueError("a short English caption exceeds the pinned CLIP text context")
        features = self.model(**data)
        scores = torch.nn.functional.cosine_similarity(features.image_embeds, features.text_embeds)
        if not torch.isfinite(scores).all():
            raise FloatingPointError("nonfinite CLIP score")
        return scores.tolist()


def case_path(output, variant, prompt, size, seed):
    return output / variant / f"{size}-{seed}-{prompt.id}.safetensors"


def case_tensors(path):
    with safe_open(path, framework="pt") as f:
        return {name: f.get_tensor(name) for name in f.keys()}, f.metadata() or {}


def initial_latent_sha256(noise, size):
    if noise.dtype != torch.float32 or noise.shape != (1, 16, size // 8, size // 8):
        raise ValueError("expected a saved FP32 initial latent at the requested size")
    return packed.sha256(noise)


def generate_cases(pipe, output, cases, variant, device):
    reference = variant == "reference"
    (output / variant).mkdir(exist_ok=True)
    for prompt, size, seed in cases:
        dest = case_path(output, variant, prompt, size, seed)
        error = dest.with_suffix(".error.json")
        if reference:
            if dest.is_file():
                continue
            noise = initial_latent(seed, size)
        else:
            ref = case_path(output, "reference", prompt, size, seed)
            if not ref.is_file():
                continue
            with safe_open(ref, framework="pt") as f:
                noise = f.get_tensor("initial_latent")
        noise_digest = initial_latent_sha256(noise, size)
        if dest.is_file():
            with safe_open(dest, framework="pt") as f:
                if (f.metadata() or {}).get("initial_latent_sha256") == noise_digest:
                    continue
            dest.unlink()
        error.unlink(missing_ok=True)
        try:
            latent, rgb, sigmas, seconds = run_pipeline(
                pipe,
                device,
                size,
                noise,
                prompt=prompt.prompt,
                rgb=True,
                terminal_forward=reference,
            )
            if (
                latent.shape != noise.shape
                or rgb.shape != (1, size, size, 3)
                or not (torch.isfinite(latent).all() and torch.isfinite(rgb).all())
                or not ((rgb >= 0).all() and (rgb <= 1).all())
            ):
                raise FloatingPointError("invalid final latent or RGB")
        except FloatingPointError as exc:
            atomic_json(error, {"error": str(exc)})
            continue
        saved = {"final_latent": latent.contiguous(), "rgb": rgb.contiguous()}
        if reference:
            saved["initial_latent"] = noise
        tmp = dest.with_suffix(".pending")
        save_file(
            saved,
            tmp,
            metadata={
                "seconds": str(seconds),
                "sigmas": str(sigmas),
                "initial_latent_sha256": noise_digest,
            },
        )
        tmp.replace(dest)
        print(f"{variant} {prompt.id} {size}x{size} seed {seed}: {seconds:.2f} s", flush=True)


def score_cases(output, cases, variant, clip):
    results = []
    for prompt, size, seed in cases:
        record = {"prompt_id": prompt.id, "prompt": prompt.prompt, "size": size, "seed": seed}
        results.append(record)
        ref, cand = (case_path(output, name, prompt, size, seed) for name in ("reference", variant))
        missing = [path for path in (ref, cand) if not path.is_file()]
        if missing:
            errors = {}
            for path in missing:
                error = path.with_suffix(".error.json")
                if error.is_file():
                    errors[path.parent.name] = _read_json(error)["error"]
                elif path == cand and ref in missing:
                    errors[variant] = "missing paired BF16 reference"
                else:
                    errors[path.parent.name] = "missing tensor artifact"
            record["error"] = errors
            continue
        r, _ = case_tensors(ref)
        c, metadata = case_tensors(cand)
        noise_digest = initial_latent_sha256(r["initial_latent"], size)
        if metadata.get("initial_latent_sha256") != noise_digest:
            record["error"] = {
                variant: "candidate initial latent differs from the paired reference"
            }
            continue
        try:
            record.update(
                latent_pcc=pcc(r["final_latent"], c["final_latent"]),
                rgb_psnr_db=psnr(r["rgb"], c["rgb"]),
            )
            if prompt.language == "en" and prompt.length == "short":
                ref_cos, cand_cos = clip.pair(prompt.prompt, r["rgb"], c["rgb"])
                record.update(
                    reference_clip_cosine=ref_cos,
                    candidate_clip_cosine=cand_cos,
                    clip_gap=ref_cos - cand_cos,
                )
        except FloatingPointError as exc:
            record["error"] = str(exc)
    return results


def summarize(rows):
    good = [row for row in rows if "error" not in row]
    pcs = [row["latent_pcc"] for row in good]
    rgbs = [row["rgb_psnr_db"] for row in good]
    clip_rows = [row for row in good if "clip_gap" in row]
    summary = {
        "case_count": len(rows),
        "scored": len(good),
        "median_final_latent_pcc": float(np.median(pcs)) if pcs else None,
        "fifth_percentile_final_latent_pcc": float(np.quantile(pcs, 0.05)) if pcs else None,
        "median_rgb_psnr_db": float(np.median(rgbs)) if rgbs else None,
        "clip_count": len(clip_rows),
        "mean_clip_gap": float(np.mean([r["clip_gap"] for r in clip_rows])) if clip_rows else None,
    }
    summary["passed"] = bool(
        len(good) == len(rows)
        and good
        and clip_rows
        and summary["median_final_latent_pcc"] >= PCC_MEDIAN
        and summary["fifth_percentile_final_latent_pcc"] >= PCC_FIFTH
        and summary["median_rgb_psnr_db"] >= PSNR_MEDIAN
        and summary["mean_clip_gap"] <= CLIP_GAP
    )
    summary["tails"] = {
        "latent_pcc": sorted(good, key=lambda row: row["latent_pcc"])[:5],
        "rgb_psnr_db": sorted(good, key=lambda row: row["rgb_psnr_db"])[:5],
        "clip_gap": sorted(clip_rows, key=lambda row: row["clip_gap"], reverse=True)[:5],
    }
    failed = []
    for row in rows:
        if "error" in row:
            failed.append(row)
            continue
        reasons = []
        if row["latent_pcc"] < PCC_FIFTH:
            reasons.append("latent_pcc")
        if row["rgb_psnr_db"] < PSNR_MEDIAN:
            reasons.append("rgb_psnr_db")
        if row.get("clip_gap", 0) > CLIP_GAP:
            reasons.append("clip_gap")
        if reasons:
            failed.append({**row, "below_threshold": reasons})
    summary["failed_prompts"] = failed
    return summary


def json_metrics(obj):
    if isinstance(obj, dict):
        return {key: json_metrics(value) for key, value in obj.items()}
    if isinstance(obj, list):
        return [json_metrics(value) for value in obj]
    return "infinity" if isinstance(obj, float) and obj == math.inf else obj


@torch.inference_mode()
def evaluate(args):
    from .export import load_config

    started = time.monotonic()
    device, output = args.device, args.out
    software = check_versions()
    configure_runtime(device, args.threads)
    specs, splits = load_prompt_sets(args.config)
    expected_calibration = calibration_plan(
        calibration_sampling(specs["calibration"], splits["calibration"], args.dry_run)
    )
    seeds = validate_seeds(specs["held_out"]["seeds"], 3)
    if list(seeds) != [0, 42, 4294967295]:
        raise ValueError("the held-out suite uses seeds 0, 42 and 4294967295")
    sizes, prompts = SIZES, splits["held_out"]
    profile = "dry_run" if args.dry_run else "full"
    if args.dry_run:
        sizes, prompts, seeds = sizes[:1], prompts[:2], seeds[:1]
    cases = [(p, size, seed) for size in sizes for p in prompts for seed in seeds]
    promotions = load_config(args.config)["quant"].get("promotions", {})
    bundles = {"bfp8": args.control, "mixed": args.mixed}
    output.mkdir(exist_ok=True, parents=True)
    with (output / ".quality.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        source = source_receipt(args.model)
        source_sha256 = run_fingerprint(source["files"])
        bundle_files = {}
        for variant, root in bundles.items():
            check_bundle(root, variant, promotions, expected_calibration, source_sha256)
            bundle_files[variant] = {
                name: _file_record(root / name) for name in ("config.json", MANIFEST)
            }
        clip_files = {"model.safetensors": _file_record(args.clip / "model.safetensors")}
        if clip_files["model.safetensors"]["sha256"] != CLIP_WEIGHTS_SHA256:
            raise ValueError("CLIP evaluator weights differ from the pinned revision")
        for name, blob in CLIP_ASSETS.items():
            data = (args.clip / name).read_bytes()
            if hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() != blob:
                raise ValueError(f"CLIP evaluator asset {name} differs from the pinned revision")
            clip_files[name] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        run = {
            "profile": profile,
            "source": source,
            "software": software,
            "runtime": runtime_receipt(device, "export", "zimage", "packed", "zimage_quality"),
            "prompt_sha256": specs["held_out"]["sha256"],
            "seeds": seeds,
            "sizes": list(sizes),
            "steps": STEPS,
            "clip": {"id": CLIP_ID, "revision": CLIP_REVISION, "files": clip_files},
            "bundles": bundle_files,
            "promotions": promotions,
        }
        receipt = output / "run.json"
        if receipt.is_file() and _read_json(receipt) != run:
            raise ValueError(f"{output}: quality inputs differ from the existing run")
        atomic_json(receipt, run)
        pipe = load_reference(args.model, device, decode=True)
        lengths = validate_tokens(pipe.tokenizer, prompts)
        generate_cases(pipe, output, cases, "reference", device)
        del pipe
        for variant, root in bundles.items():
            pipe = load_bundle(root, device, variant, promotions)
            if validate_tokens(pipe.tokenizer, prompts) != lengths:
                raise ValueError(f"{variant}: exported tokenizer position counts differ")
            generate_cases(pipe, output, cases, variant, device)
            del pipe
        clip = ClipScorer(args.clip, device)
        variants = {}
        for variant in bundles:
            rows = score_cases(output, cases, variant, clip)
            variants[variant] = {
                "sizes": {
                    str(size): summarize([r for r in rows if r["size"] == size]) for size in sizes
                },
                "cases": rows,
            }
        all_metrics = [size for v in variants.values() for size in v["sizes"].values()]
        report = {
            "check": "pytorch_quantization",
            "native_runner_required": True,
            "run": run,
            "seconds": time.monotonic() - started,
            "thresholds": {
                "median_final_latent_pcc": PCC_MEDIAN,
                "fifth_percentile_final_latent_pcc": PCC_FIFTH,
                "median_rgb_psnr_db": PSNR_MEDIAN,
                "mean_clip_gap": CLIP_GAP,
            },
            "quantization_passed": None if args.dry_run else all(r["passed"] for r in all_metrics),
            "variants": variants,
        }
        atomic_json(output / "report.json", json_metrics(report))
    print(f"Saved PyTorch quantization report in {report['seconds']:.2f} s", flush=True)
    if any(m["scored"] != m["case_count"] for m in all_metrics):
        return 1
    return 0 if args.dry_run or report["quantization_passed"] else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("config", "model", "control", "mixed", "clip", "out"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument(
        "--dry-run", action="store_true", help="two held-out prompts, seed 0, 256x256"
    )
    return evaluate(parser.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
