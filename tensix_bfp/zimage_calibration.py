# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Capture resumable projection Grams from the original BF16 Z-Image-Turbo."""

import argparse
import fcntl
import time
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .zimage import TEXT_LIMIT, _file_record, _read_json, projection_sites
from .zimage_reference import (
    STEPS,
    atomic_json,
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
    validate_tokens,
)

GRAM_CHUNK = 2048
SCHEMA = 2


def gram_add(hessian, inputs):
    for chunk in inputs.split(GRAM_CHUNK):
        rows = chunk.float()
        hessian.addmm_(rows.T, rows)


def triangle_tiles(width, device):
    columns = torch.arange(width, device=device)
    for offset in range(0, width, 256):
        yield offset, columns[None, :] <= columns[offset : offset + 256, None]


def pack_triangle(matrix):
    width = matrix.shape[0]
    values = matrix.new_empty(width * (width + 1) // 2, device="cpu")
    start = 0
    for offset, mask in triangle_tiles(width, matrix.device):
        block = matrix[offset : offset + len(mask)][mask]
        block = block.cpu()
        values[start : start + len(block)].copy_(block)
        start += len(block)
    return values


def unpack_triangle(values, width, device):
    lower = torch.zeros((width, width), dtype=torch.float32, device="cpu")
    start = 0
    for offset, mask in triangle_tiles(width, lower.device):
        end = min(width, offset + len(mask))
        count = (offset + 1 + end) * (end - offset) // 2
        lower[offset:end][mask] = values[start : start + count]
        start += count
    lower.add_(lower.T.triu(1))
    return lower.to(device)


class Site:
    def __init__(self, width, factors, device):
        self.width = width
        self.device = device
        self.factors = factors
        self.rows = self.calls = self.progress = 0
        self.inputs = []
        self.gram = None

    def add(self, inputs):
        if inputs.ndim != 2 or inputs.shape[-1] != self.width or inputs.dtype != torch.bfloat16:
            raise ValueError("unexpected projection input shape or dtype")
        self.rows += len(inputs)
        self.calls += 1
        if self.factors:
            # Few prompts: exact BF16 factors encode the same FP32 Gram additions, in order.
            self.inputs.append(inputs.to(device="cpu", copy=True).contiguous())
            return
        if self.gram is None:
            self.gram = torch.zeros(
                (self.width, self.width), device=self.device, dtype=torch.float32
            )
        gram_add(self.gram, inputs)

    def save(self, path, fingerprint, progress):
        metadata = {
            "fingerprint": fingerprint,
            "encoding": "bf16_factors" if self.factors else "fp32_lower",
            "width": str(self.width),
            "rows": str(self.rows),
            "calls": str(self.calls),
            "progress": str(progress),
        }
        if self.factors:
            payload = {
                "inputs": torch.cat(self.inputs),
                "counts": torch.tensor([len(rows) for rows in self.inputs], device="cpu"),
            }
        else:
            payload = {"lower": pack_triangle(self.gram)}
        tmp = path.with_suffix(".pending")
        save_file(payload, tmp, metadata=metadata)
        tmp.replace(path)
        self.progress = progress

    @classmethod
    def open(cls, path, fingerprint, device, *, for_update):
        with safe_open(path, framework="pt") as f:
            meta = f.metadata()
            if meta["fingerprint"] != fingerprint:
                raise ValueError(f"{path}: calibration run fingerprint differs")
            site = cls(int(meta["width"]), meta["encoding"] == "bf16_factors", device)
            site.rows, site.calls, site.progress = (
                int(meta[k]) for k in ("rows", "calls", "progress")
            )
            if site.factors:
                data = f.get_tensor("inputs")
                counts = f.get_tensor("counts").tolist()
                if (
                    len(counts) != site.calls
                    or sum(counts) != site.rows
                    or any(n < 1 for n in counts)
                ):
                    raise ValueError(f"{path}: invalid factor boundaries")
                if data.dtype != torch.bfloat16 or data.shape != (site.rows, site.width):
                    raise ValueError(f"{path}: invalid BF16 factors")
                site.inputs = list(data.split(counts))
            elif meta["encoding"] == "fp32_lower":
                lower = f.get_tensor("lower")
                if lower.dtype != torch.float32 or lower.shape != (
                    site.width * (site.width + 1) // 2,
                ):
                    raise ValueError(f"{path}: invalid FP32 triangle")
                site.gram = unpack_triangle(lower, site.width, device)
            else:
                raise ValueError(f"{path}: unknown Gram encoding")
        if site.factors and not for_update:
            site.gram = torch.zeros((site.width, site.width), device=device, dtype=torch.float32)
            for rows in site.inputs:
                gram_add(site.gram, rows.to(device))
        return site


class CompletedHessians:
    """Read and validate a complete capture before producing a mixed bundle."""

    def __init__(self, directory):
        self.directory = Path(directory)
        self.done = _read_json(self.directory / "complete.json")
        self.run = _read_json(self.directory / "run.json")
        self.fingerprint = run_fingerprint(self.run)
        if self.run["schema"] != SCHEMA or self.done["run_sha256"] != self.fingerprint:
            raise ValueError("invalid calibration receipt")

    def matrix(self, key, width, device):
        path = self.directory / f"{key}.safetensors"
        expected = self.done["sites"][key]
        if _file_record(path) != expected["file"]:
            raise ValueError(f"{path}: captured Gram size or SHA-256 differs")
        site = Site.open(path, self.fingerprint, device, for_update=False)
        if (site.width, site.rows, site.calls) != (width, expected["rows"], expected["calls"]):
            raise ValueError(f"{path}: captured Gram dimensions or counts differ")
        if site.progress != len(self.run["prompts"]) or site.rows < 1:
            raise ValueError(f"{path}: capture is incomplete")
        return site.gram.div_(site.rows)


class Capture:
    def __init__(self, output, run, models, plans, device):
        self.output = output
        self.run = run
        self.fingerprint = run_fingerprint(run)
        self.models = models
        self.plans = plans
        self.sites = {}
        self.pending = {}
        self.mask = None
        self.prompt_index = 0
        self.row_counts = {}
        for component, plan in plans.items():
            for key, names in plan.items():
                width = self.linear(component, names[0]).in_features
                path = self.path(key)
                if path.is_file():
                    site = Site.open(path, self.fingerprint, device, for_update=True)
                    if site.width != width or not 1 <= site.progress <= len(run["prompts"]):
                        raise ValueError(f"{path}: invalid projection width or checkpoint")
                else:
                    use_factors = component == "text_encoder" and run["compact_text"]
                    site = Site(width, use_factors, device)
                self.sites[key] = site

    def linear(self, component, name):
        return self.models[component].get_submodule(name.removeprefix("model."))

    def path(self, key):
        return self.output / f"{key}.safetensors"

    def hooks(self, stack):
        def set_mask(_module, _args, kwargs):
            self.mask = kwargs["attention_mask"].bool()

        stack.callback(
            self.models["text_encoder"].register_forward_pre_hook(set_mask, with_kwargs=True).remove
        )
        for component, plan in self.plans.items():
            for key, names in plan.items():
                for i, name in enumerate(names):
                    handle = self.linear(component, name).register_forward_pre_hook(
                        self.hook(component, key, i, len(names))
                    )
                    stack.callback(handle.remove)

    def hook(self, component, key, projection, projections):
        def record(_module, args):
            site = self.sites[key]
            if self.prompt_index < site.progress:
                return
            inputs = args[0]
            if projection:
                if self.pending.get(key) is not inputs:
                    raise ValueError(f"{key}: projections received different input tensors")
                if projection == projections - 1:
                    del self.pending[key]
                return
            if projections > 1:
                self.pending[key] = inputs
            if component == "text_encoder":
                rows = inputs[self.mask]
                kind = "text"
            else:
                rows = inputs.reshape(-1, inputs.shape[-1])
                kind = key.split(".")[1]
            if len(rows) != self.row_counts[kind]:
                raise ValueError(f"{key}: got {len(rows)} rows, expected {self.row_counts[kind]}")
            site.add(rows)

        return record

    def prompt(self, pipe, i, prompt, device):
        self.prompt_index = i
        self.row_counts["text"] = prompt["positions"]
        with torch.inference_mode():
            embeddings = pipe._encode_prompt(
                prompt["text"], device=torch.device(device), max_sequence_length=TEXT_LIMIT
            )
        if len(embeddings) != 1 or len(embeddings[0]) != prompt["positions"]:
            raise ValueError(f"{prompt['id']}: original pipeline truncated the caption")
        caption = (prompt["positions"] + 31) // 32 * 32
        for size in self.run["sizes"]:
            image = (size // 16) ** 2
            self.row_counts.update(
                layers=image + caption, noise_refiner=image, context_refiner=caption
            )
            for seed in self.run["seeds"]:
                _, _, _, seconds = run_pipeline(
                    pipe,
                    device,
                    size,
                    initial_latent(seed, size),
                    embeds=embeddings,
                    rgb=False,
                    terminal_forward=False,
                )
                if self.pending:
                    raise ValueError(f"unmatched shared-input callback: {list(self.pending)}")
                print(f"{prompt['id']} {size}x{size} seed {seed}: {seconds:.2f} s", flush=True)

    def checkpoint(self, progress):
        start = time.monotonic()
        for key, site in self.sites.items():
            if site.progress < progress:
                if site.rows < 1 or site.calls < 1:
                    raise ValueError(f"{key}: calibration hook never fired")
                site.save(self.path(key), self.fingerprint, progress)
        print(f"Checkpoint after {progress} prompts: {time.monotonic() - start:.2f} s", flush=True)

    def finish(self, seconds):
        counts = defaultdict(lambda: [0, 0])
        for prompt in self.run["prompts"]:
            text = prompt["positions"]
            caption = (text + 31) // 32 * 32
            counts["text_encoder"][0] += text
            counts["text_encoder"][1] += 1
            calls = (STEPS - 1) * len(self.run["seeds"])
            for size in self.run["sizes"]:
                image = (size // 16) ** 2
                for key, rows in (
                    ("layers", image + caption),
                    ("noise_refiner", image),
                    ("context_refiner", caption),
                ):
                    counts[key][0] += calls * rows
                    counts[key][1] += calls
        sites = {}
        for key, site in self.sites.items():
            parts = key.split(".")
            kind = parts[0] if parts[0] == "text_encoder" else parts[1]
            if [site.rows, site.calls] != counts[kind]:
                raise ValueError(
                    f"{key}: captured {site.rows} rows in {site.calls} calls, expected {counts[kind]}"
                )
            sites[key] = {
                "width": site.width,
                "rows": site.rows,
                "calls": site.calls,
                "file": _file_record(self.path(key)),
            }
        atomic_json(
            self.output / "complete.json",
            {"run_sha256": self.fingerprint, "seconds_before_receipts": seconds, "sites": sites},
        )


@torch.inference_mode()
def calibrate(config, model, output, device, threads, checkpoint_every, dry_run):
    from .export import FAMILIES, ZIMAGE_LINEARS

    started = time.monotonic()
    software = check_versions()
    configure_runtime(device, threads)
    specs, sets = load_prompt_sets(config)
    sampling = calibration_sampling(specs["calibration"], sets["calibration"], dry_run)
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".capture.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        source = source_receipt(model)
        print(f"Verified pinned checkpoint in {time.monotonic() - started:.2f} s", flush=True)
        pipe = load_reference(model, device, decode=False)
        print(f"Loaded BF16 pipeline at {time.monotonic() - started:.2f} s", flush=True)
        lengths = validate_tokens(pipe.tokenizer, [p for items in sets.values() for p in items])
        prompts = [{**p, "positions": lengths[p["id"]]} for p in sampling["prompts"]]
        run = {
            **sampling,
            "schema": SCHEMA,
            "source": source,
            "software": software,
            "runtime": runtime_receipt(device, "export", "zimage", "zimage_calibration"),
            "prompts": prompts,
            "compact_text": dry_run and sum(p["positions"] for p in prompts) <= TEXT_LIMIT,
        }
        run_path = output / "run.json"
        if run_path.is_file():
            if _read_json(run_path) != run:
                raise ValueError(
                    f"{output}: different source, prompts, runtime or sampling settings"
                )
        else:
            atomic_json(run_path, run)
        models = {"text_encoder": pipe.text_encoder, "transformer": pipe.transformer}
        projections = {"text_encoder": FAMILIES["qwen3"].linears, "transformer": ZIMAGE_LINEARS}
        plans = {
            component: projection_sites(
                component, _read_json(model / component / "config.json"), projections[component]
            )
            for component in models
        }
        capture = Capture(output, run, models, plans, device)
        start = min(site.progress for site in capture.sites.values())
        if (output / "complete.json").is_file():
            complete = CompletedHessians(output)
            if start != len(prompts) or set(complete.done["sites"]) != capture.sites.keys():
                raise ValueError("completed capture is missing site checkpoints")
            print(f"Capture already complete: {len(capture.sites)} projection sites", flush=True)
            return
        with ExitStack() as stack:
            capture.hooks(stack)
            for i, prompt in enumerate(run["prompts"][start:], start):
                capture.prompt(pipe, i, prompt, device)
                if (i + 1) % checkpoint_every == 0 or i + 1 == len(prompts):
                    capture.checkpoint(i + 1)
        capture.finish(time.monotonic() - started)
    print(
        f"Captured {len(capture.sites)} Hessians in {time.monotonic() - started:.2f} s", flush=True
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument(
        "--checkpoint-every", type=int, default=16, help="checkpoint every N prompts"
    )
    parser.add_argument("--dry-run", action="store_true", help="four prompts, one seed, 256x256")
    args = parser.parse_args(argv)
    if args.checkpoint_every < 1:
        parser.error("--checkpoint-every must be positive")
    calibrate(
        args.config,
        args.model,
        args.out,
        args.device,
        args.threads,
        args.checkpoint_every,
        args.dry_run,
    )


if __name__ == "__main__":
    main()
