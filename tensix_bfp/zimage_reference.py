# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Pinned Z-Image-Turbo reference settings shared by calibration and quality scoring."""

import hashlib
import json
import math
import platform
import time
import tomllib
import unicodedata
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from .zimage import COMPONENTS, MODEL_ID, REVISION, TEXT_LIMIT, _file_record, _write_json

DIFFUSERS = "0.36.0"
TRANSFORMERS = "4.57.1"
SIZES = (256, 1024)
STEPS = 9
CLIP_ID = "openai/clip-vit-large-patch14"
CLIP_REVISION = "32bd64288804d66eefd0ccbe215aa642df71cc41"
CLIP_WEIGHTS_SHA256 = "a2bf730a0c7debf160f7a6b50b3aaf3703e7e88ac73de7a314903141db026dcb"

# SHA-256 of the public pipeline assets at REVISION, including LFS content.
SOURCE_FILES = {
    "model_index.json": "18a90e1bc117a29a8b7961bb200c86ff0b9704609e87c7171511dc724fcdc9d3",
    "scheduler/scheduler_config.json": "3b979ab0956e4f5e8d02ec409ac6a4ece1555191d15bd10788fdc85fea5d13fc",
    "text_encoder/config.json": "8ba006f74fecfaaeb392872a60f4a480e7ec9860153d2e1b769ec81f9a147f8a",
    "text_encoder/generation_config.json": "2325da0f15bb848e018c5ae071b7943332e9f871d6b60e2ed22ca97d4cb993d2",
    "text_encoder/model-00001-of-00003.safetensors": "328a91d3122359d5547f9d79521205bc0a46e1f79a792dfe650e99fc2d651223",
    "text_encoder/model-00002-of-00003.safetensors": "6cd087b316306a68c562436b5492edbcf6e16c6dba3a1308279caa5a58e21ca5",
    "text_encoder/model-00003-of-00003.safetensors": "7ca841ee75b9c61267c0c6148fd8d096d3d21b6d3e161256a9b878154f91fc52",
    "text_encoder/model.safetensors.index.json": "6dc0981b8829fead746441f68f38f24c5ca4a3a66351f652c26c6df0efc43ab2",
    "tokenizer/merges.txt": "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5",
    "tokenizer/tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    "tokenizer/tokenizer_config.json": "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101",
    "tokenizer/vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
    "transformer/config.json": "06d49d1ae533f825c4704cc616fc8bc7826e9d449dde292cc7a95163c69af24a",
    "transformer/diffusion_pytorch_model-00001-of-00003.safetensors": "95facd593e2549e8252acb571c653d57f7ddb7f1060d4e81712f152555a88804",
    "transformer/diffusion_pytorch_model-00002-of-00003.safetensors": "a4bbe43ee184a1fb5af4b412d27555f532893bdc3165b1149e304ed82b5d7015",
    "transformer/diffusion_pytorch_model-00003-of-00003.safetensors": "aba4e37a590e63210878160a718d916d80398f4e1f78ab6c9b2b2a00d92769fa",
    "transformer/diffusion_pytorch_model.safetensors.index.json": "182a119d8018bfc61c9a62685a384af3b7d4a2f8aabbe766e07c9e1eda5b97ab",
    "vae/config.json": "e80af1e64a71883a9d10c3159d2e493e5934508da57852f6a180ae6ae63b14bd",
    "vae/diffusion_pytorch_model.safetensors": "f5b59a26851551b67ae1fe58d32e76486e1e812def4696a4bea97f16604d40a3",
}


@dataclass(frozen=True)
class Prompt:
    id: str
    language: str
    length: str
    prompt: str


def atomic_json(path, value):
    pending = path.with_suffix(".pending")
    _write_json(pending, value)
    pending.replace(path)


def run_fingerprint(run):
    return hashlib.sha256(json.dumps(run, sort_keys=True).encode("utf-8")).hexdigest()


def check_versions():
    versions = {key: version(key) for key in ("diffusers", "transformers", "torch", "numpy")}
    if (versions["diffusers"], versions["transformers"]) != (DIFFUSERS, TRANSFORMERS):
        raise ValueError(
            f"the reference requires diffusers=={DIFFUSERS} and transformers=={TRANSFORMERS}"
        )
    return versions


def configure_runtime(device, threads):
    if not 1 <= threads <= 8:
        raise ValueError("threads must be in [1, 8]")
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    if torch.device(device).type == "cuda":
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False


def runtime_receipt(device, *modules):
    """Identify the actual implementation and numerical backend for a resumable run."""
    source = Path(__file__).parent
    implementation = {
        name: _file_record(source / (name + ".py"))["sha256"]
        for name in (*modules, "zimage_reference")
    }
    device = torch.device(device)
    backend = {
        "device": str(device),
        "cpu_architecture": platform.machine(),
        "cpu_capability": torch.backends.cpu.get_cpu_capability(),
        "mkldnn": torch.backends.mkldnn.enabled,
        "torch": str(torch.__version__),
        "torch_build_sha256": hashlib.sha256(torch.__config__.show().encode()).hexdigest(),
        "safetensors": version("safetensors"),
        "threads": torch.get_num_threads(),
        "interop_threads": torch.get_num_interop_threads(),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
    }
    if device.type == "cuda":
        index = torch.cuda.current_device() if device.index is None else device.index
        gpu = torch.cuda.get_device_properties(index)
        matmul = torch.backends.cuda.matmul
        precision = getattr(matmul, "fp32_precision", None)
        if precision is None:
            precision = "tf32" if matmul.allow_tf32 else "ieee"
        backend.update(
            device=f"cuda:{index}",
            gpu_name=gpu.name,
            gpu_capability=[gpu.major, gpu.minor],
            cuda=torch.version.cuda,
            cudnn=torch.backends.cudnn.version(),
            cudnn_tf32=torch.backends.cudnn.allow_tf32,
            cuda_matmul_fp32=precision,
            cuda_matmul_bf16_reduced_precision=matmul.allow_bf16_reduced_precision_reduction,
            flash_sdp=torch.backends.cuda.flash_sdp_enabled(),
            memory_efficient_sdp=torch.backends.cuda.mem_efficient_sdp_enabled(),
            math_sdp=torch.backends.cuda.math_sdp_enabled(),
            cudnn_sdp=torch.backends.cuda.cudnn_sdp_enabled(),
        )
    return {"implementation_sha256": run_fingerprint(implementation), "backend": backend}


def load_prompt_sets(config_path):
    config_path = Path(config_path)
    cfg = tomllib.loads(config_path.read_text(encoding="utf-8"))
    case_sets = {}
    seen = set()
    for name, count in (("calibration", 128), ("held_out", 64)):
        spec = cfg["prompts"][name]
        path = config_path.parent / spec["file"]
        if _file_record(path)["sha256"] != spec["sha256"]:
            raise ValueError(f"{path}: frozen prompt SHA-256 differs")
        prompts = [
            Prompt(**json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines()
        ]
        ids = {prompt.id for prompt in prompts}
        if len(prompts) != count or len(ids) != count:
            raise ValueError(f"{path}: expected {count} distinct prompt IDs")
        if any(
            not p.id.startswith(f"{name}-") or not p.id.removeprefix(f"{name}-").isdigit()
            for p in prompts
        ):
            raise ValueError(f"{path}: invalid prompt ID")
        for prompt in prompts:
            key = " ".join(unicodedata.normalize("NFKC", prompt.prompt).casefold().split())
            if (
                not key
                or key in seen
                or prompt.language not in ("en", "zh")
                or prompt.length not in ("short", "near_limit")
            ):
                raise ValueError(f"{path}: invalid or duplicate prompt {prompt.id}")
            seen.add(key)
        case_sets[name] = prompts
    return cfg["prompts"], case_sets


def validate_tokens(tokenizer, prompts):
    lengths = {}
    for p in prompts:
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": p.prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
        length = len(tokenizer(text, truncation=False).input_ids)
        if p.length == "near_limit":
            valid = 448 <= length <= TEXT_LIMIT
        else:
            valid = 1 <= length <= TEXT_LIMIT
        if not valid:
            raise ValueError(f"{p.id}: {length} templated positions for {p.length}")
        lengths[p.id] = length
    return lengths


def validate_seeds(seeds, count):
    if (
        len(seeds) != count
        or len(set(seeds)) != count
        or any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds)
    ):
        raise ValueError(f"expected {count} distinct uint32 seeds")
    return seeds


def calibration_sampling(spec, prompts, dry_run):
    seeds = validate_seeds(spec["seeds"], 2)
    return {
        "profile": "dry_run" if dry_run else "full",
        "prompt_sha256": spec["sha256"],
        "prompts": [{"id": p.id, "text": p.prompt} for p in (prompts[:4] if dry_run else prompts)],
        "seeds": seeds[:1] if dry_run else seeds,
        "sizes": list(SIZES[:1] if dry_run else SIZES),
        "steps": STEPS,
    }


def calibration_plan(run):
    """Commit to the ordered IDs and actual caption text, including for a reduced capture."""
    prompts = [{"id": p["id"], "text": p["text"]} for p in run["prompts"]]
    return {
        **{key: run[key] for key in ("profile", "prompt_sha256", "seeds", "sizes", "steps")},
        "prompt_ids": [p["id"] for p in prompts],
        "selected_prompts_sha256": run_fingerprint(prompts),
    }


def initial_latent(seed, size):
    """The runner's indexed Philox4x32-10 and FP32 Box–Muller stream in NCHW order."""
    shape = (1, 16, size // 8, size // 8)
    count = math.prod(shape)
    mask = 2**32 - 1
    c0 = np.arange(count // 4, dtype=np.uint64)
    c1, c2, c3 = (np.zeros_like(c0) for _ in range(3))
    k0, k1 = seed, 0
    for _ in range(10):
        left, right = c0 * 0xD2511F53, c2 * 0xCD9E8D57
        c0, c1, c2, c3 = (right >> 32) ^ c1 ^ k0, right & mask, (left >> 32) ^ c3 ^ k1, left & mask
        k0 = (k0 + 0x9E3779B9) & mask
        k1 = (k1 + 0xBB67AE85) & mask
    words = np.stack((c0, c1, c2, c3), axis=-1)
    uniform = ((words >> 9).astype(np.float32) + np.float32(0.5)) * np.float32(2**-23)
    radius = np.sqrt(np.float32(-2) * np.log(uniform[:, 0::2]))
    angle = np.float32(math.tau) * uniform[:, 1::2]
    return torch.from_numpy(
        np.stack((radius * np.cos(angle), radius * np.sin(angle)), axis=-1).reshape(shape)
    )


def source_receipt(model):
    """Verify and fingerprint the local pipeline files before any export is published."""
    model = Path(model)
    files = [model / "model_index.json"]
    for name in COMPONENTS:
        files.extend(
            file
            for file in sorted((model / name).iterdir())
            if file.suffix in (".json", ".jinja", ".txt", ".safetensors")
        )
    paths = {file.relative_to(model).as_posix(): file for file in files if file.is_file()}
    if paths.keys() != SOURCE_FILES.keys():
        missing = sorted(SOURCE_FILES.keys() - paths.keys())
        extra = sorted(paths.keys() - SOURCE_FILES.keys())
        raise ValueError(
            f"checkpoint files differ from the pinned revision (missing {missing}, extra {extra})"
        )
    records = {}
    for name, path in paths.items():
        records[name] = _file_record(path)
        if records[name]["sha256"] != SOURCE_FILES[name]:
            raise ValueError(f"{name}: SHA-256 differs from the pinned public revision")
    return {"model_id": MODEL_ID, "revision": REVISION, "files": records}


def load_reference(model, device, *, decode):
    from diffusers import ZImagePipeline

    kwargs = {} if decode else {"vae": None}
    pipe = ZImagePipeline.from_pretrained(
        model,
        torch_dtype=torch.bfloat16,
        local_files_only=True,
        use_safetensors=True,
        low_cpu_mem_usage=True,
        **kwargs,
    ).to(device)
    pipe.set_progress_bar_config(disable=True)
    for model in (pipe.text_encoder, pipe.transformer, pipe.vae):
        if model is not None:
            model.eval()
    return pipe


def check_schedule(scheduler):
    u = torch.arange(STEPS - 1, -1, -1, dtype=torch.float32, device="cpu") / (STEPS - 1)
    want = 3 * u / (1 + 2 * u)
    sigmas = scheduler.sigmas.cpu()
    if sigmas.shape != (STEPS + 1,) or sigmas[-2:].tolist() != [0.0, 0.0]:
        raise ValueError("Diffusers must use the inclusive zero schedule and a terminal zero")
    torch.testing.assert_close(sigmas[:-1], want, atol=2e-7, rtol=0)
    return sigmas.tolist()


def run_pipeline(pipe, device, size, noise, *, prompt=None, embeds=None, rgb, terminal_forward):
    """Run the actual Diffusers loop with caller-provided FP32 latents."""
    last = None
    updates = 0

    def callback(pipeline, step, _timestep, kwargs):
        nonlocal last, updates
        current = kwargs["latents"]
        if current.dtype != torch.float32 or step != updates:
            raise ValueError("unexpected state in the pinned Euler loop")
        updates += 1
        if step == STEPS - 1 and not torch.equal(last, current):
            if not torch.isfinite(current).all():
                raise FloatingPointError("nonfinite final latent in the BF16 reference")
            raise ValueError("the terminal zero-to-zero update changed the FP32 state")
        last = current
        if updates == STEPS - 1 and not terminal_forward:
            pipeline._interrupt = True
        return {}

    start = time.monotonic()
    result = pipe(
        prompt=prompt,
        prompt_embeds=embeds,
        latents=noise.to(device=device, dtype=torch.float32, copy=True),
        height=size,
        width=size,
        num_inference_steps=STEPS,
        max_sequence_length=TEXT_LIMIT,
        guidance_scale=0.0,
        callback_on_step_end=callback,
        output_type="np" if rgb else "latent",
    ).images
    if updates != STEPS - int(not terminal_forward):
        raise ValueError(f"unexpected number of upstream forwards: {updates}")
    sigmas = check_schedule(pipe.scheduler)
    image = torch.from_numpy(result).float().cpu() if rgb else None
    return last.cpu(), image, sigmas, time.monotonic() - start
