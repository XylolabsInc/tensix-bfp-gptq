# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Export Whisper's two towers, calibrating the encoder MLP on hash-pinned FLEURS audio."""

import hashlib
import json
import shutil
import struct
from contextlib import ExitStack, contextmanager
from pathlib import Path

import numpy as np
import torch

from .export import Checkpoint, matrix, round_matrix, rounding_record, write_tensors
from .gptq import Hessian, gptq_prep
from .packed import _staged_output

TOKEN_TABLE = "model.decoder.embed_tokens.weight"
ASSETS = (
    "generation_config.json",
    "preprocessor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "added_tokens.json",
    "normalizer.json",
    "LICENSE",
    "LICENSE.txt",
    "NOTICE",
)


def calibration_audio(calib, data_dir):
    """Verify each original WAV before decoding its mono signed PCM, in the recipe's order."""
    for name in calib["audio"]:
        raw = (Path(data_dir) / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != calib["sha256"][name]:
            raise ValueError(f"{name}: calibration WAV SHA-256 mismatch")
        if raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
            raise ValueError(f"{name}: expected a RIFF WAV")
        chunks = {}
        pos = 12
        while pos + 8 <= len(raw):
            size = struct.unpack_from("<I", raw, pos + 4)[0]
            chunks[raw[pos : pos + 4]] = raw[pos + 8 : pos + 8 + size]
            pos += 8 + size + size % 2
        code, channels, rate, _, _, bits = struct.unpack_from("<HHIIHH", chunks[b"fmt "])
        if channels != 1 or rate != calib["sample_rate"]:
            raise ValueError(f"{name}: expected mono audio at {calib['sample_rate']} Hz")
        if (code, bits) == (3, 32):
            samples = np.frombuffer(chunks[b"data"], dtype="<f4")
        elif (code, bits) == (1, 16):
            samples = np.frombuffer(chunks[b"data"], dtype="<i2").astype(np.float32) / 32768
        else:
            raise ValueError(f"{name}: expected float32 or PCM16 WAV")
        if not 0 < len(samples) <= rate * calib["window_seconds"]:
            raise ValueError(f"{name}: expected one calibration window")
        yield samples


def _hessians(base, calib, data_dir, device):
    """Observe fc1 and fc2 before their matmuls, running every clip through the original encoder."""
    from transformers import WhisperFeatureExtractor, WhisperForConditionalGeneration

    with torch.device("cpu"):
        extractor = WhisperFeatureExtractor.from_pretrained(base, local_files_only=True)
        model = WhisperForConditionalGeneration.from_pretrained(
            base, dtype=torch.float32, attn_implementation="sdpa", local_files_only=True
        )
    encoder = model.model.encoder.eval().to(device)
    del model
    hessians = {}
    with ExitStack() as hooks:
        for i, layer in enumerate(encoder.layers):
            for name in ("fc1", "fc2"):
                projection = getattr(layer, name)
                gram = Hessian(projection.in_features)
                hessians[i, name] = gram
                handle = projection.register_forward_pre_hook(
                    lambda module, args, h=gram: h.add(args[0])
                )
                hooks.callback(handle.remove)
        for samples in calibration_audio(calib, data_dir):
            with torch.device("cpu"):
                features = extractor(
                    samples,
                    sampling_rate=calib["sample_rate"],
                    return_tensors="pt",
                    padding="max_length",
                    max_length=calib["sample_rate"] * calib["window_seconds"],
                    do_normalize=False,
                ).input_features
            encoder(features.to(device))
    print(
        f"calibrated {len(calib['audio'])} windows, {hessians[0, 'fc1'].n} encoder rows", flush=True
    )
    return hessians


def _write_blocks(checkpoint, config, dest, variant, method, bfp8, manifest, grams):
    """Write complete block shards and declare every projection by its unambiguous HF name."""
    index = {}
    for stack, shard in (("encoder", "encoder"), ("decoder", "layers")):
        for i in range(config[f"{stack}_layers"]):
            prefix = f"model.{stack}.layers.{i}."
            tensors = checkpoint._read([k for k in checkpoint.index if k.startswith(prefix)])
            for path, proj in variant.fam.linears.items():
                tower, sub = path.split(".", 1)
                if tower != stack:
                    continue
                name = f"{prefix}{sub}.weight"
                fmt = variant.of(proj.group, i)
                prep = (
                    gptq_prep(grams.pop((i, sub)).get(), damp=variant.damp)
                    if fmt == "bfp4"
                    else None
                )
                value = round_matrix(tensors[name], fmt, prep, method, bfp8)
                tensors.update(matrix(name.removesuffix(".weight"), value, fmt))
                record = {"format": fmt, "online": False}
                if sub.startswith("encoder_attn."):
                    manifest["layers"].setdefault(str(i), {})[sub] = record
                else:
                    manifest["extra"][name] = record
            filename = f"{shard}-{i:02d}.safetensors"
            write_tensors(
                dest / filename, {k: v.to("cpu", torch.bfloat16) for k, v in tensors.items()}
            )
            index.update(dict.fromkeys(tensors, filename))
            print(f"{stack} layer {i} written", flush=True)
    return index


@contextmanager
def _precision(device):
    """Use IEEE float32 for CUDA convolutions and matrix products, restoring the caller's modes."""
    with ExitStack() as restore:
        if str(device).startswith("cuda"):
            for backend in (
                torch.backends.cuda.matmul,
                getattr(torch.backends.cudnn, "conv", torch.backends.cudnn),
            ):
                field = "fp32_precision" if hasattr(backend, "fp32_precision") else "allow_tf32"
                restore.callback(setattr, backend, field, getattr(backend, field))
                setattr(backend, field, "ieee" if field == "fp32_precision" else False)
        yield


@torch.no_grad()
def export_whisper(
    cfg, model_dir, out_dir, variant, device, data_dir, method, bfp8, manifest_format
):
    """Write a self-contained HF checkpoint. The token table is stored once in the head shard."""
    if method != "exp" or bfp8 != "rtn" or manifest_format != 2 or variant.of("lm_head") != "bf16":
        raise ValueError("Whisper requires exp, BFP8 rtn, a bf16 tied head and manifest format 2")
    for group in variant.fam.groups:
        if group == "lm_head":
            continue
        expected = "bfp4" if variant.gptq and group in ("enc_fc1", "enc_fc2") else "bfp8"
        if variant.layers or variant.of(group) != expected:
            raise ValueError(f"Whisper requires {group}={expected} for all layers")
    base = Path(model_dir)
    config = json.loads((base / "config.json").read_text())
    if config["model_type"] != "whisper" or not config.get("tie_word_embeddings", True):
        raise ValueError("expected a Whisper checkpoint with tie_word_embeddings=true")
    calib = cfg["calib"]
    if variant.gptq and not data_dir:
        raise ValueError("Whisper GPTQ requires --data with the calibration WAVs")
    checkpoint = Checkpoint(base, "model.decoder.", device=device)
    if TOKEN_TABLE not in checkpoint.index or "proj_out.weight" in checkpoint.index:
        raise ValueError(f"Whisper expects a single tied table at {TOKEN_TABLE}")
    model = cfg["model"]
    manifest = {
        "model": model["name"],
        "variant": variant.tag(),
        "base_model": model["source"],
        "base_revision": model["revision"],
        "license": model["license"],
        "calibration": {
            "audio": calib["audio"],
            "sha256": calib["sha256"],
            "used": variant.gptq,
            "source": (
                "FLEURS dev (CC BY 4.0), via tt-metal d80d9482a418cf04ddcbeecf6adb67010d3091e6"
            ),
        },
        "layers": {},
        "extra": {},
        "online_signs": None,
        "online_block": 0,
        "lm_head": "bf16",
        "lm_head_tensor": TOKEN_TABLE,
        **rounding_record(variant, method, bfp8),
    }
    manifest["rounding"].update(bfp8=bfp8, damp=variant.damp)
    with _staged_output(out_dir, []) as dest, torch.device(device), _precision(device):
        grams = _hessians(base, calib, data_dir, device) if variant.gptq else {}
        index = _write_blocks(checkpoint, config, dest, variant, method, bfp8, manifest, grams)
        head = {TOKEN_TABLE, "model.decoder.layer_norm.weight", "model.decoder.layer_norm.bias"}
        for filename, names in (
            ("head.safetensors", head),
            ("rest.safetensors", checkpoint.index.keys() - index.keys() - head),
        ):
            write_tensors(
                dest / filename,
                {n: checkpoint.get(n).to("cpu", torch.bfloat16) for n in sorted(names)},
            )
            index.update(dict.fromkeys(names, filename))
        assert index.keys() == checkpoint.index.keys()
        config.update(dtype="bfloat16", tie_word_embeddings=True)
        if "torch_dtype" in config:
            config["torch_dtype"] = "bfloat16"
        for filename, content in (
            ("config.json", config),
            ("quant4.json", manifest),
            (
                "model.safetensors.index.json",
                {"metadata": {"quant4": variant.tag()}, "weight_map": index},
            ),
        ):
            (dest / filename).write_text(json.dumps(content, indent=2, sort_keys=True) + "\n")
        for name in ASSETS:
            if (base / name).is_file():
                shutil.copyfile(base / name, dest / name)
        if (base / "README.md").is_file():
            shutil.copyfile(base / "README.md", dest / "BASE_MODEL_CARD.md")
    print(f"{out_dir}: {variant.tag()}", flush=True)
    return Path(out_dir)
