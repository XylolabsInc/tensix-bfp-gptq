# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Export the Qwen3-TTS talker, residual code predictor and bundled 12 Hz speech tokenizer.

The three stacks share Qwen3's seven projection names. Only the talker's BFP4 variant uses
calibration. All other block-format weights start from bf16 and round to nearest.
"""

import hashlib
import json
import os
import shutil
import subprocess
import sys
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors import safe_open

from . import data
from .export import FAMILIES, Checkpoint, matrix, round_matrix, set_tf32, write_tensors
from .gptq import gptq_prep
from .packed import INDEX, _staged_output

TALKER = "talker.model.layers."
PREDICTOR = "talker.code_predictor.model.layers."
DECODER = "decoder.pre_transformer.layers."
HEAD = "talker.codec_head.weight"
PROJECTIONS = FAMILIES["qwen3_tts"].linears
TOKENIZER_SHA256 = "836b7b357f5ea43e889936a3709af68dfe3751881acefe4ecf0dbd30ba571258"


# The five sources have identical vocab, merges, added tokens and tokenizer config.
# This is the serialization of their Qwen2 fast tokenizer under the public speech processor.
TEXT_TOKENIZER_SHA256 = "21cbba93fc2b3723c68db44ba5a8ff1a22a3f7bed34a5adbd5a165e17fff551c"


def text_tokenizer(source, destination):
    """Serialize with the processor's regex fix in its pinned environment, verifying the bytes.

    TENSIX_SPEECH_TOKENIZER_JSON can supply a previous verified serialization when the oracle
    runs on another host. Newer Transformers backends can silently choose a different regex.
    """
    from tokenizers import Tokenizer

    if asset := os.environ.get("TENSIX_SPEECH_TOKENIZER_JSON"):
        shutil.copyfile(asset, destination)
    else:
        python = os.environ.get("TENSIX_SPEECH_ORACLE_PYTHON", sys.executable)
        program = (
            "from transformers import Qwen2TokenizerFast; import sys; "
            "t=Qwen2TokenizerFast.from_pretrained(sys.argv[1], local_files_only=True, "
            "fix_mistral_regex=True); t.backend_tokenizer.save(sys.argv[2])"
        )
        subprocess.run(
            [python, "-c", program, str(source), str(destination)],
            check=True,
            env={**os.environ, "HF_HUB_OFFLINE": "1"},
        )
    if hashlib.sha256(destination.read_bytes()).hexdigest() != TEXT_TOKENIZER_SHA256:
        raise ValueError(
            "speech tokenizer differs from the 4.57.3 processor: set "
            "TENSIX_SPEECH_ORACLE_PYTHON or TENSIX_SPEECH_TOKENIZER_JSON"
        )
    return Tokenizer.from_file(str(destination))


def record(fmt):
    return {"format": fmt, "online": False}


def plan(config, checkpoint, precision):
    """Build the exact weight names, formats and shard assignments before writing either index."""
    speech = config["model_type"] == "qwen3_tts"
    local = config["talker_config" if speech else "decoder_config"]
    prefix = TALKER if speech else DECODER
    count = local["num_hidden_layers"]
    layer_fmt = precision if speech else "bfp8"
    layers = {str(i): {p: record(layer_fmt) for p in PROJECTIONS} for i in range(count)}
    manifest = {"layer_prefix": prefix, "default_format": "bf16", "layers": layers}
    formats, required = {}, set()

    def stack(base, n, fmt):
        for i in range(n):
            for p in PROJECTIONS:
                formats[f"{base}{i}.{p}.weight"] = fmt

    stack(prefix, count, layer_fmt)
    if speech:
        pred = local["code_predictor_config"]
        stack(PREDICTOR, pred["num_hidden_layers"], "bfp8")
        manifest.update(
            lm_head="bf16",
            lm_head_tensor=HEAD,
            extra={k: record(v) for k, v in formats.items() if k.startswith(PREDICTOR)},
        )
        groups = local["num_code_groups"]
        globals_ = [f"talker.text_projection.linear_fc{i}.weight" for i in (1, 2)]
        globals_ += [f"talker.code_predictor.lm_head.{j}.weight" for j in range(groups - 1)]
        if local["hidden_size"] != pred["hidden_size"]:
            globals_.append("talker.code_predictor.small_to_mtp_projection.weight")
        required.update(
            {HEAD, "talker.model.norm.weight", "talker.code_predictor.model.norm.weight"}
        )
        required.update(f"talker.model.{k}_embedding.weight" for k in ("text", "codec"))
        required.update(
            f"talker.code_predictor.model.codec_embedding.{j}.weight" for j in range(groups - 1)
        )
        required.update(k.replace(".weight", ".bias") for k in globals_ if ".lm_head." not in k)
    else:
        globals_ = [
            k
            for k in checkpoint.index
            if k.startswith("decoder.")
            and k.endswith(".weight")
            and k not in formats
            and checkpoint.get(k).ndim == 2
        ]
        required.update(
            f"decoder.pre_transformer.{p}.{k}"
            for p in ("input_proj", "output_proj")
            for k in ("weight", "bias")
        )
    manifest["global_linears"] = {k: record("bf16") for k in globals_}
    missing = (required | set(globals_) | set(formats)) - checkpoint.index.keys()
    if missing:
        raise ValueError(f"missing speech tensors: {sorted(missing)}")

    shards = defaultdict(list)
    for name in checkpoint.index:
        if name.startswith(prefix):
            i = int(name[len(prefix) :].split(".", 1)[0])
            if i not in range(count):
                raise ValueError(f"unexpected layer: {name}")
            shard = f"layers-{i:02d}"
        elif speech and name.startswith(PREDICTOR):
            i = int(name[len(PREDICTOR) :].split(".", 1)[0])
            if i not in range(pred["num_hidden_layers"]):
                raise ValueError(f"unexpected predictor layer: {name}")
            shard = f"predictor-{i:02d}"
        elif speech:
            if name in (HEAD, "talker.model.norm.weight"):
                shard = "head"
            elif name.startswith("talker.code_predictor."):
                shard = "predictor"
            elif name.startswith("speaker_encoder."):
                shard = "speaker"
            else:
                shard = "rest"
        else:
            shard = name.partition(".")[0]
            if shard not in ("encoder", "decoder"):
                raise ValueError(f"unexpected tokenizer tensor: {name}")
        shards[f"{shard}.safetensors"].append(name)
    return manifest, formats, shards


def write_component(out, source, config, common, precision, device, get_gram=None):
    """Round a shard at a time, recording every original parameter and buffer in its own index."""
    source_ckpt = Checkpoint(source, "")
    manifest, formats, partitions = plan(config, source_ckpt, precision)
    manifest.update(common)
    out.mkdir(exist_ok=True)
    index = {}
    for shard, names in sorted(partitions.items()):
        weights, preps = {}, {}
        for name in names:
            value = source_ckpt.get(name)
            if value.is_floating_point():
                value = value.bfloat16()
            if (fmt := formats.get(name)) is not None:
                prep = None
                if fmt == "bfp4":
                    layer, projection = name[len(TALKER) :].removesuffix(".weight").split(".", 1)
                    site = PROJECTIONS[projection].site
                    if site not in preps:
                        h = get_gram(f"{layer}.{site}").to(device)
                        with torch.device(device):
                            preps[site] = gptq_prep(h, True, 0.1)
                    prep = preps[site]
                with torch.device(device):
                    rounded = round_matrix(value.to(device).float(), fmt, prep, "exp", "rtn")
                    value = matrix(name.removesuffix(".weight"), rounded, fmt)[name].cpu()
            weights[name] = value
            index[name] = shard
        write_tensors(out / shard, weights)
    (out / INDEX).write_text(
        json.dumps({"metadata": {"quant4": precision}, "weight_map": index}, indent=1)
    )
    (out / "quant4.json").write_text(json.dumps(manifest, indent=1))
    for filename in (
        "config.json",
        "configuration.json",
        "generation_config.json",
        "vocab.json",
        "merges.txt",
        "tokenizer_config.json",
        "preprocessor_config.json",
        "processor_config.json",
        "special_tokens_map.json",
        "added_tokens.json",
    ):
        if (source / filename).is_file():
            shutil.copy2(source / filename, out / filename)


@torch.inference_mode()
def export_speech(cfg, model_dir, out_dir, precision, device, data_dir, method, bfp8):
    """Write both indexed components atomically. A failed calibration or conversion is retryable."""
    if precision not in ("bfp4", "bfp8") or method != "exp" or bfp8 != "rtn":
        raise ValueError("Qwen3-TTS precisions are bfp4 (GPTQ exp) and bfp8 (nearest)")
    source = Path(model_dir)
    config = json.loads((source / "config.json").read_text())
    codec = source / "speech_tokenizer"
    codec_config = json.loads((codec / "config.json").read_text())
    if (
        config.get("model_type") != "qwen3_tts"
        or config.get("tokenizer_type") != "qwen3_tts_tokenizer_12hz"
        or codec_config.get("model_type") != config["tokenizer_type"]
    ):
        raise NotImplementedError("expected Qwen3-TTS with its 12 Hz tokenizer")
    revision = cfg["model"]["revision"]
    metadata = source / ".cache/huggingface/download/config.json.metadata"
    if metadata.exists() and metadata.read_text().splitlines()[0] != revision:
        raise ValueError(f"{source}: source revision differs from {revision}")
    with (codec / "model.safetensors").open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != TOKENIZER_SHA256:
        raise ValueError(f"speech tokenizer SHA-256 is {digest}, expected {TOKENIZER_SHA256}")
    set_tf32(device, False)
    common = dict(
        model=cfg["model"]["name"],
        source_revision=revision,
        variant=precision,
        speech_tokenizer_sha256=digest,
        rounding={"method": "rtn", "tf32": False},
        calibration=None,
    )
    get_gram = None
    with _staged_output(out_dir, ()) as out, ExitStack() as resources:
        tokenizer = text_tokenizer(source, out / "tokenizer.json")
        if precision == "bfp4":
            from .speech_calibration import calibrate

            scratch = resources.enter_context(TemporaryDirectory(dir=out))
            trace, common["calibration"] = calibrate(
                source,
                cfg,
                Path(data_dir) if data_dir else data.default_dir(),
                tokenizer,
                device,
                Path(scratch),
            )
            get_gram = resources.enter_context(safe_open(trace, "pt")).get_tensor
            common["rounding"].update(
                method="exp", damp=0.1, exponent_offsets=[-1, 0], formats=["bfp4"], bfp8="rtn"
            )
        write_component(out, source, config, common, precision, device, get_gram)
        write_component(
            out / "speech_tokenizer",
            codec,
            codec_config,
            {**common, "rounding": {"method": "rtn", "tf32": False}},
            precision,
            device,
        )
    print(f"{out_dir}: {precision}, talker, code predictor and 12 Hz tokenizer")
    return Path(out_dir)
