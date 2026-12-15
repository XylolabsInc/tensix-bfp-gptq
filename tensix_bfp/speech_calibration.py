# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Collect Qwen3-TTS projection Gram matrices with the offline float32 speech reference.

TENSIX_SPEECH_ORACLE_PYTHON selects the Python with qwen-tts 0.1.1 and transformers 4.57.3.
The quantizer stays in its own environment. Only input IDs, provenance and Grams cross the
process boundary. Temporary files live beside the staged export.
"""

import hashlib
import json
import os
import subprocess
import sys
from contextlib import ExitStack
from importlib.metadata import version
from pathlib import Path


def windows(cfg, directory, tokenizer):
    """Verify each extract's bytes before selecting its first 4,096 plain text token IDs."""
    calib = cfg["calib"]
    if (calib["texts"], calib["tokens"], calib["seq"]) != (["calib_en", "calib2_en"], 8192, 64):
        raise ValueError("speech calibration requires two ordered English extracts of 4096 IDs")
    rows = []
    for name in calib["texts"]:
        raw = (directory / f"{name}.txt").read_bytes()
        if hashlib.sha256(raw).hexdigest() != calib["sha256"][name]:
            raise ValueError(f"calibration SHA-256 mismatch: {name}")
        ids = tokenizer.encode(raw.decode("utf-8"), add_special_tokens=False)
        if hasattr(ids, "ids"):  # the serialized tokenizers backend
            ids = ids.ids
        if len(ids) < 4096:
            raise ValueError(f"{name} contains only {len(ids)} tokens")
        rows.extend(ids[i : i + 64] for i in range(0, 4096, 64))
    return rows


def request_for(source, cfg, directory, tokenizer, device):
    """Bind the verified calibration windows to the source weights of this specific variant."""
    rows = windows(cfg, directory, tokenizer)
    with (source / "model.safetensors").open("rb") as weights:
        digest = hashlib.file_digest(weights, "sha256").hexdigest()
    return {
        "weight_sha256": digest,
        "source": str(source.resolve()),
        "revision": cfg["model"]["revision"],
        "device": device,
        "windows": rows,
        "sha256": cfg["calib"]["sha256"],
        "order": cfg["calib"]["texts"],
    }


def calibrate(source, cfg, directory, tokenizer, device, work):
    """Run the oracle here, or accept its checked Gram trace on stdin from a separate host."""
    from safetensors import safe_open

    request = request_for(source, cfg, directory, tokenizer, device)
    trace = work / "grams.safetensors"
    config = json.loads((source / "config.json").read_bytes())
    tc = config["talker_config"]
    width = tc["hidden_size"]
    attention = tc["num_attention_heads"] * tc["head_dim"]
    sites = {"in": width, "mlp": width, "o": attention, "down": tc["intermediate_size"]}
    if os.environ.get("TENSIX_SPEECH_CALIBRATION_STDIN") == "1":
        payload = tc["num_hidden_layers"] * 4 * sum(n**2 for n in sites.values())
        with trace.open("wb") as out:
            for _ in range((payload + 2**20) // (2**20) + 2):
                chunk = sys.stdin.buffer.read(2**20)
                if not chunk:
                    break
                out.write(chunk)
            else:
                raise ValueError("oversize speech calibration trace")
    else:
        (work / "request.json").write_text(json.dumps(request))
        subprocess.run(
            [os.environ.get("TENSIX_SPEECH_ORACLE_PYTHON", sys.executable), __file__, str(work)],
            check=True,
            env={**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
        )
    with safe_open(trace, "pt") as f:
        provenance = json.loads(f.metadata()["calibration"])
        required = {f"{i}.{s}": n for i in range(tc["num_hidden_layers"]) for s, n in sites.items()}
        if set(f.keys()) != required.keys():
            raise ValueError("speech calibration trace has missing or unexpected projection groups")
        for key, n in required.items():
            matrix = f.get_slice(key)
            if matrix.get_dtype() != "F32" or matrix.get_shape() != [n, n]:
                raise ValueError(f"invalid float32 Gram matrix for {key}")
    expected = {
        "model_revision": request["revision"],
        "weight_sha256": request["weight_sha256"],
        "text_sha256": request["sha256"],
        "window_ids_sha256": window_digest(request),
        "qwen_tts": "0.1.1",
        "transformers": "4.57.3",
        "tokens_per_text": 4096,
        "seq": 64,
        "max_new_tokens": 65,
        "do_sample": False,
        "subtalker_dosample": False,
        "languages": ["english"],
        "texts": request["order"],
        "dtype": "float32",
        "alignment": "staggered" if config["tts_model_type"] == "base" else "full",
        "conditioning": {
            "base": "x-vector-only",
            "custom_voice": "ryan",
            "voice_design": "Read in a clear, even voice.",
        }[config["tts_model_type"]],
    }
    if config["tts_model_type"] == "base":
        expected["reference_revision"] = "85e237c12c027371202489a0ec509ded67b5e4b5"
        audio_hash = provenance.get("reference_audio_sha256", "")
        if len(audio_hash) != 64 or any(c not in "0123456789abcdef" for c in audio_hash):
            raise ValueError("Base speech calibration requires the canonical reference audio hash")
    if any(provenance.get(k) != value for k, value in expected.items()):
        raise ValueError("speech calibration trace does not match this source and recipe")
    return trace, provenance


def window_digest(request):
    return hashlib.sha256(json.dumps(request["windows"]).encode()).hexdigest()


def collect(work):
    """Replay valid prompt and completed-frame rows, measuring each shared projection input once."""
    for package, pin in (("qwen-tts", "0.1.1"), ("transformers", "4.57.3")):
        if version(package) != pin:
            raise RuntimeError(f"speech oracle needs {package}=={pin}")
    import torch
    from qwen_tts import Qwen3TTSModel
    from safetensors.torch import save_file

    req = json.loads((work / "request.json").read_text())
    source, device = Path(req["source"]), req["device"]
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    opts = dict(do_sample=False, subtalker_dosample=False, max_new_tokens=65, languages=["english"])
    provenance = dict(
        model_revision=req["revision"],
        weight_sha256=req["weight_sha256"],
        window_ids_sha256=window_digest(req),
        text_sha256=req["sha256"],
        texts=req["order"],
        tokens_per_text=4096,
        seq=64,
        window_order="consecutive, ascending within each extract",
        qwen_tts="0.1.1",
        transformers="4.57.3",
        dtype="float32",
        **opts,
    )

    def load(path):
        wrapper = Qwen3TTSModel.from_pretrained(
            str(path),
            device_map=device,
            dtype=torch.float32,
            attn_implementation="sdpa",
            local_files_only=True,
        )
        wrapper.model.eval()
        return wrapper

    def ids(seq):
        return torch.tensor([seq], device=device, dtype=torch.long)

    def wrapped(window, tokenizer):
        header = tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
        trailer = tokenizer.encode("<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False)
        return [ids(header + window + trailer)]

    wrapper = load(source)
    model = wrapper.model
    tokenizer = wrapper.processor.tokenizer
    voice = model.config.tts_model_type
    opts["non_streaming_mode"] = voice != "base"
    provenance["alignment"] = "full" if voice != "base" else "staggered"
    if voice == "base":
        ref_source = source.parent / "Qwen3-TTS-12Hz-0.6B-CustomVoice"
        ref = load(ref_source)
        ref_codes, _ = ref.model.generate(
            input_ids=wrapped(req["windows"][0], ref.processor.tokenizer),
            **{**opts, "non_streaming_mode": True},
            speakers=["ryan"],
        )
        wavs, rate = ref.model.speech_tokenizer.decode([{"audio_codes": ref_codes[0]}])
        audio = wavs[0].astype("<f4")
        speaker = model.extract_speaker_embedding(audio=audio, sr=rate)
        opts["voice_clone_prompt"] = dict(
            ref_spk_embedding=[speaker], ref_code=None, x_vector_only_mode=[True], icl_mode=[False]
        )
        provenance.update(
            conditioning="x-vector-only",
            reference_samples=len(audio),
            reference_audio_sha256=hashlib.sha256(audio.tobytes()).hexdigest(),
            reference_revision="85e237c12c027371202489a0ec509ded67b5e4b5",
        )
        del ref
    elif voice == "custom_voice":
        opts["speakers"] = ["ryan"]
        provenance["conditioning"] = "ryan"
    elif voice == "voice_design":
        instruct = "Read in a clear, even voice."
        opts["instruct_ids"] = [
            ids(
                tokenizer.encode(
                    f"<|im_start|>user\n{instruct}<|im_end|>\n", add_special_tokens=False
                )
            )
        ]
        provenance["conditioning"] = instruct
    else:
        raise NotImplementedError(voice)

    stack = model.talker.model
    grams, counts = {}, {}
    sites = {
        "in": "self_attn.q_proj",
        "o": "self_attn.o_proj",
        "mlp": "mlp.gate_proj",
        "down": "mlp.down_proj",
    }

    def measure(key):
        def hook(_module, args):
            x = args[0].reshape(-1, args[0].shape[-1]).float()
            product = x.T @ x
            if key not in grams:
                grams[key] = product.double()
                counts[key] = len(x)
            else:
                grams[key].add_(product)
                counts[key] += len(x)

        return hook

    batch = 8
    for start in range(0, len(req["windows"]), batch):
        group = req["windows"][start : start + batch]
        inputs = []

        def capture(_module, _args, kwargs):
            inputs.append(kwargs["inputs_embeds"].detach())

        options = {
            key: val * len(group) if isinstance(val, list) else val for key, val in opts.items()
        }
        if "voice_clone_prompt" in opts:
            options["voice_clone_prompt"] = {
                key: val * len(group) if isinstance(val, list) else val
                for key, val in opts["voice_clone_prompt"].items()
            }
        with stack.register_forward_pre_hook(capture, with_kwargs=True):
            codes, _ = model.generate(
                input_ids=[wrapped(w, tokenizer)[0] for w in group], **options
            )
        with ExitStack() as hooks:
            for layer, block in enumerate(stack.layers):
                for site, path in sites.items():
                    hooks.enter_context(
                        block.get_submodule(path).register_forward_pre_hook(
                            measure(f"{layer}.{site}")
                        )
                    )
            for j, frames in enumerate(codes):
                rows = torch.cat([x[j : j + 1] for x in inputs[: 1 + len(frames)]], dim=1)
                stack(inputs_embeds=rows, use_cache=False)
        print(f"calibrated {start + len(group)}/{len(req['windows'])} windows", flush=True)
    provenance["valid_rows"] = counts["0.in"]
    provenance["utterances_per_batch"] = batch
    save_file(
        {k: (h / counts[k]).float().cpu() for k, h in grams.items()},
        work / "grams.safetensors",
        metadata={"calibration": json.dumps(provenance)},
    )


if __name__ == "__main__":
    import torch

    with torch.inference_mode():
        collect(Path(sys.argv[1]))
