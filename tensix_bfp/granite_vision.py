# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Granite-Embedding-748M-Vision-R2 BFP exporter (ModernBERT text encoder, SigLIP2 NaFlex vision
tower and window Q-Former connector).

Calibrates every 2D linear weight of the three towers onto exact block-16 `bfloat8_b` or
`bfloat4_b` grids with the data-free shift search and Spectral-Gram coordinate descent that the
GR00T and Kandinsky exporters use (strict per-block acceptance against round to nearest). Keeps
the token and position tables, the patch projection, norms, biases, the learned queries and the
newline row in BF16. The Sentence Transformers head (`2_Dense`) is rounded to the BF16 grid so
the runner packs it exactly. The upstream code, tokenizer, processor and module files are copied
so transformers and Sentence Transformers read the export as they read the original.
"""

import hashlib
import json
import re
import shutil
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .gr00t import DEFAULT_SHIFTS, DEFAULT_SWEEPS, _summarize, calibrate_matrix

VARIANTS = ("bfp8", "bfp4")
MODEL_TYPE = "modernvbertr2_granite_naflex_qformer"

_LINEAR_RE = re.compile(
    r"^(?:"
    r"text_model\.layers\.\d+\.(?:attn\.(?:Wqkv|Wo)|mlp\.(?:Wi|Wo))"
    r"|vision_model\.encoder\.layers\.\d+\.(?:self_attn\.(?:q_proj|k_proj|v_proj|out_proj)"
    r"|mlp\.(?:fc1|fc2))"
    r"|connector\.qformer\.encoder\.layer\.\d+\.(?:"
    r"(?:attention|crossattention)\.(?:attention\.(?:query|key|value)|output\.dense)"
    r"|intermediate_query\.dense|output_query\.dense)"
    r"|connector\.out_linear"
    r")\.weight$"
)

# Everything beside the weights that transformers and Sentence Transformers read.
COPY_FILES = (
    "config.json",
    "config_sentence_transformers.json",
    "configuration_modernvbert_granite_naflex_qformer.py",
    "modeling_modernvbert_granite_naflex_qformer.py",
    "processing_modernvbert_granite_naflex_qformer.py",
    "siglip2_local.py",
    "query_preprocessing.py",
    "joint_encoder.py",
    "modules.json",
    "processor_config.json",
    "sentence_bert_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "LICENSE",
    "README.md",
    "1_Pooling/config.json",
    "2_Dense/config.json",
    "3_MultiVectorMask/config.json",
    "4_Normalize/config.json",
    "5_Normalize/config.json",
)

# The runner's text embedding: the normalized CLS row, truncatable (Matryoshka) to 128.
EMBEDDING = {
    "version": 1,
    "pooling": "cls",
    "dimensions": 768,
    "min_dimensions": 128,
    "reduction": "prefix",
    "multi_vector_dimensions": 128,
}


def classify_matrix(name):
    """Whether name is a calibrated linear weight of the text, vision or Q-Former towers."""
    return _LINEAR_RE.match(name) is not None


def _block(name):
    """The quant4.json layer key: a tower and block number, or the connector."""
    parts = name.split(".")
    if parts[0] == "text_model":
        return f"text.{parts[2]}", ".".join(parts[3:-1])
    if parts[0] == "vision_model":
        return f"vision.{parts[3]}", ".".join(parts[4:-1])
    if parts[1] == "qformer":
        return f"qformer.{parts[4]}", ".".join(parts[5:-1])
    return "connector", ".".join(parts[1:-1])


def _write_manifest(out_dir):
    lines = []
    for p in sorted(out_dir.rglob("*")):
        if p.is_file() and p.name != "MANIFEST":
            digest = hashlib.sha256(p.read_bytes()).hexdigest()
            lines.append(f"{digest}  {p.relative_to(out_dir).as_posix()}")
    (out_dir / "MANIFEST").write_text("\n".join(lines) + "\n", encoding="utf-8")


def export_granite_vision(cfg, model_dir, out_dir, variant="bfp8", device="cpu"):
    """Calibrate the linear layers of a Granite-Embedding-748M-Vision-R2 checkpoint."""
    if variant not in VARIANTS:
        raise ValueError(f"granite_vision variants are {VARIANTS}, got {variant!r}")
    src, out = Path(model_dir), Path(out_dir)
    config = json.loads((src / "config.json").read_text(encoding="utf-8"))
    if config.get("model_type") != MODEL_TYPE:
        raise ValueError(f"{src}: expected model_type {MODEL_TYPE!r}")
    if not (src / "model.safetensors").is_file():
        raise FileNotFoundError(f"{src}: missing model.safetensors")
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out}: the output directory is not empty")
    out.mkdir(parents=True, exist_ok=True)

    qcfg = cfg.get("quant", {})
    shifts = tuple(qcfg.get("shifts", DEFAULT_SHIFTS))
    sweeps = int(qcfg.get("sweeps", DEFAULT_SWEEPS))
    damp = float(qcfg.get("damp", 0.01))

    layers, formats, records, tensors = {}, {}, [], {}
    t0 = time.monotonic()
    torch.set_grad_enabled(False)
    with safe_open(str(src / "model.safetensors"), framework="pt") as handle:
        for name in handle.keys():  # noqa: SIM118
            value = handle.get_tensor(name)
            if classify_matrix(name) and value.ndim == 2:
                q, metrics = calibrate_matrix(
                    value.to(device), variant, shifts=shifts, sweeps=sweeps, damp=damp
                )
                tensors[name] = q.cpu().contiguous()
                records.append(metrics)
                formats[name] = variant
                block, proj = _block(name)
                layers.setdefault(block, {})[proj] = {"format": variant, "online": False}
            else:
                tensors[name] = value.to(torch.bfloat16).contiguous()
    save_file(tensors, str(out / "model.safetensors"), metadata={"format": "pt"})

    for fname in COPY_FILES:
        if (src / fname).is_file():
            (out / fname).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src / fname, out / fname)
    dense = src / "2_Dense" / "model.safetensors"
    if dense.is_file():
        with safe_open(str(dense), framework="pt") as handle:
            head = {k: handle.get_tensor(k).to(torch.bfloat16).contiguous() for k in handle.keys()}  # noqa: SIM118
        (out / "2_Dense").mkdir(exist_ok=True)
        save_file(head, str(out / "2_Dense" / "model.safetensors"), metadata={"format": "pt"})

    manifest = {
        "model": cfg["model"]["name"],
        "family": "granite_vision",
        "variant": variant,
        "layers": layers,
        "formats": formats,
        "quantized_tensors": len(records),
        "rounding": {
            "method": "spectral_gram_cd",
            "shifts": list(shifts),
            "sweeps": sweeps,
            "damp": damp,
        },
    }
    report = {
        "model": cfg["model"]["name"],
        "upstream": cfg["model"].get("upstream", "ibm-granite/granite-embedding-748m-vision-r2"),
        "variants": {
            variant: {"overall": _summarize(records), "wall_s": round(time.monotonic() - t0, 2)}
        },
    }
    (out / "quant4.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (out / "quant_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (out / "embedding.json").write_text(json.dumps(EMBEDDING, indent=2) + "\n", encoding="utf-8")
    _write_manifest(out)
    return out
