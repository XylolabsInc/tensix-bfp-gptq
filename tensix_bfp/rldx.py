# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Pack the GR-1 policy's matrices as Tensix tiles, including its patch and motion convolutions."""

import json
import shutil
from fnmatch import fnmatchcase
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from . import packed
from .bfp import quantize

LANGUAGE = "backbone.qwen_model.model.language_model."
VISUAL = "backbone.qwen_model.model.visual."
LM_HEAD = "backbone.qwen_model.lm_head.weight"
TABLES = {
    LANGUAGE + "embed_tokens.weight",
    VISUAL + "pos_embed.weight",
    "backbone.cog_emb",
    "action_model.position_embedding.weight",
    "action_model.mask_token",
}


def _is_policy_matrix(name, shape):
    """Whether a source parameter shape corresponds to a quantized or promotable matrix."""
    if name == LM_HEAD or name in TABLES or name.endswith((".bias", ".b")) or len(shape) == 1:
        return False
    if name.endswith(".W") and len(shape) == 3:
        return True
    return name.endswith(".weight") and (
        len(shape) == 2 or (len(shape) == 5 and name.startswith(VISUAL))
    )


def policy_matrix(name, value):
    """A weight as [out, in] or [embodiments, out, in], or None for a bf16 parameter."""
    if name in TABLES or name.endswith((".bias", ".b")) or value.ndim == 1:
        return None
    if name.endswith(".W") and value.ndim == 3:
        return value.transpose(-1, -2)
    if name.endswith(".weight"):
        if value.ndim == 2:
            return value
        if value.ndim == 5 and name.startswith(VISUAL):
            return value.flatten(1)
    raise ValueError(f"{name}: unexpected policy parameter of shape {tuple(value.shape)}")


def rounded_matrix(matrix, fmt, device):
    """Round along output channels, preserving a partial last block and zero-padding its tile."""
    rows, cols = matrix.shape[-2:]
    pad_out, pad_in = -rows % packed.TILE, -cols % packed.TILE
    matrices = matrix.reshape(-1, rows, cols)
    rounded = torch.empty((len(matrices), rows + pad_out, cols + pad_in), dtype=torch.bfloat16)
    for i, item in enumerate(matrices):
        # Each input channel has independent blocks. Bound the rounding workspace on the GPU.
        for start in range(0, cols, 1024):
            part = item[:, start : start + 1024].to(device)
            part = torch.nn.functional.pad(part, (0, 0, 0, pad_out))
            rounded[i, :, start : start + part.shape[1]].copy_(quantize(part, fmt))
    if pad_in:
        rounded[:, :, cols:] = 0
    return rounded[0] if matrix.ndim == 2 else rounded


def pack_matrix(matrix, fmt, device):
    """Pack the padded, round-to-nearest matrix with the public tile encoder."""
    return packed.pack_tensor(rounded_matrix(matrix, fmt, device), fmt)


def copy_processor(source, dest):
    """Include only the local backbone configuration, vocabulary and chat template in the export."""
    source = Path(source)
    required = (
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "preprocessor_config.json",
    )
    cfg = json.loads((source / "config.json").read_text())
    if cfg.get("model_type") != "qwen3_vl":
        raise ValueError(f"{source}: expected a Qwen3-VL backbone configuration")
    templates = ("chat_template.jinja", "chat_template.json")
    if not any((source / t).is_file() for t in templates):
        if not json.loads((source / "tokenizer_config.json").read_text()).get("chat_template"):
            raise ValueError(f"{source}: missing the backbone chat template")
    optional = (
        *templates,
        "merges.txt",
        "vocab.json",
        "special_tokens_map.json",
        "added_tokens.json",
        "processor_config.json",
        "video_preprocessor_config.json",
    )
    dest.mkdir()
    for filename in (*required, *(x for x in optional if (source / x).is_file())):
        shutil.copyfile(source / filename, dest / filename)


class CalibratedDecoder:
    """Read the seven calibrated projections per layer and verify each packed record on reuse."""

    def __init__(self, root, names):
        self.root = Path(root)
        self.index = packed.shards(self.root)
        self.records = packed.read_manifest(self.root)["tensors"]
        if names != self.index.keys() or names != self.records.keys():
            raise ValueError("calibration must supply exactly the policy's decoder projections")
        packed._check_shards(self.root, self.index, names)
        self.rounding = json.loads((self.root / "rounding.json").read_text())
        if (
            self.rounding["method"] != "gptq"
            or not self.rounding["calibration_cases"]
            or any(int(case["episode"]) == 999 for case in self.rounding["calibration_cases"])
        ):
            raise ValueError("the GR-1 decoder requires GPTQ calibration outside episode 999")

    def read(self, name, shape):
        rec = self.records[name]
        if (
            rec["format"] != "bfp4"
            or rec["stored_shape"] != list(shape)
            or rec["orientation"] != "transposed"
        ):
            raise ValueError(f"{name}: incompatible calibrated decoder tile record")
        with safe_open(self.root / self.index[name], framework="pt") as handle:
            raw = handle.get_tensor(name)
        if issues := packed.check_tensor(raw, rec):
            raise ValueError(f"{name}: invalid calibrated tiles: {issues}")
        return raw, rec


def export_policy(
    model_dir,
    out_dir,
    variant,
    device,
    projections,
    processor=None,
    bf16=(),
    calibrated_decoder=None,
    decoder_recipe=None,
):
    """Write logical BF16 parameters and public BFP tiles at the selected class formats."""
    if variant not in ("bfp8", "bfp4"):
        raise ValueError(
            "RLDX variants are bfp8 and bfp4; vision, motion and MSAT require bfp8 or bf16"
        )
    src = Path(model_dir)
    config = json.loads((src / "config.json").read_text())
    if config.get("model_type") != "RLDX-1":
        raise ValueError(f"{src}: expected an RLDX-1 checkpoint")
    index = packed.shards(src)
    layers = {
        str(i): {"layer." + k: {"format": variant, "online": False} for k in projections}
        for i in range(config["select_layer"])
    }
    decoder = {f"{LANGUAGE}layers.{i}.{k}.weight" for i, names in layers.items() for k in names}
    packed._check_shards(src, index, decoder | TABLES)
    rounding = {"method": "rtn"}
    calibrated = None
    if calibrated_decoder is not None:
        if variant != "bfp4":
            raise ValueError("calibrated bfloat4_b decoder tiles require the bfp4 variant")
        calibrated = CalibratedDecoder(calibrated_decoder, decoder)
        if decoder_recipe and any(
            calibrated.rounding.get(k) != v for k, v in decoder_recipe.items()
        ):
            raise ValueError("calibrated tiles disagree with the configured GR-1 decoder recipe")
        rounding["decoder"] = calibrated.rounding
    bf16 = tuple(bf16)
    records, global_linears, shapes, weight_map = {}, {}, {}, {}
    shards = sorted(set(index.values()))
    if bf16:
        matrix_names = set()
        for shard in shards:
            with safe_open(src / shard, framework="pt") as handle:
                for name in handle.keys():  # noqa: SIM118
                    if _is_policy_matrix(name, handle.get_slice(name).get_shape()):
                        matrix_names.add(name)
        for pattern in bf16:
            if not any(fnmatchcase(name, pattern) for name in matrix_names):
                raise ValueError(f"no policy matrix matches {pattern!r}")
    with packed._staged_output(out_dir, shards) as out:
        if processor is not None:
            copy_processor(processor, out / "backbone_processor")
        for shard in shards:
            tensors = {}
            with safe_open(src / shard, framework="pt") as handle:
                for name in handle.keys():  # noqa: SIM118
                    if name == LM_HEAD:
                        continue
                    value = handle.get_tensor(name)
                    if value.dtype != torch.bfloat16:
                        raise ValueError(f"{name}: expected bf16, got {value.dtype}")
                    matrix = policy_matrix(name, value)
                    if matrix is None:
                        tensors[name] = value
                    else:
                        if name.startswith(LANGUAGE) and name not in decoder:
                            raise ValueError(f"{name}: unexpected language projection")
                        fmt = variant if name in decoder else "bfp8"
                        if any(fnmatchcase(name, pattern) for pattern in bf16):
                            fmt = "bf16"
                        if fmt == "bf16":
                            tensors[name] = value
                        elif calibrated is not None and name in decoder:
                            tensors[name], records[name] = calibrated.read(name, value.shape)
                        else:
                            tensors[name], records[name] = pack_matrix(matrix, fmt, device)
                        if fmt != "bf16":
                            shapes[name] = list(value.shape)
                        if name not in decoder:
                            global_linears[name] = {"format": fmt}
                        else:
                            suffix = name.removeprefix(LANGUAGE + "layers.").removesuffix(".weight")
                            layer, proj = suffix.split(".", 1)
                            layers[layer][proj]["format"] = fmt
                    weight_map[name] = shard
                save_file(tensors, out / shard, metadata={"format": "pt"})
            print(f"{shard}: {len(tensors)} tensors", flush=True)
        manifest = {
            "model": "RLDX-1.1-FT-GR1",
            "variant": variant,
            "rounding": rounding,
            "layers": layers,
            "global_linears": global_linears,
            "source_shapes": shapes,
        }
        tile_manifest = {
            "format": packed.FORMAT,
            "format_version": packed.FORMAT_VERSION,
            "tile": [packed.TILE] * 2,
            "face": [packed.FACE] * 2,
            "tensors": records,
        }
        for name, data in (
            ("quant4.json", manifest),
            (packed.PACK_JSON, tile_manifest),
            (packed.INDEX, {"metadata": {"quant4": variant}, "weight_map": weight_map}),
        ):
            (out / name).write_text(json.dumps(data, indent=1) + "\n")
        for name in (
            "config.json",
            "LICENSE.md",
            "NOTICE",
            "processor/embodiment_id.json",
            "processor/processor_config.json",
            "processor/statistics.json",
        ):
            (out / name).parent.mkdir(exist_ok=True)
            shutil.copyfile(src / name, out / name)
    print(f"{out_dir}: {len(records)} packed matrices, {len(weight_map)} policy tensors")
    return Path(out_dir)
