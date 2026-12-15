# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Export the pinned Z-Image-Turbo bundle with portable TT-NN tile payloads."""

import fcntl
import hashlib
import json
import math
import shutil
import time
from contextlib import ExitStack
from pathlib import Path
from typing import NamedTuple

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from . import packed
from .bfp import EXP_OFFSETS, quantize
from .gptq import gptq_prep, round_proj

MODEL_ID = "Tongyi-MAI/Z-Image-Turbo"
REVISION = "f332072aa78be7aecdf3ee76d5c247082da564a6"
COMPONENTS = ("tokenizer", "scheduler", "text_encoder", "transformer", "vae")
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt")
TEXT_LIMIT = 512
QKV_ORDER = ("q", "k", "v")
QK_ORDER = "per_head_even_then_odd"
QK_TENSORS = {"attention." + suffix + ".weight" for suffix in ("to_q", "to_k", "norm_q", "norm_k")}
MANIFEST = "manifest.json"
EXPORT_LOCK = ".export.lock"
EXPORT_STAGING = ".zimage-staging"
SHARD_PAYLOAD_LIMIT = 1 << 30

RUNNER_LOAD_CHECKS = {
    "rotary_tables": {
        "text_encoder/rotary.safetensors": {"dtype": "F32", "tensors": ["cos", "sin"]},
        "transformer/rotary.safetensors": {"dtype": "F32", "tensors": ["axis0", "axis1", "axis2"]},
    },
    "qkv_order": {
        "text_encoder/quant4.json": list(QKV_ORDER),
        "transformer/layout.json": list(QKV_ORDER),
    },
    "qk_permutation": {
        "declaration": "transformer/layout.json",
        "qk_order": QK_ORDER,
        "tensor_suffixes": sorted(QK_TENSORS),
        "applied_before_quantization": True,
    },
}

RECIPES = {
    "bfp8": dict.fromkeys(("attn_qkv", "attn_o", "mlp_gate_up", "mlp_down"), "bfp8"),
    "mixed": {"attn_qkv": "bfp8", "attn_o": "bfp8", "mlp_gate_up": "bfp4", "mlp_down": "bfp4"},
}
SCHEDULER = {
    "_class_name": "FlowMatchEulerDiscreteScheduler",
    "num_train_timesteps": 1000,
    "shift": 3.0,
    "use_dynamic_shifting": False,
}
VAE_LAYOUT = {
    "conv_source_layout": "OIHW",
    "conv_prepared_layout": "TILE_LAYOUT",
    "conv_preparer": "ttnn.prepare_conv_weights",
    "activation_layout": "NHWC",
}


class TensorInfo(NamedTuple):
    dtype: str
    shape: tuple[int, ...]

    @property
    def bytes(self):
        return math.prod(self.shape) * {"U8": 1, "BF16": 2, "F32": 4}[self.dtype]


def _read_json(path):
    return json.loads(path.read_bytes())


def _write_json(path, value):
    with path.open("w", encoding="utf-8") as file:
        file.write(json.dumps(value, indent=2) + "\n")


def _file_record(path):
    with path.open("rb") as file:
        return {
            "bytes": path.stat().st_size,
            "sha256": hashlib.file_digest(file, "sha256").hexdigest(),
        }


def _header(file):
    info = {}
    for name in file.keys():  # safe_open validates the header, offsets, and total file length.
        tensor = file.get_slice(name)
        info[name] = TensorInfo(tensor.get_dtype(), tuple(tensor.get_shape()))
    return info


def _source_index(src):
    weight_map, specs = {}, {}
    for path in sorted(src.glob("*.safetensors")):
        with safe_open(path, framework="pt") as file:
            for name, info in _header(file).items():
                if name in weight_map:
                    raise ValueError(f"{src}: duplicate tensor {name}")
                weight_map[name], specs[name] = path.name, info
    if not weight_map:
        raise ValueError(f"{src}: no safetensors weights")
    for index in (packed.INDEX, "diffusion_pytorch_model.safetensors.index.json"):
        path = src / index
        if path.is_file() and _read_json(path).get("weight_map") != weight_map:
            raise ValueError(f"{path}: weight map does not match the source shards")
    return weight_map, specs


def _text_rotary(config):
    width = config["head_dim"]
    lanes = torch.arange(0, width, 2, dtype=torch.float32, device="cpu")
    inv_freq = (config["rope_theta"] ** (lanes / width)).reciprocal()
    rows = torch.arange(TEXT_LIMIT, dtype=torch.float32, device="cpu")
    half = rows[:, None] * inv_freq
    phases = torch.cat((half, half), dim=-1)
    return {"cos": phases.cos(), "sin": phases.sin()}


def _dit_rotary(config):
    tables = {}
    for axis, (width, length) in enumerate(
        zip(config["axes_dims"], config["axes_lens"], strict=True)
    ):
        lanes = torch.arange(0, width, 2, dtype=torch.float64, device="cpu")
        inv_freq = (config["rope_theta"] ** (lanes / width)).reciprocal()
        rows = torch.arange(length, dtype=torch.float64, device="cpu")
        phase = (rows[:, None] * inv_freq).float()
        tables[f"axis{axis}"] = torch.view_as_real(torch.polar(torch.ones_like(phase), phase))
    return tables


def permute_qk(tensor, head_dim):
    """Move adjacent rotary pairs to even lanes then odd lanes, within each output head."""
    heads = tensor.reshape(-1, head_dim, *tensor.shape[1:])
    return torch.cat((heads[:, ::2], heads[:, 1::2]), dim=1).reshape(tensor.shape)


def undo_qk_permutation(tensor, head_dim):
    """Restore adjacent rotary pairs from the exported even-lanes-first order."""
    heads = tensor.reshape(-1, 2, head_dim // 2, *tensor.shape[1:])
    return heads.transpose(1, 2).reshape(tensor.shape)


def layer_names(component, config):
    if component == "text_encoder":
        return [f"model.layers.{i}" for i in range(config["num_hidden_layers"])]
    return [f"layers.{i}" for i in range(config["n_layers"])] + [
        f"{stack}.{i}"
        for stack in ("noise_refiner", "context_refiner")
        for i in range(config["n_refiner_layers"])
    ]


def projection_sites(component, config, projections):
    """Actual module paths sharing one input, keyed by component, block and site."""
    sites = {}
    for block in layer_names(component, config):
        for name, proj in projections.items():
            sites.setdefault(f"{component}.{block}.{proj.site}", []).append(f"{block}.{name}")
    return sites


def _weight_recipe(component, config, variant, projections, mixed):
    rounding = {"method": "rtn"} if mixed is None else mixed.rounding
    quant = {
        "family": "z_image_turbo",
        "variant": variant,
        "default_format": "bf16",
        "rounding": rounding,
    }
    prefix = "model.layers." if component == "text_encoder" else "layers."
    layers, extra = {}, {}
    for block in layer_names(component, config):
        promoted = () if mixed is None else mixed.promotions.get(f"{component}.{block}", ())
        records = {
            name: {"format": "bfp8" if proj.group in promoted else RECIPES[variant][proj.group]}
            for name, proj in projections.items()
        }
        if block.startswith(prefix):
            layers[block.removeprefix(prefix)] = records
        else:
            extra.update({f"{block}.{name}.weight": record for name, record in records.items()})
    layout = {"qkv_order": list(QKV_ORDER)} if component == "text_encoder" else {"extra": extra}
    return {**quant, "layer_prefix": prefix, "layers": layers, **layout}


class MixedExport:
    def __init__(self, quant, hessians, model, source, device, projections):
        from .zimage_calibration import CompletedHessians
        from .zimage_reference import calibration_plan

        required = {
            "damp": 0.1,
            "act_order": True,
            "exponent_offsets": list(EXP_OFFSETS),
            "mixed": RECIPES["mixed"],
        }
        if quant is None or any(quant.get(k) != v for k, v in required.items()):
            raise ValueError("expected the step-5 mixed precision and GPTQ settings")
        self.promotions = quant.get("promotions", {})
        self.hessians = CompletedHessians(hessians)
        self.device = device
        self.sites = {}
        known = set()
        for component, per_layer in projections.items():
            config = _read_json(model / component / "config.json")
            known.update(f"{component}.{block}" for block in layer_names(component, config))
            plan = projection_sites(component, config, per_layer)
            self.sites.update(
                {(component, f"{n}.weight"): key for key, names in plan.items() for n in names}
            )
        if set(self.hessians.done["sites"]) != set(self.sites.values()):
            raise ValueError("calibration receipt does not cover every projection input")
        for key, groups in self.promotions.items():
            if (
                key not in known
                or not isinstance(groups, list)
                or not groups
                or len(groups) != len(set(groups))
                or set(groups) - {"mlp_gate_up", "mlp_down"}
            ):
                raise ValueError(f"{key}: promote only MLP groups in existing blocks")
        if self.hessians.run["source"] != source:
            raise ValueError("mixed export checkpoint differs from the BF16 calibration source")
        self.rounding = {
            "method": "gptq_exp",
            "bfp8": "rtn",
            "damp": quant["damp"],
            "act_order": quant["act_order"],
            "exponent_offsets": quant["exponent_offsets"],
            "bfp4_source_dtype": "bf16",
        }
        self.receipt = {
            "sha256": _file_record(self.hessians.directory / "complete.json")["sha256"],
            "run_sha256": self.hessians.fingerprint,
            "plan": calibration_plan(self.hessians.run),
        }
        self.block = None
        self.preps = {}

    def round(self, component, name, weight):
        site = self.sites[component, name]
        block = site.rsplit(".", 1)[0]
        if block != self.block:
            self.preps.clear()
            self.block = block
            print(f"  GPTQ {block}", flush=True)
        with torch.device(self.device):
            if site not in self.preps:
                matrix = self.hessians.matrix(site, weight.shape[1], self.device)
                self.preps[site] = gptq_prep(
                    matrix, damp=self.rounding["damp"], damp_from_original=True
                )
            source = weight.to(device=self.device, dtype=torch.bfloat16)
            grid = round_proj(source, "bfp4", self.preps[site]).to(
                device="cpu", dtype=torch.bfloat16
            )
            # The exponent search can return -0. Native tile bytes encode only +0.
            return grid.masked_fill_(grid == 0, 0)


def _pack_matrix(weight, fmt, *, on_grid=False):
    grid = weight if on_grid else quantize(weight, fmt).to(torch.bfloat16)
    tiles, record = packed.pack_tensor(grid, fmt)
    if record["bf16_sha256"] != packed.sha256(grid):
        raise ValueError("packed tensor differs from the rounded BF16 grid")
    return tiles, record


def _shard_groups(weights, specs):
    groups, group, size = [], [], 0
    for name in sorted(weights, key=lambda name: (weights[name], name)):
        nbytes = specs[name].bytes
        if group and size + nbytes > SHARD_PAYLOAD_LIMIT:
            groups.append(group)
            group, size = [], 0
        group.append(name)
        size += nbytes
    return [*groups, group]


def _storage_specs(source, formats):
    specs = {}
    for name, source_spec in source.items():
        shape = source_spec.shape
        if source_spec.dtype not in ("BF16", "F32", "F16"):
            raise ValueError(f"{name}: expected a floating-point source tensor")
        if name in formats:
            if len(shape) != 2 or any(side < packed.TILE or side % packed.TILE for side in shape):
                raise ValueError(f"{name}: expected a tile-aligned [out,in] matrix, got {shape}")
            shape = (math.prod(shape) // packed.TILE**2, packed.TILE_BYTES[formats[name]])
            specs[name] = TensorInfo("U8", shape)
        else:
            specs[name] = TensorInfo("BF16", shape)
    return specs


def _write_shards(src, dst, weights, specs, formats, permuted, head_dim, mixed):
    groups = _shard_groups(weights, specs)
    out_weights, records = {}, {}
    for i, group in enumerate(groups, 1):
        shard = "model.safetensors"
        if len(groups) > 1:
            shard = f"model-{i:05d}-of-{len(groups):05d}.safetensors"
        with ExitStack() as stack:
            inputs = {
                name: stack.enter_context(safe_open(src / name, framework="pt"))
                for name in sorted({weights[name] for name in group})
            }
            tensors = {}
            for name in group:
                weight = inputs[weights[name]].get_tensor(name)
                if name in permuted:
                    weight = permute_qk(weight, head_dim)
                if name in formats:
                    try:
                        fmt = formats[name]
                        if fmt == "bfp4":
                            weight = mixed.round(src.name, name, weight)
                        tensors[name], records[name] = _pack_matrix(
                            weight, fmt, on_grid=fmt == "bfp4"
                        )
                    except ValueError as exc:
                        raise ValueError(f"{name}: {exc}") from exc
                else:
                    tensors[name] = weight.to(torch.bfloat16).contiguous()
                out_weights[name] = shard
            save_file(tensors, dst / shard, metadata={"format": "pt"})
            with safe_open(dst / shard, framework="pt") as file:
                if _header(file) != {name: specs[name] for name in group}:
                    raise ValueError(
                        f"{dst / shard}: written tensor headers differ from the export"
                    )
                for name, tensor in tensors.items():
                    written = file.get_tensor(name)
                    if not torch.equal(
                        written.reshape(-1).view(torch.uint8), tensor.reshape(-1).view(torch.uint8)
                    ):
                        raise ValueError(f"{dst / shard}: {name} differs from the export")
            del tensors, weight
        print(f"  verified {shard} ({len(group)} tensors)", flush=True)
    index = {
        "metadata": {"total_size": sum(info.bytes for info in specs.values())},
        "weight_map": out_weights,
    }
    _write_json(dst / packed.INDEX, index)
    if _read_json(dst / packed.INDEX) != index:
        raise ValueError(f"{dst / packed.INDEX}: index readback differs from the export")
    return out_weights, records


def _write_weights(src, dst, component, variant, projections, mixed):
    config = _read_json(src / "config.json")
    weights, source_specs = _source_index(src)
    quant, rotary, layout, permuted, head_dim = None, None, None, set(), None
    if component == "vae":
        weights = {name: shard for name, shard in weights.items() if name.startswith("decoder.")}
        if config.get("use_post_quant_conv"):
            raise ValueError("Z-Image-Turbo v1 expects a VAE without post_quant_conv")
        required = {"decoder.conv_in.weight", "decoder.conv_out.weight"}
        layout = VAE_LAYOUT
    else:
        quant = _weight_recipe(component, config, variant, projections[component], mixed)
        if component == "text_encoder":
            weights = {name: shard for name, shard in weights.items() if name.startswith("model.")}
            required = {"model.embed_tokens.weight", "model.norm.weight"}
            rotary = _text_rotary(config)
        else:
            head_dim, remainder = divmod(config["dim"], config["n_heads"])
            if remainder or head_dim != sum(config["axes_dims"]) or head_dim % 2:
                raise ValueError("DiT rotary widths must cover each attention head")
            blocks = layer_names(component, config)
            permuted = {f"{block}.{suffix}" for block in blocks for suffix in QK_TENSORS}
            required = permuted | {"x_pad_token", "cap_pad_token"}
            for name in sorted(permuted & source_specs.keys()):
                want = (head_dim,) if ".norm_" in name else (config["dim"], config["dim"])
                if source_specs[name].shape != want:
                    raise ValueError(f"{name}: expected source shape {want}")
            rotary = _dit_rotary(config)
            layout = {"qkv_order": list(QKV_ORDER), "qk_order": QK_ORDER}
    if missing := required - weights.keys():
        raise ValueError(f"{src}: missing required tensors {sorted(missing)}")

    formats = dict(packed.declared_tensors(quant, weights)) if quant is not None else {}
    specs = _storage_specs({name: source_specs[name] for name in weights}, formats)
    out_weights, records = _write_shards(
        src, dst, weights, specs, formats, permuted, head_dim, mixed
    )
    shutil.copyfile(src / "config.json", dst / "config.json")
    if quant is not None:
        _write_json(dst / "quant4.json", quant)
        _write_json(
            dst / packed.PACK_JSON,
            {
                "format": packed.FORMAT,
                "format_version": packed.FORMAT_VERSION,
                "tile": [packed.TILE, packed.TILE],
                "face": [packed.FACE, packed.FACE],
                "tensors": records,
            },
        )
        declared = dict(packed.declared_tensors(_read_json(dst / "quant4.json"), out_weights))
        readback = packed.read_manifest(dst)["tensors"]
        if readback != records or declared != {
            name: rec["format"] for name, rec in records.items()
        }:
            raise ValueError(f"{dst}: format declarations or packed tensor records differ")
    if rotary is not None:
        path = dst / "rotary.safetensors"
        save_file(rotary, path)
        with safe_open(path, framework="pt") as file:
            expected = {name: TensorInfo("F32", tuple(t.shape)) for name, t in rotary.items()}
            if _header(file) != expected:
                raise ValueError(f"{path}: rotary tensor headers differ from the export")
    if layout is not None:
        _write_json(dst / "layout.json", layout)
    return len(records)


def _write_component(src, dst, component, variant, projections, mixed):
    if component == "tokenizer":
        template = _read_json(src / "tokenizer_config.json").get("chat_template")
        if not isinstance(template, str) or not template.strip():
            raise ValueError(f"{src}: expected an inline tokenizer chat template")
        for name in TOKENIZER_FILES:
            shutil.copyfile(src / name, dst / name)
        return 0
    if component == "scheduler":
        config = _read_json(src / "scheduler_config.json")
        if any(config.get(key) != value for key, value in SCHEDULER.items()):
            raise ValueError(f"{src}: expected the fixed-shift Z-Image-Turbo scheduler")
        _write_json(
            dst / "scheduler_config.json",
            {**SCHEDULER, "schedule_version": "fixed-shift-inclusive-zero-v1"},
        )
        return 0
    return _write_weights(src, dst, component, variant, projections, mixed)


def _verified_prefix(dst, config):
    """Check published files before continuing an interrupted export."""
    entries = {path.name for path in dst.iterdir()} - {EXPORT_LOCK, EXPORT_STAGING}
    if not entries:
        return {}, 0
    components = entries - {"config.json", MANIFEST}
    count = len(components)
    if components != set(COMPONENTS[:count]) or "config.json" not in entries:
        raise FileExistsError(f"{dst}: expected a new directory or a matching Z-Image export")
    stored = _read_json(dst / "config.json")
    if stored != config:
        changed = sorted(k for k in stored.keys() | config.keys() if stored.get(k) != config.get(k))
        raise FileExistsError(f"{dst}: export receipt differs in {', '.join(changed)}")
    if MANIFEST not in entries and not components:
        return {}, 0
    manifest = _read_json(dst / MANIFEST)
    if manifest.get("schema_version") != 1 or not isinstance(manifest.get("files"), dict):
        raise ValueError(f"{dst / MANIFEST}: expected a schema v1 file manifest")
    recorded = manifest["files"]
    files = {}
    for component in COMPONENTS[:count]:
        folder = dst / component
        marker = folder / "COMPLETE"
        if not marker.is_file() or marker.stat().st_size:
            raise ValueError(f"{marker}: expected an empty marker")
        for path in sorted(folder.iterdir()):
            key = f"{component}/{path.name}"
            if _file_record(path) != recorded.get(key):
                raise ValueError(f"{key}: file size or SHA-256 differs")
            files[key] = recorded[key]
        if {key for key in recorded if key.startswith(f"{component}/")} - files.keys():
            raise ValueError(f"{folder}: files in the manifest are missing")
        print(f"Verified existing {component}/COMPLETE", flush=True)
    return files, count


@torch.inference_mode()
def export_zimage(
    model_dir,
    out_dir,
    variant,
    device,
    text_projections,
    dit_projections,
    *,
    source_revision=None,
    hessians=None,
    quant=None,
):
    """Write and verify one native bundle, publishing each component in load order."""
    from .zimage_reference import run_fingerprint, runtime_receipt, source_receipt

    if variant not in RECIPES:
        raise ValueError(f"unknown Z-Image-Turbo recipe {variant!r}")
    if variant == "mixed" and hessians is None:
        raise ValueError("Z-Image-Turbo mixed requires GPTQ calibration (--hessians)")
    if variant == "bfp8" and hessians is not None:
        raise ValueError("Z-Image-Turbo bfp8 does not use --hessians")
    if torch.device(device).type not in (("cpu", "cuda") if variant == "mixed" else ("cpu",)):
        raise ValueError("use cpu for BFP8 and cpu or cuda for the mixed export")
    if source_revision not in (None, REVISION, REVISION[:8]):
        raise ValueError(f"Z-Image-Turbo export is pinned to {REVISION}")

    src, dst = Path(model_dir), Path(out_dir)
    source = source_receipt(src)
    projections = {"text_encoder": text_projections, "transformer": dit_projections}
    mixed = None
    if variant == "mixed":
        mixed = MixedExport(quant, hessians, src, source, device, projections)
    config = {
        "model_type": "z_image_turbo",
        "schema_version": 1,
        "source": {
            "model_id": MODEL_ID,
            "model_revision": REVISION,
            "files_sha256": run_fingerprint(source["files"]),
            "diffusers": "0.36.0",
            "transformers": "4.57.1",
            "tt_metal": "0.83.0",
        },
        "components": dict(zip(COMPONENTS, COMPONENTS)),
        "precision_recipe": variant,
        "rng_version": "philox4x32-10-box-muller-v1",
        "max_text_positions": TEXT_LIMIT,
        "supported_shapes": [{"width": side, "height": side} for side in (256, 1024)],
        "file_manifest": MANIFEST,
        "runner_load_checks": RUNNER_LOAD_CHECKS,
        "export_runtime": runtime_receipt(
            device, "export", "zimage", "bfp", "packed", "gptq", "zimage_calibration"
        ),
    }
    if mixed is not None:
        config["calibration"] = mixed.receipt
        config["promotions"] = mixed.promotions
    dst.mkdir(parents=True, exist_ok=True)
    with (dst / EXPORT_LOCK).open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        staging = dst / EXPORT_STAGING
        if staging.exists():
            shutil.rmtree(staging)
        staging.mkdir()
        try:
            _publish_components(src, dst, staging, config, projections, mixed)
        finally:
            shutil.rmtree(staging)
    return dst


def _publish_components(src, dst, staging, config, projections, mixed):
    start = time.monotonic()
    files, completed = _verified_prefix(dst, config)
    if not (dst / "config.json").exists():
        pending = staging / "config.json"
        _write_json(pending, config)
        pending.replace(dst / "config.json")
    checked = 0
    empty = {"bytes": 0, "sha256": hashlib.sha256(b"").hexdigest()}
    for component in COMPONENTS[completed:]:
        print(f"Exporting {component}", flush=True)
        stage = staging / component
        stage.mkdir()
        count = _write_component(
            src / component,
            stage,
            component,
            config["precision_recipe"],
            projections,
            mixed,
        )
        entries = {path.name: _file_record(path) for path in sorted(stage.iterdir())}
        files.update({f"{component}/{name}": record for name, record in entries.items()})
        files[f"{component}/COMPLETE"] = empty
        pending = staging / MANIFEST
        _write_json(pending, {"schema_version": 1, "files": files})
        readback = _read_json(pending)["files"]
        for name in entries:
            if _file_record(stage / name) != readback[f"{component}/{name}"]:
                raise ValueError(f"{component}/{name}: file size or SHA-256 differs")
        marker = stage / "COMPLETE"
        marker.touch(exist_ok=False)
        if _file_record(marker) != readback[f"{component}/COMPLETE"]:
            raise ValueError(f"{component}/COMPLETE: expected an empty marker")
        pending.replace(dst / MANIFEST)
        stage.rename(dst / component)
        checked += count
        nbytes = sum(record["bytes"] for record in entries.values())
        print(
            f"{component}/COMPLETE: {nbytes} bytes, {len(entries) + 1} files, "
            f"{count} exact matrix round trips",
            flush=True,
        )
    print(f"Verified {checked} matrix round trips in {time.monotonic() - start:.2f} s", flush=True)
    print(f"manifest SHA-256 {_file_record(dst / MANIFEST)['sha256']}", flush=True)
