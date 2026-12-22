# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Export Inkling-2 and Varloop text weights as sharded safetensors on the Tensix BFP grids."""

import hashlib
import json
import math
import re
import shutil
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .bfp import bfp_search

INKLING_FORMAT = "inkling-upload-grid-v1"
VARLOOP_FORMAT = "varloop-upload-grid-v1"
_LAYER_QUERY_FORMATS = (VARLOOP_FORMAT, "tess-upload-grid-v1")
_ATTN_QUERY = "attn_res.attn_queries."
_MLP_QUERY = "attn_res.mlp_queries."

_FP4_E2M1_MAGNITUDES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)
_FP8_DTYPES = (torch.float8_e4m3fn, torch.float8_e5m2)
_EXPERT_NAMES = {
    "mlp.experts.w13_weight": "mlp.experts.gate_up",
    "mlp.experts.w2_weight": "mlp.experts.down",
}
_EXPERT_COMPANIONS = ("_scale", "_amax", "_outer_scale_denominator")

ATTN_BFP8 = frozenset(
    {
        "attn.wq_du.weight",
        "attn.wk_dv.weight",
        "attn.wv_dv.weight",
        "attn.wo_ud.weight",
        "attn.gate_attn.weight",
        "attn.wr_du.weight",
        "attn.attn_sink_proj.weight",
    }
)
_DYNAMIC_CONV_PROJECTIONS = ("attn.k_sconv.weight_proj", "attn.v_sconv.weight_proj")
FP32_NAMES = frozenset(
    {
        "mlp.gate.bias",
        "attn_q",
        "mlp_q",
        "attn_res.output_query",
        "middle_cycle_cross_pass_queries",
        "middle_cycle_cross_pass_kv_queries",
    }
)

COPY_FILES = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
    "processor_config.json",
    "tiktoken/tokenizer.model",
    "LICENSE",
    "NOTICE",
)
_TEXT_PREFIX = re.compile(r"^(?:model\.)?(?:(?:llm|language_model)\.)?")
_STRIP_PREFIXES = ("mtp.", "visual.", "vision.", "vision_tower.", "audio.", "audio_")
_TILE_BYTES = {"bfloat4_b": 576, "bfloat8_b": 1088, "bf16": 2048, "fp32": 4096}


def classify_tensor(name, export_format=INKLING_FORMAT):
    """Return the upload-grid precision and tensor class for a shard-relative name."""
    if name == "mlp.experts.gate_up":
        return "bfloat4_b", "experts"
    if name == "mlp.experts.down":
        return "bfloat8_b", "experts"
    if name in ATTN_BFP8 or (
        export_format in _LAYER_QUERY_FORMATS and name in _DYNAMIC_CONV_PROJECTIONS
    ):
        return "bfloat8_b", "attention"
    if name == "unembed.weight":
        return "bfloat8_b", "head"
    if name == "embed.weight":
        return "bf16", "embedding"
    if name == "mlp.gate.bias":
        return "fp32", "router"
    if name == "mlp.gate.weight":
        return "bf16", "router"
    if name in FP32_NAMES or name.startswith((_ATTN_QUERY, _MLP_QUERY)):
        return "fp32", "other"
    if "sconv" in name:
        return "bf16", "convolution"
    if export_format in _LAYER_QUERY_FORMATS and name.startswith("controllers."):
        return "bf16", "controllers"
    return "bf16", "other"


def _load_weight_map(src):
    index = src / "model.safetensors.index.json"
    if index.is_file():
        return json.loads(index.read_text())["weight_map"]
    single = src / "model.safetensors"
    if single.is_file():
        with safe_open(str(single), framework="pt") as handle:
            return dict.fromkeys(handle.keys(), single.name)
    weights = {}
    for shard in sorted(src.glob("*.safetensors")):
        if shard.name == "mtp.safetensors":
            continue
        with safe_open(str(shard), framework="pt") as handle:
            for name in handle.keys():  # noqa: SIM118
                if name in weights:
                    raise ValueError(f"{name}: found in both {weights[name]} and {shard.name}")
                weights[name] = shard.name
    if not weights:
        raise FileNotFoundError(f"{src}: no safetensors weights found")
    return weights


def _text_names(weight_names):
    names = {}
    for source in weight_names:
        name = _TEXT_PREFIX.sub("", source, count=1)
        if name.startswith(_STRIP_PREFIXES):
            continue
        if name in names:
            raise ValueError(f"{source}: same text tensor as {names[name]}")
        names[name] = source
    return names


def _check_names(names, required, label, optional=()):
    missing = required - names.keys()
    unknown = names.keys() - required - set(optional)
    if missing or unknown:
        details = [f"missing {name}" for name in sorted(missing)]
        details += [f"unknown {names[name]}" for name in sorted(unknown)]
        raise ValueError(f"{label}: {', '.join(details)}")


def _check_shape(name, tensor, *shapes):
    if tuple(tensor.shape) not in shapes:
        expected = " or ".join(str(shape) for shape in shapes)
        raise ValueError(f"{name}: expected shape {expected}, got {tuple(tensor.shape)}")


def _read_float(read, name, *shapes):
    tensor = read(name)
    _check_shape(name, tensor, *shapes)
    if tensor.dtype not in _FLOAT_DTYPES:
        raise ValueError(f"{name}: expected a float tensor, got {tensor.dtype}")
    return tensor


def _loop_bounds(config):
    loop = config.get("loop_config") or {}
    return (
        loop.get("core_start", config.get("loop_layer_index_start", 6)),
        loop.get("core_end", config.get("loop_layer_index_end", 18)),
    )


def _is_full_attention(config, i):
    if (local_layer_ids := config.get("local_layer_ids")) is not None:
        return i not in local_layer_ids
    if config.get("layer_types") is not None:
        return config["layer_types"][i] != "hybrid_sliding"
    return (i + 1) % 6 == 0


def _layer_shapes(config, i):
    hidden = config["hidden_size"]
    experts = config.get("n_routed_experts", config.get("num_local_experts", 128))
    intermediate = config.get("intermediate_size", config.get("moe_intermediate_size", 1152))
    heads = config.get("num_attention_heads", 24)
    kv_heads = config.get("num_key_value_heads", 8)
    head_dim = config.get("head_dim", 128)
    kernel = config.get("sconv_kernel_size", config.get("conv_kernel_size", 4))
    relative_dim = config.get("d_rel", 16)
    extent = config.get("rel_extent", 1024)
    full_attention = _is_full_attention(config, i)
    if not full_attention:
        heads = config.get("swa_num_attention_heads", heads)
        kv_heads = config.get("swa_num_key_value_heads", kv_heads)
        head_dim = config.get("swa_head_dim", head_dim)
        extent = config.get("sliding_window_size", config.get("sliding_window", 1024))
    query = heads * head_dim
    key_value = kv_heads * head_dim
    shapes = {
        "attn.attn_sink_proj.weight": (heads, hidden),
        "attn.gate_attn.weight": (query, hidden),
        "attn.q_l2_clip.scale": (heads, head_dim),
        "attn.rel_l2_clip.scale": (heads, relative_dim),
        "attn.rel_logits_proj.proj": (relative_dim, extent),
        "attn.wk_dv.weight": (key_value, hidden),
        "attn.wo_ud.weight": (hidden, query),
        "attn.wq_du.weight": (query, hidden),
        "attn.wr_du.weight": (heads * relative_dim, hidden),
        "attn.wv_dv.weight": (key_value, hidden),
        "attn_sconv.weight": (hidden, 1, kernel),
        "mlp.experts.w13_weight": (experts, 2 * intermediate, hidden),
        "mlp.experts.w2_weight": (experts, hidden, intermediate),
        "mlp.gate.weight": (experts, hidden),
        "mlp_norm.weight": (hidden,),
        "mlp_sconv.weight": (hidden, 1, kernel),
    }
    if config.get("use_gate_bias", True):
        shapes["mlp.gate.bias"] = (experts,)
    if full_attention:
        for name in ("q", "k", "v"):
            shapes[f"{name}_input_norm.weight"] = (hidden,)
        for name in ("k", "v"):
            shapes[f"attn.{name}_sconv.static_w"] = (kernel, key_value)
            shapes[f"attn.{name}_sconv.weight_proj"] = (kv_heads * kernel, hidden)
    else:
        shapes["attn_norm.weight"] = (hidden,)
        for name in ("k", "v"):
            shapes[f"attn.{name}_sconv.weight"] = (key_value, 1, kernel)
    start, end = _loop_bounds(config)
    if start <= i < end:
        loop = config.get("loop_config") or {}
        rank = loop.get("gate_rank", config.get("loop_gate_rank", 64))
        for name in ("attn", "k", "mlp", "v"):
            shapes[f"controllers.{name}.down_weight"] = (rank, 2 * hidden)
            shapes[f"controllers.{name}.forget_weight"] = (hidden, rank)
            shapes[f"controllers.{name}.gain_weight"] = (hidden, rank)
    return shapes


def _snap_columns(matrix, bits):
    """Round an [in, out] matrix, each block of 16 output columns at its better shared exponent."""
    columns = matrix.shape[-1]
    if pad := -columns % 16:
        matrix = torch.nn.functional.pad(matrix, (0, pad))
    return bfp_search(matrix, bits).bfloat16()[:, :columns]


def _convert_tensor(name, tensor, export_format, device):
    precision, _ = classify_tensor(name, export_format)
    if precision == "fp32":
        return tensor.float().contiguous()
    if precision == "bf16":
        return tensor.bfloat16().contiguous()
    # Keep the float32 working set small even for the full vocabulary projection.
    snapped = torch.empty(tensor.shape, dtype=torch.bfloat16, device="cpu")
    for start in range(0, tensor.shape[0], 1024):
        rows = tensor[start : start + 1024].to(device=device, dtype=torch.float32)
        snapped[start : start + len(rows)].copy_(_snap_columns(rows.T, 7).T)
    return snapped


def _convert_experts(read, names, key, shape, device):
    name = names[key]
    weight = read(name)
    count, rows, columns = shape
    scale_key, amax_key, denominator_key = (key + suffix for suffix in _EXPERT_COMPANIONS)
    nvfp4 = amax_key in names or denominator_key in names or weight.dtype == torch.uint8
    mxfp8 = not nvfp4 and (scale_key in names or weight.dtype in _FP8_DTYPES)
    block_size = 0
    if nvfp4:
        required = (scale_key, amax_key, denominator_key)
        block_size = 16
        dtypes = (torch.uint8,)
    elif mxfp8:
        required = (scale_key,)
        block_size = 32
        dtypes = _FP8_DTYPES
    else:
        required = ()
        dtypes = _FLOAT_DTYPES
    for companion in required:
        if companion not in names:
            suffix = companion.removeprefix(key)
            raise ValueError(f"{name}: missing {name}{suffix}")
    if weight.dtype not in dtypes:
        raise ValueError(f"{name}: expected dtype in {dtypes}, got {weight.dtype}")
    _check_shape(name, weight, (count, rows, columns // 2) if nvfp4 else shape)
    if block_size:
        scale_name = names[scale_key]
        scale = read(scale_name)
        if columns % block_size:
            raise ValueError(
                f"{scale_name}: {name} has {columns} inputs for blocks of {block_size}"
            )
        _check_shape(scale_name, scale, (count, rows, columns // block_size))
        if (nvfp4 and not scale.is_floating_point()) or (not nvfp4 and scale.dtype != torch.uint8):
            raise ValueError(f"{scale_name}: invalid block scale dtype {scale.dtype}")
    if nvfp4:
        amax = _read_float(read, names[amax_key], (count,))
        denominator = _read_float(read, names[denominator_key], (), (1,), (count,))
        factor = amax.to(device=device, dtype=torch.float32) / denominator.to(
            device=device, dtype=torch.float32
        )
        magnitudes = torch.tensor(_FP4_E2M1_MAGNITUDES, dtype=torch.float32, device=device)
        levels = torch.cat((magnitudes, -magnitudes))
        codes = torch.arange(256, device=device)
        # The low nibble holds the earlier input column.
        byte_values = torch.stack((levels[codes & 0xF], levels[codes >> 4]), dim=-1)

    gate_up = _EXPERT_NAMES[key] == "mlp.experts.gate_up"
    bits = 3 if gate_up else 7
    snapped = torch.empty((count, columns, rows), dtype=torch.bfloat16, device="cpu")
    for expert in range(count):
        # Upstream computes in float32 and casts for parameter loading. Snap from float32 here.
        if nvfp4:
            block_scale = scale[expert].to(device=device, dtype=torch.float32)
            values = byte_values[weight[expert].to(device=device, dtype=torch.long)]
            values = values.reshape(rows, -1, 16) * block_scale[..., None]
            matrix = (values * factor[expert]).reshape(rows, columns)
        elif mxfp8:
            block_scale = scale[expert].to(device=device, dtype=torch.float32)
            values = weight[expert].to(device=device, dtype=torch.float32).reshape(rows, -1, 32)
            matrix = (values * torch.exp2(block_scale - 127)[..., None]).reshape(rows, columns)
        else:
            matrix = weight[expert].to(device=device, dtype=torch.float32)

        # Upstream w13 has GATE in even rows and UP in odd rows. The upload grid stores
        # [in, out], with UP in the first half of the columns and GATE in the second half.
        if gate_up:
            matrix = torch.cat((matrix[1::2].T, matrix[0::2].T), dim=1)
        else:
            matrix = matrix.T
        snapped[expert].copy_(_snap_columns(matrix, bits))
    return snapped


def _attention_query_shape(config, i):
    hidden = config["hidden_size"]
    return (3, hidden) if _is_full_attention(config, i) else (hidden,)


@torch.no_grad()
def convert_layer(
    read, i, weight_names, text_config, *, export_format=INKLING_FORMAT, device="cpu"
):
    """Return one layer's upload-grid tensors. Pass source keys and a callable that reads by key."""
    if not 0 <= i < text_config["num_hidden_layers"]:
        raise ValueError(f"layers.{i}: layer index out of range")
    names = _text_names(weight_names)
    prefix = f"layers.{i}."
    layer = {
        name[len(prefix) :]: source for name, source in names.items() if name.startswith(prefix)
    }
    shapes = _layer_shapes(text_config, i)
    companions = {name + suffix for name in _EXPERT_NAMES for suffix in _EXPERT_COMPANIONS}
    _check_names(layer, shapes.keys(), prefix[:-1], optional=companions)
    tensors = {}
    for name, shape in shapes.items():
        if name in _EXPERT_NAMES:
            tensors[_EXPERT_NAMES[name]] = _convert_experts(read, layer, name, shape, device)
        else:
            tensor = _read_float(read, layer[name], shape)
            tensors[name] = _convert_tensor(name, tensor, export_format, device)
    if export_format in _LAYER_QUERY_FORMATS:
        # Transformers maps attn_queries.N to layer N+1, and mlp_queries.N to layer N.
        queries = {"mlp_q": (f"{_MLP_QUERY}{i}", (text_config["hidden_size"],))}
        if i:
            queries["attn_q"] = (f"{_ATTN_QUERY}{i - 1}", _attention_query_shape(text_config, i))
        for name, (source, shape) in queries.items():
            if source not in names:
                raise ValueError(f"{prefix[:-1]}: missing {source}")
            tensors[name] = _read_float(read, names[source], shape).float().contiguous()
    return tensors


def _convert_top(read, names, config, export_format, device):
    hidden = config["hidden_size"]
    layers = config["num_hidden_layers"]
    vocab = config["vocab_size"]
    unpadded = config["unpadded_vocab_size"]
    start, end = _loop_bounds(config)
    loop_queries = (2 * (end - start), hidden)
    if not 0 < unpadded <= vocab:
        raise ValueError("unembed.weight: invalid unpadded_vocab_size")
    if not 0 <= start <= end <= layers or layers < 1:
        raise ValueError("invalid loop bounds or num_hidden_layers")

    shapes = {
        "attn_res.output_query": (hidden,),
        "embed.weight": (vocab, hidden),
        "embed_norm.weight": (hidden,),
        "middle_cycle_cross_pass_kv_queries": loop_queries,
        "middle_cycle_cross_pass_queries": loop_queries,
        "norm.weight": (hidden,),
        "unembed.weight": (vocab, hidden),
    }
    queries = {f"{_MLP_QUERY}{i}": (hidden,) for i in range(layers)}
    queries.update(
        {f"{_ATTN_QUERY}{i - 1}": _attention_query_shape(config, i) for i in range(1, layers)}
    )
    _check_names(names, shapes.keys() | queries.keys(), "top.safetensors")
    if export_format not in _LAYER_QUERY_FORMATS:
        shapes.update(queries)
    tensors = {}
    for name, shape in shapes.items():
        if name in ("embed.weight", "unembed.weight"):
            tensor = _read_float(read, names[name], shape, (unpadded, hidden))
            if name == "unembed.weight" or export_format in _LAYER_QUERY_FORMATS:
                tensor = tensor[:unpadded]
        else:
            tensor = _read_float(read, names[name], shape)
        tensors[name] = _convert_tensor(name, tensor, export_format, device)
    return tensors


def _packed_bytes(shape, precision, tensor_class):
    if tensor_class == "embedding":
        return math.prod(shape) * 2
    if tensor_class == "experts":
        experts, rows, columns = shape
    else:
        experts, rows, columns = 1, shape[0], math.prod(shape[1:])
    return experts * math.ceil(rows / 32) * math.ceil(columns / 32) * _TILE_BYTES[precision]


def _file_record(stage, filename):
    path = stage / filename
    with path.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    return {"path": filename, "size": path.stat().st_size, "sha256": digest}


def _write_shard(stage, filename, tensors, export_format):
    save_file(tensors, str(stage / filename), metadata={"format": "pt"})
    records = {}
    for name, tensor in sorted(tensors.items()):
        precision, tensor_class = classify_tensor(name, export_format)
        records[name] = {
            "shape": list(tensor.shape),
            "dtype": "F32" if tensor.dtype == torch.float32 else "BF16",
            "tensor_class": tensor_class,
            "precision": precision,
            "packed_bytes": _packed_bytes(tensor.shape, precision, tensor_class),
        }
    return {
        **_file_record(stage, filename),
        "tensor_class": sorted({rec["tensor_class"] for rec in records.values()}),
        "precision": sorted({rec["precision"] for rec in records.values()}),
        "tensors": records,
    }


def export_inkling2(cfg, model_dir, out_dir, variant="bfp4", device="cpu"):
    """Write top.safetensors, layers-NN.safetensors and export.json for a complete checkpoint."""
    if variant != "bfp4":
        raise ValueError(f"inkling2_loop exports use variant 'bfp4', got {variant!r}")
    src = Path(model_dir)
    config = json.loads((src / "config.json").read_text())
    model_type = config.get("model_type")
    if model_type not in ("inkling2_loop", "inkling2_loop_text"):
        raise ValueError(f"{src}: expected inkling2_loop config, got {model_type!r}")
    tc = config.get("text_config", config)
    model = cfg["model"]
    default = VARLOOP_FORMAT if (tc.get("loop_config") or {}).get("is_varloop") else INKLING_FORMAT
    export_format = model.get("export_format", default)
    weight_map = _load_weight_map(src)
    layer_prefixes = tuple(f"layers.{i}." for i in range(tc["num_hidden_layers"]))
    top = {
        name: source
        for name, source in _text_names(weight_map).items()
        if not name.startswith(layer_prefixes)
    }
    out = Path(out_dir)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out}: the output directory is not empty")
    out.parent.mkdir(parents=True, exist_ok=True)

    with ExitStack() as files, TemporaryDirectory(prefix=f".{out.name}-", dir=out.parent) as temp:
        stage = Path(temp) / "export"
        stage.mkdir()
        handles = {}

        def read(name):
            shard = weight_map[name]
            if shard not in handles:
                handles[shard] = files.enter_context(safe_open(str(src / shard), framework="pt"))
            return handles[shard].get_tensor(name)

        manifest = {"format": export_format, "model": model["name"]}
        if revision := model.get("revision") or config.get("_commit_hash"):
            manifest["revision"] = revision
        if export_format == INKLING_FORMAT:
            manifest.update(
                experts_gate_up="bfloat4_b",
                experts_down="bfloat8_b",
                attn="bfloat8_b",
                head="bfloat8_b",
                embed="bf16",
            )
        if export_format == VARLOOP_FORMAT:
            manifest["mixed_expert_down"] = True
        records = [
            _write_shard(
                stage,
                "top.safetensors",
                _convert_top(read, top, tc, export_format, device),
                export_format,
            )
        ]
        for i in range(tc["num_hidden_layers"]):
            records.append(
                _write_shard(
                    stage,
                    f"layers-{i:02d}.safetensors",
                    convert_layer(
                        read, i, weight_map, tc, export_format=export_format, device=device
                    ),
                    export_format,
                )
            )
        manifest["packed_weight_bytes"] = sum(
            tensor["packed_bytes"] for record in records for tensor in record["tensors"].values()
        )
        for filename in COPY_FILES:
            if (src / filename).is_file():
                dest = stage / filename
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src / filename, dest)
                if export_format in _LAYER_QUERY_FORMATS:
                    records.append(
                        {
                            **_file_record(stage, filename),
                            "tensor_class": ["sidecar"],
                            "precision": ["original"],
                        }
                    )
        manifest["files"] = records
        (stage / "export.json").write_text(json.dumps(manifest, indent=2) + "\n")
        stage.replace(out)
    return out
