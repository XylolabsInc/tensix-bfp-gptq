# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Ming-Image-0.2-Design text-to-image bundle exporter.

Writes the bundle tensix-runner loads for `bailingmm_moe_v2_lite`: the tokenizer, the fixed-shift
scheduler, the Bailing MoE conditioning model (`mllm`), the Qwen2 connector, the conditioning
projections and learned query tokens (`condition`), the DiT (`transformer`) and the VAE decoder.
Linear layers are rounded to nearest onto TT-NN's bfloat8_b grid (`bfp8`, the control) or, in
`mixed`, the routed experts and DiT feed-forward matrices onto bfloat4_b, and stored as TT-NN tile
bytes (`tensix_pack.json`, packed.py's format 1). Everything else stays BF16; the F32 connector and
projection tensors are cast to BF16 as the upstream pipeline does when it loads them.

Layout changes, all recorded in each component's `layout.json`:

- mllm: the fused Q/K/V rows of each head are reordered for a 128-lane rotate-half (lanes 0-31,
  64-95, 32-63, 96-127 of the source head), the same for the Q/K norm gains; the 256 routed experts
  of a layer are stacked into one [256, out, in] tensor per projection. The vision tower, its
  projection, the audio router and the LM head are left out: text-to-image never runs them.
- transformer: Q/K rows and norm gains in per-head even-then-odd order, as for Z-Image.
- vae: decoder only. A single frame decoded from an empty causal cache sees only the last temporal
  tap of each 3x3x3 convolution, so the 3-D kernels are stored as their last 2-D slice; the
  temporal up-sampling convolutions, unused for one frame, are left out.
"""

import hashlib
import json
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from . import packed

FAMILY = "bailingmm_moe_v2_lite"
VARIANTS = ("bfp8", "mixed")
SOURCE = {
    "model_id": "inclusionAI/Ming-Image-0.2-Design",
    "model_revision": "0d203f806e99f4979d26ea3d19f60a7bd4f2292b",
    "code_repository": "inclusionAI/Ming-Image",
    "code_revision": "041945f5c36d20cbf0fc6debc0a810a747e19644",
    "diffusers": "0.36.0",
    "transformers": "4.57.1",
    "tt_metal": "0.83.0",
}
COMPONENTS = ("tokenizer", "scheduler", "mllm", "connector", "condition", "transformer", "vae")
MAX_TEXT_POSITIONS = 512
# Query-token width offsets reach 127 positions below the first generation patch.
POSITION_OFFSET = 128
SHARD_BYTES = 4 << 30
DIT_AXES = (1536, 512, 512)
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")


class _Source:
    """Tensors of one upstream component, read one at a time from its safetensors shards."""

    def __init__(self, root):
        self.root = Path(root)
        indexes = sorted(self.root.glob("*.safetensors.index.json"))
        if indexes:
            self.weight_map = json.loads(indexes[0].read_text())["weight_map"]
        else:
            (single,) = sorted(self.root.glob("*.safetensors"))
            with safe_open(single, framework="pt") as f:
                self.weight_map = dict.fromkeys(f.keys(), single.name)
        self._handles = {}

    def __contains__(self, name):
        return name in self.weight_map

    def __call__(self, name):
        shard = self.weight_map[name]
        if shard not in self._handles:
            self._handles[shard] = safe_open(self.root / shard, framework="pt")
        return self._handles[shard].get_tensor(name)

    def bf16(self, name):
        value = self(name)
        if value.dtype not in (torch.bfloat16, torch.float32):
            raise ValueError(f"{name}: expected BF16 or F32, found {value.dtype}")
        return value.to(torch.bfloat16)


class _Writer:
    """Write one component's shards, index, quant4.json and tensix_pack.json."""

    def __init__(self, root, family, recipe, layer_prefix=None):
        self.root = Path(root)
        self.root.mkdir(parents=True)
        self.family, self.recipe, self.layer_prefix = family, recipe, layer_prefix
        self.pending, self.pending_bytes = {}, 0
        self.shards, self.weight_map, self.total = [], {}, 0
        self.records, self.layers, self.extra = {}, {}, {}

    def add(self, name, value, fmt="bf16"):
        if name in self.weight_map or name in self.pending:
            raise ValueError(f"duplicate tensor {name}")
        if fmt == "bf16":
            stored = value.to(torch.bfloat16).contiguous()
        else:
            stored, record = _pack(value, fmt)
            self.records[name] = record
            self._declare(name, fmt)
        self.pending[name] = stored
        self.pending_bytes += stored.numel() * stored.element_size()
        if self.pending_bytes >= SHARD_BYTES:
            self._flush()

    def _declare(self, name, fmt):
        base = name.removesuffix(".weight")
        prefix = self.layer_prefix
        if prefix and base.startswith(prefix):
            layer, _, proj = base[len(prefix) :].partition(".")
            self.layers.setdefault(layer, {})[proj] = {"format": fmt}
        else:
            self.extra[base] = {"format": fmt}

    def _flush(self):
        if not self.pending:
            return
        name = f"part-{len(self.shards):05d}.safetensors"
        save_file(self.pending, str(self.root / name), metadata={"format": "pt"})
        for key, value in self.pending.items():
            self.weight_map[key] = name
            self.total += value.numel() * value.element_size()
        self.shards.append(name)
        self.pending, self.pending_bytes = {}, 0

    def close(self, config, layout=None, rotary=None):
        self._flush()
        count = len(self.shards)
        renamed = {}
        for i, old in enumerate(self.shards):
            new = f"model-{i + 1:05d}-of-{count:05d}.safetensors"
            (self.root / old).rename(self.root / new)
            renamed[old] = new
        index = {
            "metadata": {"total_size": self.total},
            "weight_map": {k: renamed[v] for k, v in sorted(self.weight_map.items())},
        }
        _write_json(self.root / packed.INDEX, index)
        _write_json(self.root / "config.json", config)
        if self.records:
            quant = {
                "family": self.family,
                "variant": self.recipe,
                "default_format": "bf16",
                "rounding": {"method": "rtn"},
                "layer_prefix": self.layer_prefix,
                "layers": self.layers,
                "extra": self.extra,
            }
            if self.layer_prefix == "model.layers.":
                quant["qkv_order"] = ["q", "k", "v"]
            _write_json(self.root / "quant4.json", quant)
            pack = {
                "format": packed.FORMAT,
                "format_version": packed.FORMAT_VERSION,
                "tile": [packed.TILE, packed.TILE],
                "face": [packed.FACE, packed.FACE],
                "tensors": dict(sorted(self.records.items())),
            }
            _write_json(self.root / packed.PACK_JSON, pack)
        if layout is not None:
            _write_json(self.root / "layout.json", layout)
        if rotary is not None:
            save_file(rotary, str(self.root / "rotary.safetensors"), metadata={"format": "pt"})
        (self.root / "COMPLETE").touch()


def _write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def _pack(value, fmt):
    """Round a [out, in] or [n, out, in] weight to nearest on fmt's grid, as TT-NN packs it."""
    tiles, record = packed.pack_tensor(value.to(torch.bfloat16), fmt, at_pack=True)
    record.pop("quantized_at_pack")
    record.pop("source_sha256")
    return tiles, record


def _partial_rotary_order(value, heads, head_dim):
    """Reorder each head's lanes as 0-31, 64-95, 32-63, 96-127 (for head_dim 128).

    The source rotates the first half of a head in pairs (i, i + head_dim/4). After this order a
    128-lane rotate-half pairs exactly those lanes, and the unrotated quarter pairs pass through.
    """
    quarter = head_dim // 4
    lanes = value.reshape(heads, head_dim, *value.shape[1:])
    parts = [lanes[:, i * quarter : (i + 1) * quarter] for i in range(4)]
    return torch.cat((parts[0], parts[2], parts[1], parts[3]), dim=1).reshape(value.shape)


def _even_odd_order(value, heads):
    head_dim = value.shape[0] // heads
    lanes = value.reshape(heads, head_dim, *value.shape[1:])
    return torch.cat((lanes[:, ::2], lanes[:, 1::2]), dim=1).reshape(value.shape)


def mllm_rotary(config):
    """FP32 cos/sin rows for positions -128..max, in the reordered 128-lane head layout.

    Rows follow HF's default RoPE with partial rotary factor 0.5 (FP32 product and cos/sin);
    unrotated lanes get cos 1 and sin 0. `w_lanes` marks the lanes whose position is the
    width coordinate in the video RoPE (frequencies below 24 with an odd index).
    """
    head_dim = config["head_dim"]
    rot = int(head_dim * config["partial_rotary_factor"])
    inv = 1.0 / (config["rope_theta"] ** (torch.arange(0, rot, 2, dtype=torch.int64).float() / rot))
    positions = torch.arange(-POSITION_OFFSET, MAX_TEXT_POSITIONS + POSITION_OFFSET).float()
    freqs = (inv[:, None].float() @ positions[None, :].float()).transpose(0, 1)
    half = freqs.shape[1]
    ones, zeros = torch.ones_like(freqs), torch.zeros_like(freqs)
    cos = torch.cat((freqs.cos(), ones, freqs.cos(), ones), dim=1)
    sin = torch.cat((freqs.sin(), zeros, freqs.sin(), zeros), dim=1)
    sections = config.get("mrope_section", [8, 12, 12])
    t_lanes = sections[0]
    f = torch.arange(half)
    w = ((f < half - t_lanes) & (f % 2 == 1)).float()
    w_lanes = torch.cat((w, torch.zeros(half), w, torch.zeros(half))).reshape(1, head_dim)
    return {"cos": cos.contiguous(), "sin": sin.contiguous(), "w_lanes": w_lanes}


def connector_rotary(config, rows=256):
    head_dim = config["hidden_size"] // config["num_attention_heads"]
    inv = 1.0 / (
        config["rope_theta"] ** (torch.arange(0, head_dim, 2, dtype=torch.int64).float() / head_dim)
    )
    freqs = (inv[:, None].float() @ torch.arange(rows).float()[None, :]).transpose(0, 1)
    emb = torch.cat((freqs, freqs), dim=-1)
    return {"cos": emb.cos().contiguous(), "sin": emb.sin().contiguous()}


def dit_rotary(config):
    """The DiT's axial tables as FP32 [len, pairs, (cos, sin)], computed as upstream does."""
    tables = {}
    for i, (dim, length) in enumerate(zip(config["axes_dims"], DIT_AXES, strict=True)):
        theta = float(config["rope_theta"])
        freqs = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float64) / dim))
        phase = torch.outer(torch.arange(length, dtype=torch.float64), freqs).float()
        cis = torch.polar(torch.ones_like(phase), phase).to(torch.complex64)
        tables[f"axis{i}"] = torch.view_as_real(cis).contiguous()
    return tables


def _export_mllm(src, out, recipe, config):
    c = config
    heads, kv, head_dim = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
    expert_fmt = "bfp4" if recipe == "mixed" else "bfp8"
    w = _Writer(out, FAMILY, recipe, "model.layers.")
    w.add("model.word_embeddings.weight", src.bf16("model.model.word_embeddings.weight"))
    w.add("model.norm.weight", src.bf16("model.model.norm.weight"))
    for i in range(c["num_hidden_layers"]):
        s, d = f"model.model.layers.{i}.", f"model.layers.{i}."
        qkv = src.bf16(s + "attention.query_key_value.weight")
        q, k, v = qkv.split([heads * head_dim, kv * head_dim, kv * head_dim])
        q = _partial_rotary_order(q, heads, head_dim)
        k = _partial_rotary_order(k, kv, head_dim)
        w.add(d + "attention.query_key_value.weight", torch.cat((q, k, v)), "bfp8")
        w.add(d + "attention.dense.weight", src.bf16(s + "attention.dense.weight"), "bfp8")
        for norm in ("q_norm", "k_norm"):
            gain = src.bf16(s + f"attention.{norm}.weight")
            w.add(d + f"attention.{norm}.weight", _partial_rotary_order(gain, 1, head_dim))
        for norm in ("input_layernorm", "post_attention_layernorm"):
            w.add(d + norm + ".weight", src.bf16(s + norm + ".weight"))
        if i < c["first_k_dense_replace"]:
            for proj in ("gate_proj", "up_proj", "down_proj"):
                w.add(d + f"mlp.{proj}.weight", src.bf16(s + f"mlp.{proj}.weight"), "bfp8")
            continue
        for gate in ("gate", "image_gate"):
            w.add(d + f"mlp.{gate}.weight", src.bf16(s + f"mlp.{gate}.weight"))
            w.add(d + f"mlp.{gate}.expert_bias", src.bf16(s + f"mlp.{gate}.expert_bias"))
        for proj in ("gate_proj", "up_proj", "down_proj"):
            name = f"mlp.shared_experts.{proj}.weight"
            w.add(d + name, src.bf16(s + name), "bfp8")
            stacked = torch.stack(
                [src.bf16(s + f"mlp.experts.{e}.{proj}.weight") for e in range(c["num_experts"])]
            )
            w.add(d + f"mlp.experts.{proj}.weight", stacked, expert_fmt)
            del stacked
        print(f"mllm layer {i}", flush=True)
    layout = {
        "qkv_order": ["q", "k", "v"],
        "qk_order": "partial_rotary_quarters_0_2_1_3",
        "experts": "stacked",
        "position_offset": POSITION_OFFSET,
        "omitted": ["vision", "linear_proj", "lm_head", "audio_gate"],
    }
    w.close(config, layout, mllm_rotary(config))


def _export_connector(src, out, recipe, config):
    w = _Writer(out, FAMILY, recipe, "model.layers.")
    w.add("model.norm.weight", src.bf16("model.norm.weight"))
    for i in range(config["num_hidden_layers"]):
        p = f"model.layers.{i}."
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            w.add(p + f"self_attn.{proj}.weight", src.bf16(p + f"self_attn.{proj}.weight"), "bfp8")
        for proj in ("q_proj", "k_proj", "v_proj"):
            w.add(p + f"self_attn.{proj}.bias", src.bf16(p + f"self_attn.{proj}.bias"))
        for proj in ("gate_proj", "up_proj", "down_proj"):
            w.add(p + f"mlp.{proj}.weight", src.bf16(p + f"mlp.{proj}.weight"), "bfp8")
        for norm in ("input_layernorm", "post_attention_layernorm"):
            w.add(p + norm + ".weight", src.bf16(p + norm + ".weight"))
    layout = {"attention": "bidirectional", "omitted": ["model.embed_tokens", "lm_head"]}
    w.close(config, layout, connector_rotary(config))


def _export_condition(src, out, config):
    w = _Writer(out, FAMILY, "bf16")
    scale = config["img_gen_scales"][-1]
    w.add("query_tokens", src.bf16(f"query_tokens_dict.{scale}x{scale}"))
    for name in (
        "proj_in.weight",
        "proj_in.bias",
        "proj_out.weight",
        "proj_out.bias",
        "proj_directvlm.0.weight",
        "proj_directvlm.1.weight",
        "proj_directvlm.1.bias",
    ):
        w.add(name, src.bf16(name))
    w.close(config)


def _export_transformer(src, out, recipe, config):
    heads = config["n_heads"]
    ffn_fmt = "bfp4" if recipe == "mixed" else "bfp8"
    w = _Writer(out, FAMILY, recipe, "layers.")
    for name in sorted(src.weight_map):
        value = src.bf16(name)
        base = name.removesuffix(".weight")
        if base.endswith(("attention.to_q", "attention.to_k")):
            value = _even_odd_order(value, heads)
        elif base.endswith(("attention.norm_q", "attention.norm_k")):
            value = _even_odd_order(value, 1)
        if base.split(".")[0] in ("layers", "noise_refiner", "context_refiner") and (
            base.endswith(("to_q", "to_k", "to_v", "to_out.0"))
        ):
            w.add(name, value, "bfp8")
        elif base.endswith(("feed_forward.w1", "feed_forward.w2", "feed_forward.w3")):
            w.add(name, value, ffn_fmt)
        else:
            w.add(name, value)
    layout = {"qkv_order": ["q", "k", "v"], "qk_order": "per_head_even_then_odd"}
    w.close(config, layout, dit_rotary(config))


def _export_vae(src, out, config):
    w = _Writer(out, FAMILY, "bf16")
    for name in sorted(src.weight_map):
        if name.startswith("post_quant_conv."):
            target = "decoder." + name
        elif name.startswith("decoder.") and ".time_conv." not in name:
            target = name
        else:
            continue
        value = src.bf16(name)
        if value.dim() == 5:
            value = value[:, :, -1]
        elif name.endswith(".gamma"):
            value = value.reshape(-1)
        w.add(target, value)
    layout = {
        "conv_source_layout": "OIHW",
        "temporal_reduction": "last_tap_single_frame",
        "activation_layout": "NHWC",
        "omitted": ["encoder", "quant_conv", "time_conv"],
    }
    w.close(config, layout)


def _manifest(root):
    files = {}
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root).as_posix()
        if not path.is_file() or "/" not in rel or path.name == "COMPLETE":
            continue
        digest = hashlib.sha256()
        with path.open("rb") as f:
            while chunk := f.read(1 << 24):
                digest.update(chunk)
        files[rel] = {"bytes": path.stat().st_size, "sha256": digest.hexdigest()}
    return {"schema_version": 1, "files": files}


def supported_shapes(cfg):
    return [{"width": s, "height": s} for s in cfg.get("bundle", {}).get("sides", [256, 1024])]


def export_ming_image(cfg, model_dir, out_dir, variant="bfp8", device="cpu"):
    """Export one Ming-Image-0.2-Design checkpoint directory as a tensix-runner image bundle."""
    if variant not in VARIANTS:
        raise ValueError(f"Ming-Image variants are {VARIANTS}, got {variant!r}")
    torch.set_grad_enabled(False)
    src, out = Path(model_dir), Path(out_dir)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out}: the output directory is not empty")
    out.mkdir(parents=True, exist_ok=True)
    top = json.loads((src / "mllm" / "config.json").read_text())
    if top.get("model_type") != FAMILY:
        raise ValueError(f"{src}: expected model_type {FAMILY!r}")
    llm = dict(top["llm_config"])
    if llm.get("rope_scaling", {}).get("type") != "video_rope":
        raise ValueError("expected the video RoPE")
    llm["mrope_section"] = [8, 12, 12]
    condition = json.loads((src / "mlp" / "config.json").read_text())
    dit = json.loads((src / "transformer" / "config.json").read_text())
    if dit.get("alignment_padding_mode") != "zero_masked":
        raise ValueError("expected zero-masked alignment padding")

    (out / "tokenizer").mkdir()
    for name in TOKENIZER_FILES:
        shutil.copyfile(src / "mllm" / name, out / "tokenizer" / name)
    (out / "scheduler").mkdir()
    scheduler = json.loads((src / "scheduler" / "scheduler_config.json").read_text())
    # The upstream loop writes use_dynamic_shifting into the frozen config dictionary, which
    # the scheduler never reads; the fixed shift applies, with the final node at sigma 0.
    scheduler["schedule_version"] = "fixed-shift-inclusive-zero-v1"
    _write_json(out / "scheduler" / "scheduler_config.json", scheduler)

    _export_condition(_Source(src / "mlp"), out / "condition", condition)
    vae = json.loads((src / "vae" / "config.json").read_text())
    _export_vae(_Source(src / "vae"), out / "vae", vae)
    connector = json.loads((src / "connector" / "config.json").read_text())
    _export_connector(_Source(src / "connector"), out / "connector", variant, connector)
    _export_transformer(_Source(src / "transformer"), out / "transformer", variant, dit)
    _export_mllm(_Source(src / "mllm"), out / "mllm", variant, llm)

    manifest = _manifest(out)
    _write_json(out / "manifest.json", manifest)
    root = {
        "model_type": FAMILY,
        "schema_version": 1,
        "source": SOURCE,
        "components": {name: name for name in COMPONENTS},
        "precision_recipe": variant,
        "rng_version": "philox4x32-10-box-muller-v1",
        "max_text_positions": MAX_TEXT_POSITIONS,
        "supported_shapes": supported_shapes(cfg),
        "file_manifest": "manifest.json",
    }
    if cfg.get("bundle", {}).get("development_reduced"):
        root["development_reduced"] = True
    _write_json(out / "config.json", root)
    size = sum(f["bytes"] for f in manifest["files"].values())
    print(f"{out}: {variant}, {len(manifest['files'])} files, {size / 2**30:.2f} GiB", flush=True)
    return out


def payload_bytes(out_dir):
    """Total bytes of an export's component files."""
    manifest = json.loads((Path(out_dir) / "manifest.json").read_text())
    return sum(f["bytes"] for f in manifest["files"].values())
