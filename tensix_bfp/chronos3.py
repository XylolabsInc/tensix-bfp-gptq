# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Chronos-3 checkpoint export and deterministic calibration for singleton forecasts."""

import hashlib
import json
import math
import re
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import save_file
from torch.nn import functional as F

from .bfp import EXP_OFFSETS, on_grid, quantize
from .gptq import Hessian, gptq_prep, round_proj

SIZES = {
    "tiny": (4, 384, 1536, 8),
    "mini": (6, 512, 2048, 8),
    "small": (12, 768, 3072, 12),
    "base": (24, 1024, 4096, 16),
    "large": (36, 1536, 6144, 24),
}
ATTENTION = tuple(f"layer.{i}.self_attention.{p}" for i in range(2) for p in "qkvo")
MLP = ("layer.2.mlp.wi", "layer.2.mlp.wo")
QUANTILE_HEAD = tuple(
    f"output_patch_embedding.{layer}"
    for layer in ("hidden_layer", "output_layer", "residual_layer")
)
SMALL_BFP4_RECIPE = "bfp4-with-bfp8-final-block-and-quantile-head"
QUANTILES = (0.001, 0.005, *(i / 100 for i in range(1, 100)), 0.995, 0.999)
CALIBRATION = {
    "recipe": "chronos3-synthetic-v1",
    "license": "CC0-1.0",
    "series_count": 1024,
    "visible_rows": 69387,
    "sha256": "02fbc68c6c52f8d76cf9a57bd67b2e76f4b919c038c4893aa04e94df2732a444",
}
HOLDOUT_SHA256 = "daf59e2fc7ea79ae11d532e1debe57e6ce9a3ae2e212fe30e965cae6c964cb72"


def values(series_id, length):
    """One original CC0-1.0 series, oldest step first."""
    period = 12 + series_id % 53
    amplitude = (1, 4, 16, 64)[(series_id // 64) % 4]
    for step in range(length):
        if (series_id + step) % 53 == 0 or (step + 11 * series_id) % 257 < 19:
            yield math.nan
            continue
        phase = (step + series_id % period) % period
        ripple = (17 + 13 * series_id + 29 * step + 7 * step**2) % 11 - 5
        match series_id % 4:
            case 0:
                wave = 2 * phase - period
            case 1:
                wave = step // 8 + period - 2 * phase
            case 2:
                wave = 2 * phase - period + (4 * period if 2 * step >= length else -period)
            case _:
                wave = 4 * period if phase < 3 else (-2 * period if phase >= period - 2 else 0)
        yield (16 * (series_id % 17 - 8) + amplitude * (wave + ripple)) / 16


def csv_values(row, prefix=""):
    """Encode the spec's canonical ASCII number and missing-value fields."""
    return "".join(f"{prefix}{'NaN' if math.isnan(x) else f'{x:.4f}'}\n" for x in row).encode(
        "ascii"
    )


def holdout_csv():
    """The 195-step history for the H=33 holdout."""
    csv = b"value\n" + csv_values(values(1025, 195))
    if hashlib.sha256(csv).hexdigest() != HOLDOUT_SHA256:
        raise ValueError("Chronos-3 holdout SHA-256 mismatch")
    return csv


def calibration_rows():
    """Verify the canonical corpus and group histories of equal length and horizon."""
    digest = hashlib.sha256(b"series_id,value\n")
    groups = defaultdict(list)
    for series_id in range(CALIBRATION["series_count"]):
        length = (255, 512, 1025, 2057)[(series_id // 4) % 4]
        horizon = (17, 32, 65, 128)[(series_id // 16) % 4]
        row = list(values(series_id, length))
        digest.update(csv_values(row, f"{series_id},"))
        groups[length, horizon].append(row)
    if digest.hexdigest() != CALIBRATION["sha256"]:
        raise ValueError("Chronos-3 calibration SHA-256 mismatch")
    return groups


def quantile_scales():
    """Compute the standard normal gaps in FP64 and store each at its outer quantile."""
    levels = torch.tensor(QUANTILES, dtype=torch.float64, device="cpu")
    gaps = torch.special.ndtri(levels).diff().div_(math.log(2))
    return torch.cat((gaps[:51], gaps.new_zeros(1), gaps[51:])).float().tolist()


def statistics(x, observed):
    """Population moments of each masked row and its observation count."""
    count = observed.sum(-1, keepdim=True)
    divisor = count.clamp_min(1)
    mean = x.masked_fill(~observed, 0).sum(-1, keepdim=True) / divisor
    delta = (x - mean).masked_fill(~observed, 0)
    return mean, (delta.square().sum(-1, keepdim=True) / divisor).sqrt(), count


def frame_features(x, observed, loc, scale):
    """The four location features and seven relative spreads in window order."""
    denom = scale.clamp_min(1e-3)
    features = [(loc / denom).asinh(), loc.sign() * loc.abs().log1p(), denom.log(), scale < 1e-3]
    from_end = torch.arange(x.shape[-1] - 1, -1, -1, device=x.device)
    span = torch.where(observed, from_end + 1, 0).amax(-1, keepdim=True)
    for divisor in (1, 2, 4, 8):
        width = math.ceil(x.shape[-1] / divisor)
        tail = x[:, -width:]
        keep = observed[:, -width:] & (from_end[-width:] < span // divisor)
        _, sd, count = statistics(tail, keep)
        if divisor > 1:
            features.append((torch.where(count >= 2, sd, 0) / denom).clamp_min(1e-3).log())
        ordered = tail.masked_fill(~keep, math.inf).sort().values
        ordered = torch.where(count == 0, 0, ordered)
        last = (count - 1).clamp_min(0)
        ranks = last * torch.tensor([0.25, 0.75], device=x.device)
        lo = ranks.long()
        hi = (lo + 1).minimum(last)
        quartiles = ordered.gather(-1, lo).lerp(ordered.gather(-1, hi), ranks - lo)
        iqr = (quartiles[:, 1:] - quartiles[:, :1]).masked_fill(count < 2, 0)
        features.append((iqr / denom).clamp_min(1e-3).log())
    return torch.cat(features, dim=-1)


def patch_inputs(x, horizon):
    """Build the unprojected patches, frame, visibility and positions of a calibration batch."""
    x = x[:, -32768:].float()
    b, length = x.shape
    n, m = math.ceil(length / 16), math.ceil(horizon / 16)
    observed = x.isfinite()
    loc, scale, count = statistics(x, observed)
    hi = x.masked_fill(~observed, -math.inf).amax(-1, keepdim=True)
    lo = x.masked_fill(~observed, math.inf).amin(-1, keepdim=True)
    loc = torch.where(hi == lo, hi, loc)
    scale = torch.where((scale == 0) | (hi == lo), 1e-5, scale)
    scale = torch.where(count == 0, 1, scale)
    scaled = ((x - loc) / scale).asinh().masked_fill(~observed, 0)
    scaled = F.pad(scaled, (n * 16 - length, 0)).reshape(b, n, 16)
    bits = F.pad(observed, (n * 16 - length, 0)).reshape(b, n, 16)
    time = torch.arange(-n * 16, m * 16, device=x.device, dtype=x.dtype) / 8192
    time = time.reshape(1, n + m, 16).expand(b, -1, -1)
    zero = time[:, n:].new_zeros((b, m, 16))
    context = torch.cat((time[:, :n], scaled, bits), dim=-1)
    future = torch.cat((time[:, n:], zero, zero), dim=-1)
    patch_mask = bits.any(-1)
    prefix = patch_mask.new_ones((b, 3))
    reg_and_future = patch_mask.new_ones((b, 1 + m))
    visible = torch.cat((prefix, patch_mask, reg_and_future), dim=-1)
    positions = torch.arange(n + m + 1, device=x.device).expand(b, -1)
    first = torch.where(patch_mask, positions[:, :n], n - 1).amin(-1, keepdim=True)
    positions = torch.cat(((first - 1).expand(-1, 3), positions), dim=-1)
    return context, future, frame_features(x, observed, loc, scale), visible, positions


def linear(x, tensors, name):
    return F.linear(x.bfloat16(), tensors[f"{name}.weight"], tensors.get(f"{name}.bias"))


def residual_block(x, tensors, name):
    hidden = F.silu(linear(x, tensors, f"{name}.hidden_layer"))
    return linear(hidden, tensors, f"{name}.output_layer") + linear(
        x, tensors, f"{name}.residual_layer"
    )


@dataclass
class Batch:
    """A calibration residual stream and the time attention inputs shared across its blocks."""

    x: torch.Tensor
    visible: torch.Tensor
    cos: torch.Tensor
    sin: torch.Tensor
    length_factor: torch.Tensor


def calibration_batches(tensors):
    """Project FP32 patch and frame features into the BF16 encoder residual stream."""
    sentinel = tensors["text.sentinel.weight"]
    register = tensors["shared.weight"][1:2]
    pairs = torch.arange(32, dtype=torch.float32)
    speed = torch.where(pairs.remainder(2) == 0, (-pairs * (math.log(10000) / 32)).exp(), 0)
    for (_, horizon), rows in calibration_rows().items():
        for start in range(0, len(rows), 16):
            xs = torch.tensor(rows[start : start + 16], dtype=torch.float32)
            b = xs.shape[0]
            context, future, frame, visible, positions = patch_inputs(xs, horizon)
            patch = residual_block(
                torch.cat((context, future), dim=1), tensors, "input_patch_embedding"
            )
            n = context.shape[1]
            x = torch.cat(
                (
                    sentinel.expand(b, 2, -1),
                    residual_block(frame, tensors, "frame.mlp").unsqueeze(1),
                    patch[:, :n],
                    register.expand(b, 1, -1),
                    patch[:, n:],
                ),
                dim=1,
            )
            angles = positions[:, None, :, None] * speed
            length = visible[:, : n + 4].sum(-1, keepdim=True).float()
            length_factor = 1 + (length / 129).log() / math.log(129)
            yield Batch(x, visible, angles.cos(), angles.sin(), length_factor)


def rounded_attention(batch, weights, heads, eps):
    """Time attention and singleton group attention, using the already rounded projections."""
    x = batch.x
    time = "layer.0.self_attention"
    normalized = rms_norm(x, weights["layer.0.layer_norm.weight"], eps)
    q, k, v = (
        linear(normalized, weights, f"{time}.{name}").unflatten(-1, (heads, 64)).transpose(1, 2)
        for name in "qkv"
    )
    q = rms_norm(q, weights[f"{time}.q_norm.weight"], eps)
    k = rms_norm(k, weights[f"{time}.k_norm.weight"], eps)
    q = (
        q
        * batch.length_factor[:, :, None, None]
        * weights[f"{time}.logn_gain"].float()[None, :, None, None]
    )

    def turn(a):
        low, high = a.chunk(2, dim=-1)
        return torch.cat(
            (low * batch.cos - high * batch.sin, high * batch.cos + low * batch.sin), dim=-1
        ).bfloat16()

    attended = F.scaled_dot_product_attention(
        turn(q), turn(k), v, attn_mask=batch.visible[:, None, None, :], scale=1.0
    )
    x = x + linear(attended.transpose(1, 2).flatten(-2), weights, f"{time}.o")
    group = "layer.1.self_attention"
    normalized = rms_norm(x, weights["layer.1.layer_norm.weight"], eps)
    return x + linear(linear(normalized, weights, f"{group}.v"), weights, f"{group}.o")


def rms_norm(x, weight, eps):
    """Accumulate the RMSNorm in FP32 and feed BF16 activations to the rounded matmuls."""
    return F.rms_norm(x.float(), weight.shape, weight.float(), eps).bfloat16()


def round_layer(raw, batches, config, device):
    """Round attention first, then calibrate wi and wo on the states they actually read."""
    for name in ATTENTION:
        key = name + ".weight"
        raw[key] = quantize(raw[key].to(device), "bfp8").bfloat16().cpu()
    if batches is None:
        for name in MLP:
            key = name + ".weight"
            raw[key] = quantize(raw[key].to(device), "bfp8").bfloat16().cpu()
        return

    d, f = config["d_model"], config["d_ff"]
    eps = config["layer_norm_epsilon"]
    wi, wo = (name + ".weight" for name in MLP)
    weights = {name: w.to(device) for name, w in raw.items() if name not in (wi, wo)}
    gain = weights["layer.2.layer_norm.weight"]
    wi_hessian = Hessian(d, dtype=torch.float32)
    for batch in batches:
        batch.x = rounded_attention(batch, weights, config["num_heads"], eps)
        norm = rms_norm(batch.x, gain, eps)
        wi_hessian.add(norm[batch.visible])
    wi_prep = gptq_prep(wi_hessian.get(), damp=0.1)
    del wi_hessian
    wi_rounded = round_proj(raw[wi].to(device), "bfp4", wi_prep, "exp").bfloat16()
    del wi_prep
    wo_hessian = Hessian(f, dtype=torch.float32)
    for batch in batches:
        norm = rms_norm(batch.x, gain, eps)
        wo_hessian.add(F.silu(F.linear(norm, wi_rounded))[batch.visible])
    wo_prep = gptq_prep(wo_hessian.get(), damp=0.1)
    del wo_hessian
    wo_rounded = round_proj(raw[wo].to(device), "bfp4", wo_prep, "exp").bfloat16()
    for batch in batches:
        norm = rms_norm(batch.x, gain, eps)
        batch.x = batch.x + F.linear(F.silu(F.linear(norm, wi_rounded)), wo_rounded)
    raw[wi], raw[wo] = wi_rounded.cpu(), wo_rounded.cpu()


def source_revision(checkpoint, revision):
    """Use the revision recorded by a public Hugging Face local-dir download."""
    download = checkpoint.dir / ".cache/huggingface/download"
    revisions = {revision} if revision else set()
    for name in ("config.json", "model.safetensors"):
        metadata = download / f"{name}.metadata"
        if metadata.is_file():
            revisions.add(metadata.read_text().partition("\n")[0])
    if len(revisions) != 1 or not re.fullmatch(r"[0-9a-f]{40}", next(iter(revisions))):
        raise ValueError("Chronos-3 needs one matching source revision (use --source-revision)")
    return revisions.pop()


def _fp16_weights(checkpoint, names):
    tensors = checkpoint._read(names)
    for key, tensor in tensors.items():
        if tensor.dtype != torch.float16:
            raise ValueError(f"{key}: expected an FP16 source tensor")
    return tensors


def _layer_formats(variant):
    formats = dict.fromkeys(ATTENTION, "bfp8") | dict.fromkeys(MLP, variant)
    return {name: {"format": fmt, "online": False} for name, fmt in formats.items()}


def small_mixed_manifest(manifest):
    """Record the small BFP4 recipe's BFP8 final block and three quantile head matrices."""
    if (manifest.get("model"), manifest.get("variant")) != ("chronos-3-small", "bfp4"):
        raise ValueError("The mixed Chronos-3 recipe requires small BFP4")
    last = str(SIZES["small"][0] - 1)
    return {
        **manifest,
        "recipe": SMALL_BFP4_RECIPE,
        "layers": {**manifest["layers"], last: _layer_formats("bfp8")},
        "global_linears": {name: {"format": "bfp8", "online": False} for name in QUANTILE_HEAD},
    }


def round_quantile_head(checkpoint, device):
    """Round the original FP16 quantile matrices directly to the BFP8 grid."""
    names = [name + ".weight" for name in QUANTILE_HEAD]
    tensors = {
        name: quantize(w.to(device), "bfp8").bfloat16()
        for name, w in _fp16_weights(checkpoint, names).items()
    }
    for name, value in tensors.items():
        if not on_grid(value, "bfp8"):
            raise ValueError(f"{name}: not on the bfp8 grid")
    return {name: value.cpu() for name, value in tensors.items()}


@torch.no_grad()
def export_chronos3(cfg, checkpoint, out, variant, device, revision):
    """Export either fixed Chronos-3 variant as a sharded public CPU-compatible checkpoint."""
    name = cfg["model"]["name"]
    size = name.removeprefix("chronos-3-")
    source = json.loads((checkpoint.dir / "config.json").read_text())
    dimensions = tuple(source[k] for k in ("num_layers", "d_model", "d_ff", "num_heads"))
    if source["model_type"] != "chronos3" or SIZES.get(size) != dimensions:
        raise ValueError(f"Chronos-3 source dimensions do not match {name}")
    if source["dtype"] != "float16" or tuple(source["chronos_config"]["quantiles"]) != QUANTILES:
        raise ValueError("Chronos-3 source needs the public FP16 checkpoint and native quantiles")
    if variant not in ("bfp4", "bfp8") or cfg["quant"]["damp"] != 0.1:
        raise ValueError("Chronos-3 supports bfp4 GPTQ with damp=0.1 and bfp8 round-to-nearest")
    recipe = cfg["quant"].get("bfp4_recipe")
    if recipe is not None and (size != "small" or recipe != SMALL_BFP4_RECIPE):
        raise ValueError(f"Unsupported Chronos-3 BFP4 recipe {recipe!r} for {name}")
    mixed = variant == "bfp4" and recipe == SMALL_BFP4_RECIPE
    revision = source_revision(checkpoint, revision)
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out}: the output directory is not empty")
    out.parent.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()

    rounding = {"method": "rtn"}
    if variant == "bfp4":
        rounding = {
            "method": "exp",
            "damp": 0.1,
            "formats": ["bfp4"],
            "exponent_offsets": list(EXP_OFFSETS),
        }
    manifest = {
        "family": "chronos3",
        "model": name,
        "source_model": f"amazon/{name}",
        "source_revision": revision,
        "variant": variant,
        "rounding": rounding,
        "calibration": {**CALIBRATION, "applied": variant == "bfp4"},
        "quantile_increment_scale": quantile_scales(),
        "layers": {},
    }
    weight_map = {}

    def save(shard, tensors):
        save_file(
            {k: v.contiguous() for k, v in tensors.items()},
            str(stage / shard),
            metadata={"format": "pt"},
        )
        weight_map.update(dict.fromkeys(tensors, shard))

    def keep(names):
        return {key: tensor.bfloat16() for key, tensor in _fp16_weights(checkpoint, names).items()}

    with (
        TemporaryDirectory(prefix=f".{out.name}-", dir=out.parent) as staging,
        torch.device(device),
    ):
        stage = Path(staging)
        batch = None
        if variant == "bfp4":
            names = [
                k
                for k in checkpoint.index
                if k.startswith(("input_patch_embedding.", "frame.mlp."))
            ]
            names += ["text.sentinel.weight", "shared.weight"]
            embeddings = keep(names)
            batch = list(calibration_batches({k: p.to(device) for k, p in embeddings.items()}))
            visible = sum(int(b.visible.sum()) for b in batch)
            if visible != CALIBRATION["visible_rows"]:
                raise ValueError(
                    f"Chronos-3 expected {CALIBRATION['visible_rows']} visible rows, found {visible}"
                )
            print(
                f"{name}: calibration {CALIBRATION['series_count']} series, {visible} visible rows",
                flush=True,
            )
        else:
            embeddings = {}

        for i in range(source["num_layers"]):
            prefix = f"encoder.block.{i}."
            layer_variant = "bfp8" if mixed and i == source["num_layers"] - 1 else variant
            formats = _layer_formats(layer_variant)
            names = [k for k in checkpoint.index if k.startswith(prefix)]
            raw = {k.removeprefix(prefix): w for k, w in _fp16_weights(checkpoint, names).items()}
            projections = {p + ".weight" for p in formats}
            raw = {k: w if k in projections else w.bfloat16() for k, w in raw.items()}
            round_layer(raw, batch if layer_variant == "bfp4" else None, source, device)
            for p, record in formats.items():
                w = raw[p + ".weight"]
                form = record["format"]
                if not on_grid(w.to(device), form):
                    raise ValueError(f"{prefix}{p}: not on the {form} grid")
            save(f"layers-{i:02d}.safetensors", {prefix + k: w for k, w in raw.items()})
            manifest["layers"][str(i)] = formats
            print(f"layer {i}: {time.monotonic() - start:.0f} s", flush=True)

        head = [
            k
            for k in checkpoint.index
            if k.startswith(("output_patch_embedding.", "encoder.final_layer_norm."))
        ]
        rounded_head = round_quantile_head(checkpoint, device) if mixed else {}
        save(
            "head.safetensors", {**keep([k for k in head if k not in rounded_head]), **rounded_head}
        )
        if mixed:
            manifest = small_mixed_manifest(manifest)
        rest = sorted(checkpoint.index.keys() - weight_map.keys() - embeddings.keys())
        save("rest.safetensors", {**embeddings, **keep(rest)})
        source["dtype"] = "bfloat16"
        (stage / "config.json").write_text(json.dumps(source, indent=2) + "\n")
        (stage / "quant4.json").write_text(json.dumps(manifest, indent=2) + "\n")
        index = {"metadata": {"quant4": variant}, "weight_map": weight_map}
        (stage / "model.safetensors.index.json").write_text(json.dumps(index, indent=2) + "\n")
        (stage / "holdout.csv").write_bytes(holdout_csv())
        stage.replace(out)
    print(f"{out}: {variant}, {time.monotonic() - start:.0f} s", flush=True)
    return out
