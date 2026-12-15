#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Check that every quantized matrix of this checkpoint lies exactly on its block floating-point grid.

The checkpoint stores bf16 values. `quant4.json` names each linear projection's format per layer:
bfp4 = TT-NN's bfloat4_b (BFP4), bfp8 = bfloat8_b (BFP8). TT-NN multiplies x @ W with W laid out
[in, out] (the transpose of the PyTorch weight), and in tile layout each block of 16 consecutive
values of a row (16 output channels of one input channel) shares one 8-bit exponent: the largest
exponent of the 16. Each value keeps a sign and a 3-bit (BFP4) or 7-bit (BFP8) mantissa. A value is
on the grid when re-quantizing it with its block's exponent gives it back unchanged; then TT-NN's
packer stores it as it is.

For a GR-1 policy export, verify the tile records and the dtype of every raw BF16 parameter.

A top-level `qkv_row_order` in `quant4.json` names a row order (see row_order.py) that is applied to
each fused `self_attn.q_k_v_proj` before it is checked.

Needs only torch and safetensors (no Tenstorrent software), and `packed.py` of `tensix_bfp/`
(or a copy of it next to this file).

Usage: python verify_grid.py [MODEL_DIR] [--layers 0,1,...]
Exit status 0 when every listed matrix is on its grid, 1 otherwise.
"""

import argparse
import json
import os
import sys

import torch
from safetensors import safe_open

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "tensix_bfp")]
try:
    import packed as packed_checkpoint  # noqa: E402
    import row_order  # noqa: E402
except ModuleNotFoundError as e:
    if e.name not in ("packed", "row_order"):
        raise
    raise SystemExit(
        f"ERROR: {e.name}.py is missing: this script needs packed.py (tensix_bfp/packed.py) and "
        "row_order.py (tools/row_order.py) of github.com/XylolabsInc/tensix-bfp-gptq beside it"
    ) from None

MANTISSA_BITS = {"bfp4": 3, "bfp8": 7}


def quantized_weights(manifest, weight_map, layers=None):
    """Every declared quantized tensor once, whichever sections of the manifest name it."""
    return packed_checkpoint.declared_tensors(manifest, weight_map, layers)


def on_grid(w_in_out: torch.Tensor, bits: int) -> torch.Tensor:
    """Re-quantize a [in, out] matrix to its block grid; return the re-quantized matrix (float32)."""
    x = w_in_out.float()
    rows, cols = x.shape
    pad = (-cols) % 16
    if pad:
        x = torch.nn.functional.pad(x, (0, pad))
    blocks = x.reshape(rows, -1, 16)
    # the biased exponent field of each value (float32 and bf16 share the 8-bit exponent)
    expo = (blocks.abs().view(torch.int32) >> 23) & 0xFF
    shared = expo.amax(dim=-1, keepdim=True)  # the block's exponent: its largest
    # step of the mantissa grid: a value with the shared exponent is 1.f x 2^(E-127);
    # with `bits` mantissa bits (the leading one included) the step is 2^(E-127-(bits-1))
    step = torch.ldexp(
        torch.ones_like(shared, dtype=torch.float32), (shared - 127 - (bits - 1)).to(torch.int32)
    )
    m = torch.round(blocks.abs() / step)  # torch.round rounds half to even
    m = m.clamp(max=2**bits - 1)
    q = torch.sign(blocks) * m * step
    q = torch.where(expo == 0, 0, q)
    q = q.reshape(rows, -1)[:, :cols]
    return q


def index_weight_map(model_dir):
    """The index's weight map; exits with the error when a shard name leaves the directory."""
    index = os.path.join(model_dir, packed_checkpoint.INDEX)
    if not os.path.exists(index):
        raise SystemExit(f"ERROR: {index} is missing")
    try:
        return packed_checkpoint.shards(model_dir)
    except ValueError as e:
        raise SystemExit(f"ERROR: {e}") from None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("model_dir", nargs="?", default=".")
    ap.add_argument(
        "--layers",
        help="layer numbers to check; the quantized LM head, global linears and extra matrices "
        "are always checked",
    )
    a = ap.parse_args()
    return max(check_component(str(d), a) for d in packed_checkpoint.component_dirs(a.model_dir))


def check_component(d, a):
    """Check the matrices declared by one index and its matching quant4.json."""
    manifest = json.load(open(os.path.join(d, "quant4.json")))
    order = row_order.check_declared(manifest)
    config = row_order.load_config(d, order)
    weight_map = index_weight_map(d)
    want = set(a.layers.split(",")) if a.layers else None
    weights = list(quantized_weights(manifest, weight_map, want))
    records = None
    if manifest.get("model") == "RLDX-1.1-FT-GR1":
        try:
            records = packed_checkpoint.read_manifest(d)["tensors"]
        except (OSError, TypeError, ValueError) as e:
            raise SystemExit(f"ERROR: {e}") from None
        declared = dict(quantized_weights(manifest, weight_map))
        if declared != {name: rec.get("format") for name, rec in records.items()}:
            raise SystemExit("ERROR: packed tensors and quant4.json declare different formats")
        variant = manifest.get("variant")
        if variant not in ("bfp8", "bfp4"):
            raise SystemExit(f"ERROR: unknown GR-1 variant {variant!r}")
        for name, fmt in declared.items():
            if fmt == "bfp4" and not (
                variant == "bfp4"
                and name.startswith("backbone.qwen_model.model.language_model.layers.")
            ):
                raise SystemExit(f"ERROR: {name} requires bfp8 or bf16")
        for shard in set(weight_map.values()):
            with safe_open(os.path.join(d, shard), "pt") as handle:
                for name in handle.keys():  # noqa: SIM118
                    if name not in declared and handle.get_slice(name).get_dtype() != "BF16":
                        raise SystemExit(f"ERROR: {name} requires a bf16 parameter")
    checked, off = 0, 0
    handles = {}
    for name, fmt in weights:
        f = weight_map[name]
        if f not in handles:
            handles[f] = safe_open(os.path.join(d, f), "pt")
        w = handles[f].get_tensor(name)
        if records is not None:
            issues = packed_checkpoint.check_tensor(w, records[name])
            checked += 1
            if issues:
                off += 1
                print(f"OFF GRID: {name} ({fmt}): {', '.join(issues)}")
            continue
        mats = w if w.dim() == 3 else w.unsqueeze(0)  # experts: [E, out, in]
        bad = 0
        for m in mats:
            m = row_order.reorder(m, name, config, order)
            w_in_out = m.t().contiguous()
            bad += int(not torch.equal(on_grid(w_in_out, MANTISSA_BITS[fmt]), w_in_out.float()))
        checked += 1
        if bad:
            off += 1
            print(f"OFF GRID: {name} ({fmt}), {bad} of {len(mats)} matrices")
    print(f"{checked} matrices checked, {off} off the grid")
    return 0 if off == 0 and checked > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
