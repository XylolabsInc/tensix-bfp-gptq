# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Load, check and write packed checkpoints: BFP4 and BFP8 matrices stored as TT-NN tile bytes.

A packed checkpoint stores each quantized matrix as the bytes TT-NN keeps for a bfloat4_b or
bfloat8_b tensor in tile layout (4.5 or 8.5 bits a weight) instead of bf16 values on the grid.
`tensix_pack.json` lists the packed tensors; every other tensor is stored as it was.

Format "tensix-bfp-tiles", version 1:

- A packed tensor is U8 [n_tiles, tile_bytes], tile_bytes 576 (BFP4) or 1088 (BFP8), or
  [experts, n_tiles, tile_bytes] for a 3-D tensor. Its record in `tensix_pack.json` gives `format`,
  `stored_shape` (its shape in the bf16 checkpoint), `orientation` (`transposed`: each matrix's last
  two axes swapped, TT-NN's [in, out] for a PyTorch [out, in] weight; `as_stored`: no swap),
  `packed_shape` (one matrix after orientation, both axes multiples of 32), `tiles`, `bytes` and
  `bf16_sha256`. A tensor rounded when it was packed also has `"quantized_at_pack": "ttnn"` and
  `source_sha256`, the SHA-256 of the tensor it was rounded from.
- Tiles are 32x32, in row-major tile order, each cut into four 16x16 faces: top-left, top-right,
  bottom-left, bottom-right. A tile's bytes are 64 shared exponents (byte 16 f + r for row r of
  face f, biased by 127), then the faces' values row by row: BFP8 a byte each (bit 7 the sign,
  bits 0-6 the magnitude m), BFP4 a nibble each, the first of a pair in the low nibble (bit 3 the
  sign, bits 0-2 m).
- A value is sign * m / 2^(k-1) * 2^(e-127), k = 7 for BFP8 and 3 for BFP4, e its row's exponent.
  A row's exponent is the largest exponent of its 16 values. A zero is stored with sign 0, so a
  -0.0 of the bf16 checkpoint loads as +0.0.
- `bf16_sha256` is the SHA-256 of the decoded tensor's bf16 bytes in `stored_shape`, row-major,
  little-endian.

This file needs only torch and safetensors, and also works on its own, copied next to a checkpoint.

Usage:
  python packed.py verify PACKED_DIR             decode and check every packed tensor
  python packed.py unpack PACKED_DIR OUT_DIR     write the bf16 checkpoint, loadable by Transformers
  python packed.py pack BF16_DIR OUT_DIR [--at-pack REGEX=FMT ...]
                                                 pack a bf16-grid export (it needs quant4.json)

In Python, load_bf16(PACKED_DIR) returns {name: tensor} with the packed tensors decoded to bf16
and the others as stored; iter_bf16() yields them one at a time.
"""

import argparse
import ctypes
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path, PurePosixPath, PureWindowsPath

import torch
from safetensors import SafetensorError, safe_open
from safetensors.torch import save_file

FORMAT = "tensix-bfp-tiles"
FORMAT_VERSION = 1
TILE = 32
FACE = 16
MANTISSA_BITS = {"bfp4": 3, "bfp8": 7}
TILE_BYTES = {"bfp4": 64 + 512, "bfp8": 64 + 1024}
ORIENTATIONS = ("transposed", "as_stored")
PACK_JSON = "tensix_pack.json"
INDEX = "model.safetensors.index.json"

__all__ = [
    "FORMAT",
    "FORMAT_VERSION",
    "TILE_BYTES",
    "declared_tensors",
    "decode",
    "encode",
    "iter_bf16",
    "load_bf16",
    "pack",
    "pack_tensor",
    "sha256",
    "unpack",
    "unpack_tensor",
    "verify",
]


# --- tiles ---------------------------------------------------------------------------------------


def _fmt_bits(fmt):
    if fmt not in MANTISSA_BITS:
        raise ValueError(f"format {fmt!r}: bfp4 or bfp8")
    return MANTISSA_BITS[fmt]


def _to_faces(m):
    """[R, C] -> [tiles, 4, 16, 16]: tiles in row-major order, faces top-left, top-right,
    bottom-left, bottom-right."""
    r, c = m.shape
    return (
        m.reshape(r // TILE, 2, FACE, c // TILE, 2, FACE)
        .permute(0, 3, 1, 4, 2, 5)
        .reshape(-1, 4, FACE, FACE)
    )


def _from_faces(f, r, c):
    """The inverse of _to_faces."""
    return f.reshape(r // TILE, c // TILE, 2, 2, FACE, FACE).permute(0, 2, 4, 1, 3, 5).reshape(r, c)


def _pow2(p):
    """2^p as float32 for integers p in [-126, 127], built from its bits."""
    return ((p + 127).to(torch.int32) << 23).view(torch.float32)


def _codes(faces, fmt):
    """(exponents [T, 4, 16], codes [T, 4, 16, 16]), uint8, of float32 faces, rounded as stock TT-NN
    rounds when it packs: a face row shares its largest exponent field, each value's mantissa
    (leading one included) is shifted to it and rounded to nearest even to k bits, then clamped at
    2^k - 1; a value whose exponent field is 0 becomes 0, and a zero gets sign 0."""
    k = _fmt_bits(fmt)
    b = faces.contiguous().view(torch.int32)
    exp = (b >> 23) & 0xFF
    shared = exp.amax(-1, keepdim=True)
    m = ((b & 0x7FFFFF) | 0x800000) >> (shared - exp).clamp(max=31)
    shift = 24 - k
    rest = m & ((1 << shift) - 1)
    m = m >> shift
    tie = 1 << (shift - 1)
    m = m + ((rest > tie) | ((rest == tie) & ((m & 1) == 1))).to(torch.int32)
    m = m.clamp(max=(1 << k) - 1)
    m = torch.where(exp == 0, torch.zeros_like(m), m)
    sign = ((b < 0) & (m != 0)).to(torch.int32)
    return shared.squeeze(-1).to(torch.uint8), ((sign << k) | m).to(torch.uint8)


def _values(exps, codes, fmt):
    """float32 values [T, 4, 16, 16] of exponents and codes; a zero magnitude decodes to +0.0."""
    k = _fmt_bits(fmt)
    mag = (codes & ((1 << k) - 1)).float()
    p = exps.to(torch.int32).unsqueeze(-1) - (127 + k - 1)
    hi = p.clamp(min=-126)
    v = mag * _pow2(hi) * _pow2(p - hi)  # both factors powers of two: exact
    return torch.where(((codes >> k) == 1) & (mag != 0), -v, v)


def _split(tiles, fmt):
    """(exponents [T, 4, 16], codes [T, 4, 16, 16]) of tile bytes [T, tile_bytes]."""
    t = tiles.shape[0]
    exps = tiles[:, :64].reshape(t, 4, FACE)
    body = tiles[:, 64:]
    if fmt == "bfp4":
        body = torch.stack((body & 0xF, body >> 4), dim=-1)
    return exps, body.reshape(t, 4, FACE, FACE)


def encode(matrix, fmt, exact=True):
    """Tile bytes [n_tiles, tile_bytes] (uint8) of a [R, C] matrix, R and C multiples of 32, in
    fmt ("bfp4" or "bfp8"). With exact (the default) every value must lie on its grid already
    (-0.0 is stored as +0.0), or a ValueError is raised. With exact=False the values are rounded as
    stock TT-NN rounds them when it packs a tensor (ttnn.as_tensor)."""
    k = _fmt_bits(fmt)
    if matrix.dim() != 2 or matrix.shape[0] % TILE or matrix.shape[1] % TILE:
        raise ValueError(f"shape {list(matrix.shape)}: a matrix with both axes multiples of {TILE}")
    x = _to_faces(matrix.detach().cpu().float())
    exps, codes = _codes(x, fmt)
    if exact:
        off = int((_values(exps, codes, fmt) != x).sum())  # -0.0 == +0.0
        if off:
            raise ValueError(f"{off} values are not on the {fmt} grid")
    t = exps.shape[0]
    codes = codes.reshape(t, 4 * FACE * FACE)
    if k == 3:
        codes = codes[:, 0::2] | (codes[:, 1::2] << 4)
    return torch.cat([exps.reshape(t, 64), codes], dim=1).contiguous()


def decode(tiles, fmt, shape):
    """The bf16 [R, C] matrix (shape) of tile bytes [n_tiles, tile_bytes] in fmt."""
    r, c = shape
    _fmt_bits(fmt)
    want = [(r // TILE) * (c // TILE), TILE_BYTES[fmt]]
    if r % TILE or c % TILE or tiles.dtype != torch.uint8 or list(tiles.shape) != want:
        raise ValueError(
            f"{tiles.dtype} {list(tiles.shape)}: tiles of {fmt} {[r, c]} are uint8 {want}"
        )
    exps, codes = _split(tiles, fmt)
    return _from_faces(_values(exps, codes, fmt), r, c).to(torch.bfloat16)


# --- tensors -------------------------------------------------------------------------------------


def sha256(t):
    """SHA-256 of a tensor's bytes, row-major, as stored on a little-endian machine."""
    if sys.byteorder != "little":
        raise RuntimeError("sha256: needs a little-endian machine")
    t = t.detach().cpu().contiguous()
    h = hashlib.sha256()
    n = t.numel() * t.element_size()
    if n:
        h.update(memoryview((ctypes.c_ubyte * n).from_address(t.data_ptr())))
    return h.hexdigest()


def _oriented(w, orientation):
    """The matrices [n, R, C] a 2-D or 3-D tensor packs as."""
    if w.dim() not in (2, 3):
        raise ValueError(f"shape {list(w.shape)}: a 2-D or 3-D tensor")
    if orientation not in ORIENTATIONS:
        raise ValueError(f"orientation {orientation!r}: one of {ORIENTATIONS}")
    mats = w if w.dim() == 3 else w.unsqueeze(0)
    return mats.transpose(1, 2) if orientation == "transposed" else mats


def pack_tensor(w, fmt, orientation="transposed", at_pack=False):
    """(uint8 tile bytes, tensix_pack.json record) of a 2-D or 3-D tensor (3-D: one matrix per
    entry of the first axis). The values must lie on fmt's grid, unless at_pack: then they are
    rounded as stock TT-NN rounds them, and the record says so."""
    mats = _oriented(w, orientation)
    r, c = mats.shape[1:]
    out = torch.stack([encode(m, fmt, exact=not at_pack) for m in mats])
    out = out if w.dim() == 3 else out[0]
    rec = {
        "format": fmt,
        "stored_shape": list(w.shape),
        "orientation": orientation,
        "packed_shape": [r, c],
        "tiles": [r // TILE, c // TILE],
        "bytes": out.numel(),
    }
    rec["bf16_sha256"] = sha256(_decode_tensor(out, rec))
    if at_pack:
        rec["quantized_at_pack"] = "ttnn"
        rec["source_sha256"] = sha256(w)
    return out, rec


def _record_problems(packed, rec):
    """What is wrong with a record, or with the tensor against it."""
    fmt, shape = rec.get("format"), rec.get("stored_shape")
    if fmt not in MANTISSA_BITS:
        return [f"format {fmt!r}: bfp4 or bfp8"]
    if rec.get("orientation") not in ORIENTATIONS:
        return [f"orientation {rec.get('orientation')!r}: one of {ORIENTATIONS}"]
    if not isinstance(shape, list) or len(shape) not in (2, 3):
        return [f"stored_shape {shape!r}: 2 or 3 axes"]
    if any(type(n) is not int or n < 1 for n in shape):
        return [f"stored_shape {shape!r}: positive integer axes"]
    r, c = shape[-2:] if rec["orientation"] == "as_stored" else shape[:-3:-1]
    if rec.get("packed_shape") != [r, c] or r % TILE or c % TILE:
        return [f"packed_shape {rec.get('packed_shape')!r}: {[r, c]}, both multiples of {TILE}"]
    if rec.get("tiles") != [r // TILE, c // TILE]:
        return [f"tiles {rec.get('tiles')!r}: {[r // TILE, c // TILE]}"]
    want = [r * c // (TILE * TILE), TILE_BYTES[fmt]]
    if len(shape) == 3:
        want = [shape[0], *want]
    if packed.dtype != torch.uint8 or list(packed.shape) != want:
        return [f"{packed.dtype} {list(packed.shape)}: uint8 {want}"]
    if rec.get("bytes") != packed.numel():
        return [f"bytes {rec.get('bytes')!r}: {packed.numel()}"]
    if not re.fullmatch(r"[0-9a-f]{64}", str(rec.get("bf16_sha256"))):
        return [f"bf16_sha256 {rec.get('bf16_sha256')!r}: 64 lowercase hex digits"]
    return []


def unpack_tensor(packed, rec):
    """The bf16 tensor, in rec's stored_shape, of a packed tensor and its tensix_pack.json record."""
    problems = _record_problems(packed, rec)
    if problems:
        raise ValueError("; ".join(problems))
    return _decode_tensor(packed, rec)


def _decode_tensor(packed, rec):
    """unpack_tensor without the record check."""
    mats = packed if packed.dim() == 3 else packed.unsqueeze(0)
    out = torch.stack([decode(t, rec["format"], rec["packed_shape"]) for t in mats])
    if rec["orientation"] == "transposed":
        out = out.transpose(1, 2)
    return (out if packed.dim() == 3 else out[0]).contiguous()


def check_tensor(packed, rec):
    """Problems of one packed tensor: its record and shape, zeros stored with sign 1, decoded values
    that miss bf16_sha256, and bytes that differ from the encoding of the decoded values (the
    exponent and the zeros stock TT-NN writes). An empty list when it is sound."""
    problems = _record_problems(packed, rec)
    if problems:
        return problems
    fmt = rec["format"]
    k = MANTISSA_BITS[fmt]
    _, codes = _split(packed.reshape(-1, TILE_BYTES[fmt]), fmt)
    signed = int((codes == (1 << k)).sum())
    if signed:
        problems.append(f"{signed} zeros stored with sign 1")
    t = unpack_tensor(packed, rec)
    if sha256(t) != rec.get("bf16_sha256"):
        problems.append("decoded values do not match bf16_sha256")
    mats = packed.reshape(-1, *packed.shape[-2:])
    for i, m in enumerate(_oriented(t, rec["orientation"])):
        if not torch.equal(encode(m, fmt), mats[i]):
            problems.append("bytes differ from the encoding of the decoded values")
            break
    return problems


# --- checkpoints ---------------------------------------------------------------------------------


def _check_shard_name(name, index):
    """name, when it is a plain file name ending in .safetensors; a ValueError naming it and the
    index file otherwise (the names of an index file are untrusted input)."""
    bad = (
        not isinstance(name, str)
        or not name.endswith(".safetensors")
        or name in (".", "..")
        or any(c in name for c in "/\\\0")
        or PurePosixPath(name).is_absolute()
        or PureWindowsPath(name).drive != ""
        or PureWindowsPath(name).root != ""
    )
    if bad:
        raise ValueError(f"{index}: shard name {name!r} is not a plain .safetensors file name")
    return name


def shards(model_dir):
    """{tensor name: shard file name} of a checkpoint directory: its index, or every .safetensors.
    A shard name of the index must be a plain file name ending in .safetensors, or a ValueError
    names it and the index file."""
    d = Path(model_dir)
    if (d / INDEX).exists():
        index = json.loads((d / INDEX).read_text())
        weight_map = index.get("weight_map") if isinstance(index, dict) else None
        if not isinstance(weight_map, dict):
            raise ValueError(f"{d / INDEX}: weight_map is missing or not an object")
        for tensor, shard in weight_map.items():
            if not isinstance(shard, str):
                raise ValueError(f"{d / INDEX}: weight_map entry {tensor!r} is not a string")
            _check_shard_name(shard, d / INDEX)
        return weight_map
    names = {}
    for f in sorted(d.glob("*.safetensors")):
        with safe_open(str(f), framework="pt") as g:
            for k in g.keys():  # noqa: SIM118 (a safe_open handle, not a dict)
                names[k] = f.name
    return names


def read_manifest(model_dir):
    """tensix_pack.json of a packed checkpoint, checked to be a format this file reads."""
    m = json.loads((Path(model_dir) / PACK_JSON).read_text())
    if not isinstance(m, dict):
        raise ValueError(f"{PACK_JSON}: expected an object")
    if m.get("format") != FORMAT:
        raise ValueError(f"{PACK_JSON}: format {m.get('format')!r}, not {FORMAT!r}")
    if m.get("format_version") != FORMAT_VERSION:
        raise ValueError(
            f"{PACK_JSON}: format_version {m.get('format_version')!r}; this loader reads "
            f"version {FORMAT_VERSION}"
        )
    if m.get("tile") != [TILE, TILE] or m.get("face") != [FACE, FACE]:
        raise ValueError(f"{PACK_JSON}: tile {m.get('tile')!r}, face {m.get('face')!r}")
    if not isinstance(m.get("tensors"), dict):
        raise TypeError(f"{PACK_JSON}: tensors is not an object")
    for name, rec in m["tensors"].items():
        if not isinstance(rec, dict):
            raise TypeError(f"{PACK_JSON}: the record of tensor {name!r} is not an object")
    return m


def _dtypes(path):
    """{tensor name: safetensors dtype string} from a file's header."""
    with open(path, "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(n))
    return {k: v["dtype"] for k, v in header.items() if k != "__metadata__"}


def _shard_problems(d, weight_map, required):
    """Check physical ownership before reading or writing tensor contents."""
    owners, seen, problems = {}, set(), []
    for shard in sorted(set(weight_map.values())):
        with safe_open(str(d / shard), framework="pt") as g:
            for name in g.keys():  # noqa: SIM118
                if name in owners:
                    problems.append(f"{name}: duplicate tensor in {owners[name]} and {shard}")
                else:
                    owners[name] = shard
                if weight_map.get(name) == shard:
                    seen.add(name)
    for name in sorted(set(required) - set(weight_map)):
        problems.append(f"{name}: listed but in no shard")
    for name in sorted(set(weight_map) - seen):
        problems.append(f"{name}: missing from its indexed shard")
    return problems


def _check_shards(d, weight_map, required):
    problems = _shard_problems(d, weight_map, required)
    if problems:
        raise ValueError("; ".join(problems))


def _shard(d, shard, records, check):
    """(name, tensor) of one shard, packed tensors decoded."""
    with safe_open(str(d / shard), framework="pt") as g:
        for name in g.keys():  # noqa: SIM118 (a safe_open handle, not a dict)
            t = g.get_tensor(name)
            rec = records.get(name)
            if rec is not None:
                t = unpack_tensor(t, rec)
                if check and sha256(t) != rec["bf16_sha256"]:
                    raise ValueError(f"{name}: decoded values do not match bf16_sha256")
            yield name, t


def iter_bf16(model_dir, check=True):
    """(name, tensor) for every tensor of a packed checkpoint, one shard at a time: the packed
    tensors decoded to bf16 in their stored shape, the others as stored. With check (the default)
    a packed tensor whose decoded values miss its bf16_sha256 raises a ValueError."""
    d = Path(model_dir)
    records = read_manifest(d)["tensors"]
    weight_map = shards(d)
    _check_shards(d, weight_map, records)
    for shard in sorted(set(weight_map.values())):
        yield from _shard(d, shard, records, check)


def load_bf16(model_dir, check=True):
    """{name: tensor} of a packed checkpoint (see iter_bf16), for load_state_dict."""
    return dict(iter_bf16(model_dir, check))


def component_dirs(model_dir):
    """The root index and, for a speech export, the bundled 12 Hz tokenizer's index."""
    root = Path(model_dir)
    yield root
    manifest = root / "quant4.json"
    if (
        manifest.is_file()
        and json.loads(manifest.read_bytes()).get("layer_prefix") == "talker.model.layers."
    ):
        child = root / "speech_tokenizer"
        if child.is_symlink() or not child.is_dir():
            raise ValueError(f"{child}: expected a bundled tokenizer directory")
        yield child


def verify(model_dir):
    """Verify every component of the distribution, including the speech tokenizer's hashes."""
    problems, checked = [], 0
    try:
        for path in component_dirs(model_dir):
            errors, count = _verify(path)
            problems.extend(errors)
            checked += count
    except (ValueError, OSError) as exc:
        problems.append(str(exc))
    return problems, checked


def _verify(model_dir):
    """(problems, number of packed tensors checked) of a packed checkpoint: check_tensor for each
    tensor tensix_pack.json lists, listed tensors no shard holds, and U8 tensors it does not list."""
    d = Path(model_dir)
    problems, checked = [], 0
    try:
        records = read_manifest(d)["tensors"]
        weight_map = shards(d)
        problems = _shard_problems(d, weight_map, records)
        for shard in sorted(set(weight_map.values())):
            dtypes = _dtypes(d / shard)
            with safe_open(str(d / shard), framework="pt") as g:
                for name in g.keys():  # noqa: SIM118 (a safe_open handle, not a dict)
                    rec = records.get(name)
                    if rec is None:
                        if dtypes[name] == "U8":
                            problems.append(f"{name}: a U8 tensor {PACK_JSON} does not list")
                        continue
                    checked += 1
                    try:
                        issues = check_tensor(g.get_tensor(name), rec)
                    except (OSError, TypeError, ValueError, SafetensorError) as e:
                        issues = [str(e)]
                    problems += [f"{name}: {p}" for p in issues]
    except (OSError, TypeError, ValueError, SafetensorError) as e:
        problems.append(str(e))
    return problems, checked


def _copy_files(src, dst, skip):
    for f in sorted(src.iterdir()):
        if (
            f.is_file()
            and not f.name.startswith(".")
            and f.suffix != ".safetensors"
            and f.name not in skip
        ):
            shutil.copy2(f, dst / f.name)


def _out_dir(out_dir, names=()):
    """The empty output directory, created; a ValueError when it is a symbolic link, or when one
    of the shard names is not a plain file name or already exists there as a symbolic link."""
    o = Path(out_dir)
    if o.is_symlink():
        raise ValueError(f"{o}: the output directory is a symbolic link")
    for name in (*(_check_shard_name(n, "output") for n in names), INDEX):
        if (o / name).is_symlink():
            raise ValueError(f"{o / name}: the output shard path is a symbolic link")
    if o.exists() and any(o.iterdir()):
        raise SystemExit(f"{o}: the output directory is not empty")
    o.mkdir(parents=True, exist_ok=True)
    return o


@contextmanager
def _staged_output(out_dir, names):
    """Stage output beside the destination and publish it only after all writes succeed, with the
    destination's mode (the staging directory is created 0700)."""
    destination = _out_dir(out_dir, names)
    with tempfile.TemporaryDirectory(prefix=f".{destination.name}-", dir=destination.parent) as tmp:
        yield Path(tmp)
        os.chmod(tmp, destination.stat().st_mode & 0o7777)
        os.replace(tmp, destination)


def unpack(model_dir, out_dir, check=True):
    """Write the bf16 checkpoint of a packed one to out_dir: the same shards and tensor names with
    the packed tensors decoded, and the other files copied (tensix_pack.json left out)."""
    plans = []
    for component in component_dirs(model_dir):
        records = read_manifest(component)["tensors"]
        index = shards(component)
        _check_shards(component, index, records)
        plans.append((component, index, records))
    with _staged_output(out_dir, set(plans[0][1].values())) as stage:
        for component, index, records in plans:
            destination = stage / component.relative_to(model_dir)
            destination.mkdir(exist_ok=True)
            _unpack_component(component, destination, index, records, check)
    return Path(out_dir)


def _unpack_component(d, o, weight_map, records, check):
    for shard in sorted(set(weight_map.values())):
        with safe_open(str(d / shard), framework="pt") as g:
            meta = dict(g.metadata() or {})
        meta.setdefault("format", "pt")
        save_file(dict(_shard(d, shard, records, check)), str(o / shard), metadata=meta)
    _copy_files(d, o, {PACK_JSON})


# --- declared tensors -----------------------------------------------------------------------------


BLOCK_FORMATS = ("bfp4", "bfp8")
SKIP = ("mtp.", "visual.", "vision", "audio", "depth_decoder")


def _format(record, label):
    """A record's format, or None for a format-less entry; a ValueError naming the
    tensor and the format for any other."""
    fmt = record.get("format") if isinstance(record, dict) else None
    if fmt is None or fmt == "bf16" or fmt in BLOCK_FORMATS:
        return fmt
    raise ValueError(f"{label}: format {fmt!r} is neither bfp4, bfp8 nor bf16")


def _plain(name, weight_map, label):
    """The weight map's key of a declared name given with or without `.weight`."""
    if not isinstance(name, str):
        raise ValueError(f"{label} {name!r} has no unambiguous tensor")
    keys = [k for k in (name, name + ".weight") if k in weight_map]
    if len(keys) != 1:
        problem = "is in the weight map with and without .weight" if keys else "is missing"
        raise ValueError(f"{label} {name!r} has no unambiguous tensor: it {problem}")
    return keys[0]


def _projection(layer, name, weight_map):
    """The tensors of one layer projection: one tensor, or its numbered experts."""
    suffixes = (f"layers.{layer}.{name}.weight", f"layers.{layer}.{name}")
    keys = [k for k in weight_map if k.endswith(suffixes) and not any(s in k for s in SKIP)]
    if not keys and ".experts." in name:
        module, projection = name.rsplit(".experts.", 1)

        def numbered(part):
            pattern = re.compile(
                rf"(?:^|\.)layers\.{re.escape(str(layer))}\.{re.escape(module)}"
                rf"\.experts\.(\d+)\.{re.escape(part)}(?:\.weight)?$"
            )
            matches = [
                (int(m.group(1)), k)
                for k in weight_map
                if (m := pattern.search(k)) and not any(s in k for s in SKIP)
            ]
            if len({i for i, _ in matches}) != len(matches):
                raise ValueError(f"projection {layer}/{name} has ambiguous experts")
            return sorted(matches)

        matches = numbered(projection)
        if matches:
            return [k for _, k in matches]
        if projection == "gate_up_proj":
            gates, ups = numbered("gate_proj"), numbered("up_proj")
            if gates and [i for i, _ in gates] == [i for i, _ in ups]:
                return [k for pair in zip(gates, ups) for _, k in pair]
    if len(keys) != 1:
        raise ValueError(f"projection {layer}/{name} has no unambiguous tensors")
    return keys


def _check_speech_groups(manifest, weight_map, prefix):
    """A speech default covers the unquantized tensors only. Every transformer group is explicit."""
    modules = {
        *(f"self_attn.{p}_proj" for p in "qkvo"),
        *(f"mlp.{p}_proj" for p in ("gate", "up", "down")),
    }

    def indices(base):
        return {n[len(base) :].partition(".")[0] for n in weight_map if n.startswith(base)}

    layers = manifest.get("layers", {})
    talker = prefix == "talker.model.layers."
    variant = manifest.get("variant")
    if variant not in BLOCK_FORMATS or manifest.get("default_format") != "bf16":
        raise ValueError(f"{prefix}: invalid speech variant or default format")
    if layers.keys() != indices(prefix) or any(
        layer.keys() != modules for layer in layers.values()
    ):
        raise ValueError(f"{prefix}: incomplete speech layer declarations")
    for group in layers.values():
        if any(
            not isinstance(r, dict) or r.get("format") != (variant if talker else "bfp8")
            for r in group.values()
        ):
            raise ValueError(f"{prefix}: missing block format")
    extras = manifest.get("extra", {})
    if talker:
        pred = "talker.code_predictor.model.layers."
        expected = {f"{pred}{i}.{m}.weight" for i in indices(pred) for m in modules}
        if (
            not expected
            or expected != extras.keys()
            or any(not isinstance(r, dict) or r.get("format") != "bfp8" for r in extras.values())
            or manifest.get("lm_head_tensor") != "talker.codec_head.weight"
            or manifest.get("lm_head") != "bf16"
        ):
            raise ValueError("incomplete speech predictor or head declarations")
        globals_ = {
            n
            for n in weight_map
            if n.endswith(".weight")
            and n.startswith(
                (
                    "talker.text_projection.",
                    "talker.code_predictor.lm_head.",
                    "talker.code_predictor.small_to_mtp_projection.",
                )
            )
        }
    else:
        globals_ = {
            n
            for n in weight_map
            if re.fullmatch(
                r"decoder\.(pre_transformer\.(input|output)_proj|upsample\.\d+\.1\.pwconv[12])\.weight",
                n,
            )
        }
        if extras or "lm_head" in manifest or "lm_head_tensor" in manifest:
            raise ValueError("unexpected speech tokenizer head or extra projections")
    linears = manifest.get("global_linears", {})
    if globals_ != linears.keys() or any(
        not isinstance(r, dict) or r.get("format") != "bf16" for r in linears.values()
    ):
        raise ValueError("incomplete or conflicting speech global linear declarations")
    for group in (*layers.values(), extras, linears):
        if any(isinstance(rec, dict) and rec.get("online") for rec in group.values()):
            raise NotImplementedError("speech online weight rotation")


def _declarations(manifest, weight_map, layers):
    """(tensor, format, selected) for each declaration of a format, in manifest order:
    selected is False for a layer outside `layers`, which is resolved only to find conflicts."""
    prefix = manifest.get("layer_prefix")
    if prefix in ("talker.model.layers.", "decoder.pre_transformer.layers."):
        _check_speech_groups(manifest, weight_map, prefix)
    for layer, projections in manifest.get("layers", {}).items():
        selected = layers is None or layer in layers
        for name, record in projections.items():
            fmt = _format(record, f"projection {layer}/{name}")
            if fmt is None:
                continue
            try:
                if manifest.get("family") == "chronos3":
                    keys = [_plain(f"encoder.block.{layer}.{name}", weight_map, "projection")]
                elif prefix is None:
                    keys = _projection(layer, name, weight_map)
                else:
                    keys = [_plain(f"{prefix}{layer}.{name}", weight_map, "projection")]
            except ValueError:
                if prefix is not None or (selected and fmt in BLOCK_FORMATS):
                    raise
                continue
            for k in keys:
                yield k, fmt, selected
    fmt = _format({"format": manifest.get("lm_head")}, "LM head")
    if fmt is not None:
        name = manifest.get("lm_head_tensor", "lm_head.weight")
        if not isinstance(name, str) or name not in weight_map:
            if prefix is not None or fmt in BLOCK_FORMATS:
                raise ValueError(f"quantized LM head {name!r} is missing from the weight map")
        else:
            yield name, fmt, True
    for section, label in (("global_linears", "global linear"), ("extra", "extra matrix")):
        for name, record in manifest.get(section, {}).items():
            fmt = _format(record, f"{label} {name!r}")
            if fmt is not None:
                try:
                    key = _plain(name, weight_map, label)
                except ValueError:
                    if prefix is not None or fmt in BLOCK_FORMATS:
                        raise
                    continue
                yield key, fmt, True


def declared_tensors(manifest, weight_map, layers=None):
    """[(tensor name, format)] of every tensor `manifest` declares as bfp4 or bfp8, each once, in
    the order first declared: layer projections (and numbered experts), the LM head, global
    linears, extras. A name is looked up with or without `.weight`; one found in both forms, or in
    neither, is a ValueError, as is a format that is neither bfp4, bfp8 nor bf16 and a tensor
    declared with two different formats (the message names both). With `layers` (a set of layer
    numbers as strings) only those layers' projections are listed; the other sections always are."""
    formats, listed = {}, {}
    for name, fmt, selected in _declarations(manifest, weight_map, layers):
        if formats.setdefault(name, fmt) != fmt:
            raise ValueError(f"tensor {name!r} is declared as {formats[name]} and as {fmt}")
        if selected and fmt in BLOCK_FORMATS:
            listed[name] = fmt
    return list(listed.items())


def quantized_tensors(manifest, weight_map):
    """(tensor name, format) of every tensor quant4.json declares as bfp4 or bfp8, once each: the
    layers' projections and numbered experts, the LM head, `global_linears` and `extra` (see
    declared_tensors)."""
    return declared_tensors(manifest, weight_map)


def pack(src_dir, out_dir, at_pack=()):
    """Write the packed checkpoint of a bf16-grid export (with its quant4.json) to out_dir. Each
    tensor quant4.json declares as bfp4 or bfp8, in any section, is packed transposed (TT-NN's
    [in, out]); each other
    tensor whose name matches a regular expression of at_pack, a list of (regex, format), is rounded
    as stock TT-NN rounds it and packed the same way. A tensor whose packed matrices are not
    multiples of 32 in both axes stays as stored. Shards become model-0000k-of-0000n.safetensors
    (model.safetensors when there is one). Returns (records, names left as stored)."""
    components = list(component_dirs(src_dir))
    if len(components) == 1:
        return _pack_component(components[0], out_dir, at_pack)
    with _staged_output(out_dir, ()) as stage:
        # Stage the root next to the tokenizer so either failure discards the whole distribution.
        root = stage / "root"
        records, kept = _pack_component(components[0], root, at_pack)
        nested, other = _pack_component(components[1], root / "speech_tokenizer", at_pack)
        for path in root.iterdir():
            path.rename(stage / path.name)
        root.rmdir()
    return (
        {**records, **{f"speech_tokenizer/{k}": v for k, v in nested.items()}},
        [*kept, *(f"speech_tokenizer/{k}" for k in other)],
    )


def _pack_component(s, out_dir, at_pack):
    manifest = json.loads((s / "quant4.json").read_text())
    if manifest.get("qkv_row_order") is not None:
        raise ValueError(
            f"quant4.json: qkv_row_order {manifest['qkv_row_order']!r}: pack does not support "
            "an export with a qkv_row_order (use tools/pack_tensix.py)"
        )
    weight_map = shards(s)
    fmts = dict(quantized_tensors(manifest, weight_map))
    rules = []
    for rx, fmt in at_pack:
        _fmt_bits(fmt)
        rules.append((re.compile(rx), fmt))
    files = sorted(set(weight_map.values()))
    _check_shards(s, weight_map, fmts)
    n = len(files)
    renamed = {
        f: "model.safetensors" if n == 1 else f"model-{i:05d}-of-{n:05d}.safetensors"
        for i, f in enumerate(files, 1)
    }
    with _staged_output(out_dir, list(renamed.values())) as o:
        records, new_map, kept = {}, {}, []
        for f in files:
            out = {}
            with safe_open(str(s / f), framework="pt") as g:
                for name in g.keys():  # noqa: SIM118 (a safe_open handle, not a dict)
                    t = g.get_tensor(name)
                    fmt, at = fmts.get(name), False
                    if fmt is None:
                        fmt = next((rf for rx, rf in rules if rx.search(name)), None)
                        at = fmt is not None
                    if fmt is not None:
                        aligned = (
                            t.dim() in (2, 3)
                            and t.shape[-1] % TILE == 0
                            and t.shape[-2] % TILE == 0
                        )
                        if aligned and t.is_floating_point():
                            t, records[name] = pack_tensor(t, fmt, "transposed", at_pack=at)
                        else:
                            kept.append(name)
                    out[name] = t
                    new_map[name] = renamed[f]
            save_file(out, str(o / renamed[f]), metadata={"format": "pt"})
        if n > 1:
            meta = {}
            if (s / INDEX).exists():
                meta = json.loads((s / INDEX).read_text()).get("metadata", {})
            (o / INDEX).write_text(json.dumps({"metadata": meta, "weight_map": new_map}, indent=1))
        manifest_out = {
            "format": FORMAT,
            "format_version": FORMAT_VERSION,
            "tile": [TILE, TILE],
            "face": [FACE, FACE],
            "tensors": records,
        }
        (o / PACK_JSON).write_text(json.dumps(manifest_out, indent=1))
        _copy_files(s, o, {INDEX, PACK_JSON})
    return records, kept


# --- command line --------------------------------------------------------------------------------


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    v = sub.add_parser("verify", help="decode and check every packed tensor")
    v.add_argument("model_dir")
    u = sub.add_parser("unpack", help="write the bf16 checkpoint of a packed one")
    u.add_argument("model_dir")
    u.add_argument("out_dir")
    p = sub.add_parser("pack", help="pack a bf16-grid export")
    p.add_argument("src_dir")
    p.add_argument("out_dir")
    p.add_argument(
        "--at-pack",
        action="append",
        default=[],
        metavar="REGEX=FMT",
        help="also round and pack the tensors whose names match REGEX (repeatable)",
    )
    a = ap.parse_args(argv)
    if a.command == "verify":
        problems, checked = verify(a.model_dir)
        for problem in problems:
            print(f"BAD: {problem}")
        print(f"{checked} packed tensors checked, {len(problems)} problems")
        return 0 if checked and not problems else 1
    if a.command == "unpack":
        try:
            print(unpack(a.model_dir, a.out_dir))
        except ValueError as e:
            print(f"ERROR: {e}", file=sys.stderr)
            return 1
        return 0
    rules = [tuple(x.rsplit("=", 1)) for x in a.at_pack]
    if any(len(r) != 2 for r in rules):
        ap.error("--at-pack takes REGEX=FMT")
    try:
        records, kept = pack(a.src_dir, a.out_dir, rules)
    except ValueError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    for name in kept:
        print(f"kept as stored (not tile-aligned): {name}")
    print(f"{len(records)} tensors packed, {len(kept)} kept as stored")
    return 0


if __name__ == "__main__":
    sys.exit(main())
