# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Cohere Transcribe 2.0 and 2.0-Nano portable Tensix component exporter.

Exports `CohereAsrV2ForConditionalGeneration` checkpoints (both the 2B 48-layer encoder / 8-layer
decoder model and the 450M 24-layer / 4-layer Nano model, as well as smaller test checkpoints) into
portable schema_version=1 per-component safetensors:
  - `fe.safetensors`: hi/lo BF16 512-point DFT and 128-bin Slaney mel matrices.
  - `sub.safetensors`: native BF16 x8 depthwise/pointwise subsampling weights (preserving
    `residual_stream_scale` precision).
  - `encoder_00..NN.safetensors`: folded BatchNorm depthwise taps, folded Macaron 0.5 residual
    scale, NeoX-to-Llama permuted Q/K projections, exact BFP8 (or BFP4 for FFNs in `ff4`) weights.
  - `decoder_00..MM.safetensors`: NeoX-to-Llama permuted GQA self-attention Q/K, cross-attention
    and SwiGLU weights on exact BFP8 grids.
  - `dec.safetensors`, `head.safetensors`, optional `align.safetensors` (CTC word-timestamp and
    dilated-Conv1D word-boundary heads), and static encoder-frame bucket constants (`b32..b384`).
"""

import hashlib
import json
import math
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .bfp import bfp, on_grid

HOP = 160
NFFT = 512
WIN = 400
NMEL = 128
PREEMPH = 0.97
NB = 288
TMAX = 512
DEFAULT_BUCKETS = (32, 64, 96, 128, 160, 192, 224, 256, 384)
VARIANTS = ("bfp8", "ff4")

COPY_FILES = (
    "config.json",
    "generation_config.json",
    "preprocessor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "LICENSE",
    "NOTICE",
)


@dataclass(frozen=True)
class CohereV2Config:
    """Validated encoder, decoder and alignment dimensions from config.json."""

    d: int
    h: int
    dk: int
    ff: int
    kconv: int
    nl: int
    enc_eps: float
    enc_rope_theta: float
    ff_scale: float
    dd: int
    dh: int
    dkv: int
    ddk: int
    dff: int
    ndl: int
    vocab: int
    dec_eps: float
    dec_rope_theta: float
    has_align: bool = False
    ts_layer: int = 0
    ts_vocab: int = 0
    bnd_layer: int = 0
    bnd_hidden: int = 0
    bnd_kernel: int = 5
    bnd_dilations: tuple[int, ...] = ()
    sub_channels: int = 256
    residual_stream_scale: float = 1.0

    @classmethod
    def from_dir(cls, model_dir):
        md = Path(model_dir)
        cfg = json.loads((md / "config.json").read_text(encoding="utf-8"))
        meta = _read_safetensors_meta(md)
        rss = float(meta.get("residual_stream_scale", 1.0))
        ec = cfg["encoder_config"]
        dc = cfg["decoder_config"]
        ac = cfg.get("alignment_head_config")
        d = int(ec["hidden_size"])
        h = int(ec["num_attention_heads"])
        dk = int(ec.get("head_dim") or d // h)
        dd = int(dc["hidden_size"])
        dh = int(dc["num_attention_heads"])
        dkv = int(dc.get("num_key_value_heads", dh))
        ddk = int(dc.get("head_dim") or dd // dh)
        return cls(
            d=d,
            h=h,
            dk=dk,
            ff=int(ec["intermediate_size"]),
            kconv=int(ec.get("conv_kernel_size", 9)),
            nl=int(ec["num_hidden_layers"]),
            enc_eps=float(ec.get("rms_norm_eps", 2.44140625e-10)),
            enc_rope_theta=float(ec.get("rope_parameters", {}).get("rope_theta", 10000.0)),
            ff_scale=float(ec.get("feed_forward_residual_scale", 0.5)),
            dd=dd,
            dh=dh,
            dkv=dkv,
            ddk=ddk,
            dff=int(dc["intermediate_size"]),
            ndl=int(dc["num_hidden_layers"]),
            vocab=int(dc.get("vocab_size", cfg.get("vocab_size", 16384))),
            dec_eps=float(dc.get("rms_norm_eps", 2.44140625e-10)),
            dec_rope_theta=float(dc.get("rope_parameters", {}).get("rope_theta", 10000.0)),
            has_align=ac is not None,
            ts_layer=int(ac["word_timestamp_layer"]) if ac else 0,
            ts_vocab=int(ac["vocab_size"]) if ac else 0,
            bnd_layer=int(ac["word_boundary_layer"]) if ac else 0,
            bnd_hidden=int(ac["hidden_size"]) if ac else 0,
            bnd_kernel=int(ac.get("kernel_size", 5)) if ac else 5,
            bnd_dilations=tuple(int(x) for x in ac.get("word_boundary_dilations", ()))
            if ac
            else (),
            sub_channels=int(ec.get("subsampling_conv_channels", 256)),
            residual_stream_scale=rss,
        )


def _read_safetensors_meta(model_dir):
    path = Path(model_dir) / "model.safetensors"
    if not path.is_file():
        return {}
    with path.open("rb") as f:
        n = int.from_bytes(f.read(8), "little")
        hdr = json.loads(f.read(n))
    return hdr.get("__metadata__", {})


def _sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for blk in iter(lambda: f.read(8 * 1024**2), b""):
            h.update(blk)
    return h.hexdigest()


def _write_manifest(out_dir):
    lines = []
    for p in sorted(out_dir.rglob("*")):
        if p.is_file() and p.name != "MANIFEST":
            lines.append(f"{_sha256_file(p)}  {p.relative_to(out_dir).as_posix()}")
    (out_dir / "MANIFEST").write_text("\n".join(lines) + "\n", encoding="utf-8")


def dft_matrix(dtype=torch.float64):
    """Build the [1280, 576] centered 512-pt Hann DFT matrix with pre-emphasis fold."""
    win = torch.hann_window(WIN, periodic=False, dtype=torch.float32).to(dtype)
    w512 = torch.zeros(NFFT, dtype=dtype)
    w512[56 : 56 + WIN] = win
    m = torch.arange(NFFT, dtype=dtype)
    f = torch.arange(NFFT // 2 + 1, dtype=dtype)
    ang = 2 * math.pi * torch.outer(m, f) / NFFT
    cy = torch.zeros(640, 2 * NB, dtype=dtype)
    cy[64 : 64 + NFFT, : NFFT // 2 + 1] = w512[:, None] * torch.cos(ang)
    cy[64 : 64 + NFFT, NB : NB + NFFT // 2 + 1] = -w512[:, None] * torch.sin(ang)
    c = torch.zeros(1280, 2 * NB, dtype=dtype)
    c[:640] = cy
    c[640 : 640 + 639] = -PREEMPH * cy[1:]
    return c


def slaney_mel_filters(sr=16000, n_fft=NFFT, n_mels=NMEL, fmin=0.0, fmax=8000.0):
    """Compute [n_mels, n_fft // 2 + 1] Slaney-normalized triangular mel filterbank in float64."""
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0

    def hz_to_mel(hz):
        if hz >= min_log_hz:
            return min_log_mel + math.log(hz / min_log_hz) / logstep
        return hz / f_sp

    def mel_to_hz(mels):
        out = mels * f_sp
        hi = mels >= min_log_mel
        out = torch.where(hi, min_log_hz * torch.exp(logstep * (mels - min_log_mel)), out)
        return out

    mels = torch.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2, dtype=torch.float64)
    mel_f = mel_to_hz(mels)
    fftfreqs = torch.linspace(0.0, sr / 2.0, n_fft // 2 + 1, dtype=torch.float64)
    fdiff = mel_f[1:] - mel_f[:-1]
    ramps = mel_f[:, None] - fftfreqs[None, :]

    lower = -ramps[:-2] / fdiff[:-1, None]
    upper = ramps[2:] / fdiff[1:, None]
    weights = torch.clamp(torch.minimum(lower, upper), min=0.0)
    enorm = 2.0 / (mel_f[2 : n_mels + 2] - mel_f[:n_mels])
    return weights * enorm[:, None]


def mel_matrix(dtype=torch.float64, fb_tensor=None):
    """Return padded [288, 128] Slaney mel projection matrix."""
    mf = fb_tensor.squeeze(0).to(dtype) if fb_tensor is not None else slaney_mel_filters().to(dtype)
    m = torch.zeros(NB, NMEL, dtype=dtype)
    m[: NFFT // 2 + 1] = mf.T
    return m


def neox_to_llama_perm(dk):
    """Map NeoX half-split [a_0..a_{h-1}, b_0..b_{h-1}] to Llama interleaved pairs."""
    h = dk // 2
    return torch.stack([torch.arange(h), torch.arange(h, dk)], dim=1).reshape(-1)


def permute_cols(w, n_heads, dk, perm):
    """Permute output columns of [in_dim, n_heads * dk] per attention head."""
    return (
        w.reshape(w.shape[0], n_heads, dk)[:, :, perm]
        .reshape(w.shape[0], n_heads * dk)
        .contiguous()
    )


def llama_rope_cos_sin(seq_len, dk, theta=10000.0):
    """Return float32 pairwise-interleaved [seq_len, dk] cos/sin RoPE tables."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, dk, 2, dtype=torch.float64) / dk))
    pos = torch.arange(seq_len, dtype=torch.float64)
    ang = pos[:, None] * inv_freq[None, :]
    cos = torch.cos(ang).float().repeat_interleave(2, dim=-1)
    sin = torch.sin(ang).float().repeat_interleave(2, dim=-1)
    return cos, sin


def toeplitz_conv1(w1, b1):
    """Unfold 2D stride-2 conv1 [C, 1, 3, 3] over 128 mel bins into [384, 64*C] Toeplitz matrix."""
    c_out = w1.shape[0]
    m = torch.zeros(3, NMEL, 4, 16, c_out, dtype=w1.dtype, device=w1.device)
    for f1 in range(64):
        for df in range(3):
            fp = 2 * f1 + df - 1
            if 0 <= fp < NMEL:
                m[:, fp, f1 % 4, f1 // 4, :] = w1[:, 0, :, df].T
    bias = b1[None, None, :].expand(4, 16, c_out).reshape(-1)
    return m.reshape(3 * NMEL, 64 * c_out), bias


def _hilo(t):
    hi = t.to(torch.bfloat16)
    lo = (t - hi.to(t.dtype)).to(torch.bfloat16)
    return hi, lo


def _pack_tensor(t, fmt, layout="tile"):
    t = t.detach().cpu()
    if fmt == "float32":
        out = t.to(torch.float32).contiguous()
        dt = "F32"
    elif fmt == "bfloat16":
        out = t.to(torch.bfloat16).contiguous()
        dt = "BF16"
    elif fmt == "bfloat8_b":
        out = bfp(t.float(), 7, block=16).to(torch.bfloat16).contiguous()
        assert (
            on_grid(out.T if out.ndim == 2 else out, "bfp8")
            if out.ndim == 2 and out.shape[1] % 16 == 0
            else True
        )
        dt = "BF16"
    elif fmt == "bfloat4_b":
        out = bfp(t.float(), 3, block=16).to(torch.bfloat16).contiguous()
        assert (
            on_grid(out.T if out.ndim == 2 else out, "bfp4")
            if out.ndim == 2 and out.shape[1] % 16 == 0
            else True
        )
        dt = "BF16"
    else:
        raise ValueError(f"Unsupported component format {fmt!r}")
    if not bool(torch.isfinite(out).all()):
        raise ValueError(f"Non-finite values produced for format {fmt}")
    return out, {
        "shape": list(out.shape),
        "dtype": dt,
        "native_format": fmt,
        "source_layout": layout,
    }


class _WeightStore:
    """Read tensors lazily from single or sharded safetensors checkpoints."""

    def __init__(self, src):
        self.src = Path(src)
        idx = self.src / "model.safetensors.index.json"
        if idx.is_file():
            self.weight_map = json.loads(idx.read_text(encoding="utf-8"))["weight_map"]
        else:
            single = self.src / "model.safetensors"
            if not single.is_file():
                raise FileNotFoundError(f"{self.src}: missing model.safetensors")
            with safe_open(str(single), framework="pt", device="cpu") as f:
                self.weight_map = dict.fromkeys(f.keys(), "model.safetensors")
        self._handles = {}

    def __contains__(self, key):
        return key in self.weight_map

    def get(self, key):
        shard = self.weight_map[key]
        if shard not in self._handles:
            self._handles[shard] = safe_open(str(self.src / shard), framework="pt", device="cpu")
        return self._handles[shard].get_tensor(key).float()


def export_cohere_transcribe_v2(cfg, model_dir, out_dir, variant="bfp8", device="cpu"):
    """Export a Cohere Transcribe 2.0 / 2.0-Nano checkpoint into portable component packs."""
    del device  # CPU float32/float64 packing keeps exact BFP grid & Folded-BN numerics
    if variant not in VARIANTS:
        raise ValueError(f"Cohere-Transcribe-2.0 variants are {VARIANTS}, got {variant!r}")
    src = Path(model_dir)
    out = Path(out_dir)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out}: the output directory is not empty")
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    pc = CohereV2Config.from_dir(src)
    ws = _WeightStore(src)
    ff_fmt = "bfloat4_b" if variant == "ff4" else "bfloat8_b"
    buckets = tuple(cfg.get("quant", {}).get("buckets", DEFAULT_BUCKETS))
    enc_perm = neox_to_llama_perm(pc.dk)
    dec_perm = neox_to_llama_perm(pc.ddk)
    components = {}

    def add(bag, meta, base_key, tensor, fmt, layout="tile"):
        full_key = f"{base_key}.{fmt}.{layout}"
        packed, info = _pack_tensor(tensor, fmt, layout)
        bag[full_key] = packed
        meta[full_key] = info

    def save_comp(name, bag, meta):
        fname = f"{name}.safetensors"
        fpath = out / fname
        save_file(bag, str(fpath), metadata={"format": "pt"})
        components[name] = {"file": fname, "sha256": _sha256_file(fpath), "tensors": meta}

    # 1. Front end (hi/lo BF16 DFT + Slaney mel)
    bag, meta = {}, {}
    dft_hi, dft_lo = _hilo(dft_matrix())
    fb = ws.get("preprocessor.featurizer.fb") if "preprocessor.featurizer.fb" in ws else None
    mel_hi, mel_lo = _hilo(mel_matrix(fb_tensor=fb))
    add(bag, meta, "fe.dft.hi", dft_hi, "bfloat16")
    add(bag, meta, "fe.dft.lo", dft_lo, "bfloat16")
    add(bag, meta, "fe.mel.hi", mel_hi, "bfloat16")
    add(bag, meta, "fe.mel.lo", mel_lo, "bfloat16")
    add(bag, meta, "fe.ones32", torch.ones(1, 32), "bfloat16")
    save_comp("fe", bag, meta)

    # 2. Subsampling x8 (strictly native BF16 to preserve residual_stream_scale precision)
    bag, meta = {}, {}
    p = "encoder.pre_encode."
    m1, b1 = toeplitz_conv1(ws.get(p + "conv.0.weight"), ws.get(p + "conv.0.bias"))
    dw2, db2 = ws.get(p + "conv.2.weight")[:, 0], ws.get(p + "conv.2.bias")
    pw2 = ws.get(p + "conv.3.weight")[:, :, 0, 0].T.contiguous()
    pb2 = ws.get(p + "conv.3.bias")
    dw3, db3 = ws.get(p + "conv.5.weight")[:, 0], ws.get(p + "conv.5.bias")
    pw3 = ws.get(p + "conv.6.weight")[:, :, 0, 0].T.contiguous()
    pb3 = ws.get(p + "conv.6.bias")
    wo_raw = ws.get(p + "out.weight")  # [d, sub_c * 16]
    sub_c = pc.sub_channels
    wo = wo_raw.reshape(pc.d, sub_c, 16).permute(2, 1, 0).reshape(16 * sub_c, pc.d).contiguous()
    bo = ws.get(p + "out.bias")
    for key, val in (
        ("sub.m1", m1),
        ("sub.b1", b1.reshape(1, -1)),
        ("sub.dw2", dw2),
        ("sub.db2", db2.reshape(1, -1)),
        ("sub.pw2", pw2),
        ("sub.pb2", pb2.reshape(1, -1)),
        ("sub.dw3", dw3),
        ("sub.db3", db3.reshape(1, -1)),
        ("sub.pw3", pw3),
        ("sub.pb3", pb3.reshape(1, -1)),
        ("sub.wo", wo),
        ("sub.bo", bo.reshape(1, -1)),
    ):
        add(bag, meta, key, val, "bfloat16")
    save_comp("sub", bag, meta)

    # 3. Conformer encoder layers
    for i in range(pc.nl):
        q = f"encoder.layers.{i}."
        ep = f"enc.{i}."
        bag, meta = {}, {}
        for short, ff, nkey in (
            ("ff1", "feed_forward1", "norm_feed_forward1"),
            ("ff2", "feed_forward2", "norm_feed_forward2"),
        ):
            add(
                bag,
                meta,
                ep + short + ".n",
                ws.get(q + nkey + ".weight").reshape(1, -1),
                "bfloat16",
            )
            add(
                bag,
                meta,
                ep + short + ".gw",
                ws.get(q + ff + ".gate_proj.weight").T.contiguous(),
                ff_fmt,
            )
            add(
                bag,
                meta,
                ep + short + ".gb",
                ws.get(q + ff + ".gate_proj.bias").reshape(1, -1),
                "bfloat16",
            )
            add(
                bag,
                meta,
                ep + short + ".uw",
                ws.get(q + ff + ".up_proj.weight").T.contiguous(),
                ff_fmt,
            )
            add(
                bag,
                meta,
                ep + short + ".ub",
                ws.get(q + ff + ".up_proj.bias").reshape(1, -1),
                "bfloat16",
            )
            add(
                bag,
                meta,
                ep + short + ".dw",
                (pc.ff_scale * ws.get(q + ff + ".down_proj.weight")).T.contiguous(),
                ff_fmt,
            )
            add(
                bag,
                meta,
                ep + short + ".db",
                (pc.ff_scale * ws.get(q + ff + ".down_proj.bias")).reshape(1, -1),
                "bfloat16",
            )
        add(bag, meta, ep + "an", ws.get(q + "norm_self_att.weight").reshape(1, -1), "bfloat16")
        a = q + "self_attn."
        qw = permute_cols(ws.get(a + "linear_q.weight").T.contiguous(), pc.h, pc.dk, enc_perm)
        kw = permute_cols(ws.get(a + "linear_k.weight").T.contiguous(), pc.h, pc.dk, enc_perm)
        vw = ws.get(a + "linear_v.weight").T.contiguous()
        add(bag, meta, ep + "qkv.w", torch.cat([qw, kw, vw], dim=1), "bfloat8_b")
        add(bag, meta, ep + "qn", ws.get(a + "q_norm.weight")[enc_perm].reshape(1, -1), "bfloat16")
        add(bag, meta, ep + "kn", ws.get(a + "k_norm.weight")[enc_perm].reshape(1, -1), "bfloat16")
        add(bag, meta, ep + "ow", ws.get(a + "linear_out.weight").T.contiguous(), "bfloat8_b")
        add(bag, meta, ep + "ob", ws.get(a + "linear_out.bias").reshape(1, -1), "bfloat16")

        c = q + "conv."
        add(bag, meta, ep + "cn", ws.get(q + "norm_conv.weight").reshape(1, -1), "bfloat16")
        add(
            bag,
            meta,
            ep + "p1w",
            ws.get(c + "pointwise_conv1.weight")[:, :, 0].T.contiguous(),
            "bfloat8_b",
        )
        add(bag, meta, ep + "p1b", ws.get(c + "pointwise_conv1.bias").reshape(1, -1), "bfloat16")
        s = ws.get(c + "batch_norm.weight") / torch.sqrt(
            ws.get(c + "batch_norm.running_var") + 1e-5
        )
        dw = (ws.get(c + "depthwise_conv.weight")[:, 0, :] * s[:, None]).T.contiguous()
        dwb = (
            ws.get(c + "depthwise_conv.bias") * s
            + ws.get(c + "batch_norm.bias")
            - ws.get(c + "batch_norm.running_mean") * s
        )
        add(bag, meta, ep + "dw", dw, "bfloat16")
        add(bag, meta, ep + "dwb", dwb.reshape(1, -1), "bfloat16")
        add(
            bag,
            meta,
            ep + "p2w",
            ws.get(c + "pointwise_conv2.weight")[:, :, 0].T.contiguous(),
            "bfloat8_b",
        )
        add(bag, meta, ep + "p2b", ws.get(c + "pointwise_conv2.bias").reshape(1, -1), "bfloat16")
        save_comp(f"encoder_{i:02d}", bag, meta)

    # 4. Decoder layers
    for i in range(pc.ndl):
        q = f"transf_decoder._decoder.layers.{i}."
        dp = f"dec.{i}."
        sa, ca, mlp = q + "self_attention.", q + "cross_attention.", q + "ffn."
        bag, meta = {}, {}
        add(bag, meta, dp + "sn", ws.get(q + "self_norm.weight").reshape(1, -1), "bfloat16")
        sqw = permute_cols(ws.get(sa + "q_proj.weight").T.contiguous(), pc.dh, pc.ddk, dec_perm)
        skw = permute_cols(ws.get(sa + "k_proj.weight").T.contiguous(), pc.dkv, pc.ddk, dec_perm)
        svw = ws.get(sa + "v_proj.weight").T.contiguous()
        add(bag, meta, dp + "sqkv.w", torch.cat([sqw, skw, svw], dim=1), "bfloat8_b")
        add(
            bag, meta, dp + "sqn", ws.get(sa + "q_norm.weight")[dec_perm].reshape(1, -1), "bfloat16"
        )
        add(
            bag, meta, dp + "skn", ws.get(sa + "k_norm.weight")[dec_perm].reshape(1, -1), "bfloat16"
        )
        add(bag, meta, dp + "so.w", ws.get(sa + "o_proj.weight").T.contiguous(), "bfloat8_b")
        add(bag, meta, dp + "cn", ws.get(q + "cross_norm.weight").reshape(1, -1), "bfloat16")
        add(bag, meta, dp + "cq.w", ws.get(ca + "q_proj.weight").T.contiguous(), "bfloat8_b")
        ckv = torch.cat(
            [ws.get(ca + "k_proj.weight"), ws.get(ca + "v_proj.weight")], dim=0
        ).T.contiguous()
        add(bag, meta, dp + "ckv.w", ckv, "bfloat8_b")
        add(bag, meta, dp + "cqn", ws.get(ca + "q_norm.weight").reshape(1, -1), "bfloat16")
        add(bag, meta, dp + "ckn", ws.get(ca + "k_norm.weight").reshape(1, -1), "bfloat16")
        add(bag, meta, dp + "co.w", ws.get(ca + "o_proj.weight").T.contiguous(), "bfloat8_b")
        add(bag, meta, dp + "fn", ws.get(q + "ffn_norm.weight").reshape(1, -1), "bfloat16")
        add(bag, meta, dp + "gate.w", ws.get(mlp + "gate_proj.weight").T.contiguous(), "bfloat8_b")
        add(bag, meta, dp + "up.w", ws.get(mlp + "up_proj.weight").T.contiguous(), "bfloat8_b")
        add(bag, meta, dp + "down.w", ws.get(mlp + "down_proj.weight").T.contiguous(), "bfloat8_b")
        save_comp(f"decoder_{i:02d}", bag, meta)

    # 5. Shared decoder state, bridge, embeddings, RoPE & prompt masks
    bag, meta = {}, {}
    emb = ws.get("transf_decoder._decoder.embedding.token_embedding.weight")
    add(bag, meta, "enc.final_norm", ws.get("encoder.final_norm.weight").reshape(1, -1), "bfloat16")
    add(bag, meta, "dec.emb", emb, "bfloat16", layout="row_major")
    add(
        bag,
        meta,
        "dec.bridge",
        ws.get("transf_decoder._decoder.encoder_bridge.weight").T.contiguous(),
        "bfloat8_b",
    )
    add(
        bag,
        meta,
        "dec.final_norm",
        ws.get("transf_decoder._decoder.final_norm.weight").reshape(1, -1),
        "bfloat16",
    )
    dc, ds = llama_rope_cos_sin(TMAX, pc.ddk, pc.dec_rope_theta)
    add(bag, meta, "dec.cos_tab", dc, "bfloat16", layout="row_major")
    add(bag, meta, "dec.sin_tab", ds, "bfloat16", layout="row_major")
    add(bag, meta, "dec.cos32", dc[:32][None, None], "bfloat16")
    add(bag, meta, "dec.sin32", ds[:32][None, None], "bfloat16")
    pos = torch.arange(TMAX)
    rows = torch.arange(32)
    add(
        bag,
        meta,
        "dec.causal32x32",
        torch.where(rows[None] <= rows[:, None], 0.0, -1e9)[None, None],
        "bfloat16",
    )
    add(
        bag,
        meta,
        "dec.pwrite6",
        ((pos[:, None] == rows[None]) & (rows[None] < 6)).float(),
        "bfloat16",
    )
    add(bag, meta, "dec.plast6", (rows == 5).float()[None], "bfloat16")
    save_comp("dec", bag, meta)

    # 6. Tied LM head
    bag, meta = {}, {}
    add(bag, meta, "head.w", emb.T.contiguous(), "bfloat8_b")
    save_comp("head", bag, meta)

    # 7. Optional alignment heads (CTC word timestamps + dilated-Conv1D word boundaries)
    ts_prefix = f"aux_ctc.heads.{pc.ts_layer}.net.1."
    bh_prefix = "aux_ctc.boundary_head."
    if pc.has_align and (ts_prefix + "weight") in ws and (bh_prefix + "enc_proj.weight") in ws:
        bag, meta = {}, {}
        ts_pad = ((pc.ts_vocab + 31) // 32) * 32
        ctc_w = torch.zeros(pc.d, ts_pad)
        ctc_w[:, : pc.ts_vocab] = ws.get(ts_prefix + "weight")[:, :, 0].T.contiguous()
        ctc_b = torch.full((1, ts_pad), -1e4)
        ctc_b[0, : pc.ts_vocab] = ws.get(ts_prefix + "bias")
        add(bag, meta, "al.ctc.w", ctc_w, "bfloat16")
        add(bag, meta, "al.ctc.b", ctc_b, "bfloat16")
        add(
            bag,
            meta,
            "al.enc_proj.w",
            ws.get(bh_prefix + "enc_proj.weight").T.contiguous(),
            "bfloat16",
        )
        add(
            bag,
            meta,
            "al.enc_proj.b",
            ws.get(bh_prefix + "enc_proj.bias").reshape(1, -1),
            "bfloat16",
        )
        add(bag, meta, "al.sub", ws.get(bh_prefix + "sub"), "bfloat16")
        mel_w = ws.get(bh_prefix + "mel_proj.weight")
        add(
            bag,
            meta,
            "al.mel_proj.w",
            mel_w.permute(2, 1, 0).reshape(mel_w.shape[2] * NMEL, pc.bnd_hidden).contiguous(),
            "bfloat16",
        )
        add(
            bag,
            meta,
            "al.mel_proj.b",
            ws.get(bh_prefix + "mel_proj.bias").reshape(1, -1),
            "bfloat16",
        )
        for bi in range(len(pc.bnd_dilations)):
            bp = f"{bh_prefix}blocks.{bi}."
            cw = ws.get(bp + "conv.weight")
            add(bag, meta, f"al.b{bi}.nw", ws.get(bp + "norm.weight").reshape(1, -1), "float32")
            add(bag, meta, f"al.b{bi}.nb", ws.get(bp + "norm.bias").reshape(1, -1), "float32")
            add(
                bag,
                meta,
                f"al.b{bi}.cw",
                cw.permute(2, 1, 0)
                .reshape(cw.shape[2] * pc.bnd_hidden, pc.bnd_hidden)
                .contiguous(),
                "bfloat16",
            )
            add(bag, meta, f"al.b{bi}.cb", ws.get(bp + "conv.bias").reshape(1, -1), "bfloat16")
            add(
                bag,
                meta,
                f"al.b{bi}.pw",
                ws.get(bp + "pw.weight")[:, :, 0].T.contiguous(),
                "bfloat16",
            )
            add(bag, meta, f"al.b{bi}.pb", ws.get(bp + "pw.bias").reshape(1, -1), "bfloat16")
        ow = torch.zeros(pc.bnd_hidden, 32)
        ow[:, :2] = ws.get(bh_prefix + "out.weight")[:, :, 0].T.contiguous()
        ob = torch.zeros(1, 32)
        ob[0, :2] = ws.get(bh_prefix + "out.bias")
        add(bag, meta, "al.out.w", ow, "bfloat16")
        add(bag, meta, "al.out.b", ob, "bfloat16")
        save_comp("align", bag, meta)

    # 8. Static encoder-frame bucket constants
    for lp in buckets:
        bag, meta = {}, {}
        ec, es = llama_rope_cos_sin(lp, pc.dk, pc.enc_rope_theta)
        add(bag, meta, f"b{lp}.cos", ec[None, None], "bfloat16")
        add(bag, meta, f"b{lp}.sin", es[None, None], "bfloat16")
        t1 = torch.arange(4 * lp, dtype=torch.float32)[:, None]
        t2 = torch.arange(2 * lp, dtype=torch.float32)[:, None]
        t3 = torch.arange(lp, dtype=torch.float32)[:, None]
        add(
            bag,
            meta,
            f"b{lp}.frame",
            (HOP * torch.arange(8 * lp, dtype=torch.float32))[:, None],
            "float32",
        )
        add(bag, meta, f"b{lp}.t1_0", HOP * (2 * t1 + 1), "float32")
        add(bag, meta, f"b{lp}.t2_0", HOP * (4 * t2 + 1), "float32")
        add(bag, meta, f"b{lp}.t3_0", HOP * (8 * t3 + 1), "float32")
        save_comp(f"b{lp}", bag, meta)

    counts = {}
    for comp in components.values():
        for info in comp["tensors"].values():
            nf = info["native_format"]
            counts[nf] = counts.get(nf, 0) + 1

    (out / "component.json").write_text(
        json.dumps({"schema_version": 1, "components": components}, indent=2, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )
    manifest = {
        "model": cfg["model"]["name"],
        "family": "cohere_transcribe_v2",
        "variant": variant,
        "buckets": list(buckets),
        "subsampling_format": "bfloat16",
        "encoder_ff_format": ff_fmt,
        "format_counts": counts,
        "has_align": "align" in components,
        "wall_s": round(time.monotonic() - t0, 2),
    }
    (out / "quant4.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    for fname in COPY_FILES:
        if (src / fname).is_file():
            shutil.copyfile(src / fname, out / fname)
    _write_manifest(out)
    return out
