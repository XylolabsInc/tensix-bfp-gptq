<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Calibration, export options, and verification

## ttsim and SFPI setup

The `ttnn` extra requires Python 3.12 on Linux x86_64 with glibc 2.34+. Host packing still requires either a Tenstorrent card or [ttsim](https://github.com/tenstorrent/ttsim) v1.16.0; device round trips (`--device`, DRAM test) also require SFPI 7.96.0:

```sh
curl -LO https://github.com/tenstorrent/ttsim/releases/download/v1.16.0/libttsim_bh.so
curl -L -o soc_descriptor.yaml https://raw.githubusercontent.com/tenstorrent/tt-metal/v0.83.0/tt_metal/soc_descriptors/blackhole_140_arch.yaml
export TT_METAL_SIMULATOR=$PWD/libttsim_bh.so TT_METAL_SLOW_DISPATCH_MODE=1
curl -LO https://github.com/tenstorrent/sfpi/releases/download/7.96.0/sfpi_7.96.0_x86_64_debian.txz
echo 'e66f4452a3cb50ed1477e690e5af1e2dbdc06894c2472e11dc91c8038a9d1d9e  sfpi_7.96.0_x86_64_debian.txz' | sha256sum -c -
tar -xJf sfpi_7.96.0_x86_64_debian.txz -C "$(python -c 'import os, ttnn; print(os.path.dirname(ttnn.__file__))')/runtime"
```

For `tt-metal` older than v0.83, place `soc_descriptor.yaml` beside `libttsim_bh.so`.

## Calibration texts

```sh
python -m tensix_bfp.data fetch [--data DIR] [--extra]   # default $TENSIX_BFP_DATA or ~/.cache/tensix_bfp/data
python -m tensix_bfp.data check [--data DIR] [--extra]
```

`--extra` also fetches `calib3_en` and `calib3_ko` for `configs/llama-3.1-8b-cal4x.toml` (262,144 tokens). Sources are WikiText-2 (train/test; CC BY-SA 3.0 and GFDL) and Korean Wikipedia extracts (CC BY-SA 4.0, most also GFDL), downloaded from upstream with URLs and SHA-256 digests pinned in `tensix_bfp/data.py`. Calibration splits `[calib] tokens` evenly across `[calib] texts` in `[calib] seq` chunks, prepending a begin-of-sequence token for Llama, Ministral 3, and Gemma 4.

## Export variants and options

```sh
python -m tensix_bfp.export --config configs/qwen3-4b.toml --model Qwen3-4B --out Qwen3-4B-BFP4 \
    --variant all=bfp4,lm_head=bf16,gptq [--device DEVICE] [--data DIR]
```

The exporter processes one decoder layer at a time, so memory only needs to hold one layer and its calibration activations.

A `--variant` string is a comma-separated list of tokens:

- `GROUP=FMT` for `attn_qkv`, `attn_o`, `mlp_gate_up`, `mlp_down`, and `lm_head` (Qwen3.5 adds `gdn_in`, `gdn_out`, `ab`).
- `all=FMT`, `mix=FMT` (token mixers), and `mlp=FMT`.
- `GROUP@LAYERS=FMT` to scope specific layers (for example `36-39+50`).
- `gptq` to quantize BFP4 groups with GPTQ instead of round to nearest, and `damp=X` for damping.

`max_growth = X` in the config's `[quant]` table bounds GPTQ: an input channel whose rounded values exceed X times the channel's largest original weight goes back to plain rounding. GPTQ moves rounding errors into the channels that the calibration data hardly uses, and without a bound those can grow by orders of magnitude. The bound applies to families that `tensix_bfp.export` rounds layer by layer (`qwen3`, `qwen2`, `qwen3_5`, `qwen3_5_moe`, `llama`, `ministral3`, `lfm3`, `glm4v_text`, `gemma4`, `gemma4_unified`); the others refuse the setting. Without it, an export warns when a channel grows beyond 4 times.

Formats are `bf16`, `bfp8`, and `bfp4`; unnamed groups stay `bf16` (Qwen3.5 `ab` stays `bfp8`). Additional flags:

- `--method exp|gptq`: BFP4 GPTQ with exponent search (default) or without it.
- `--bfp8 rtn|exp|gptq`: BFP8 round to nearest (default), exponent search, or GPTQ.
- `--manifest-format 1|2`: whether `quant4.json` records the LM head's source tensor (default `2`).
- `--no-tf32`: disable TF32 for float32 matmuls.
- `--ple-format bfp4|int2_b32_sym|bf16`: Qwen4 MoE PLE n-gram table format.

`--method` and `--bfp8` apply to the LM head as well; quantizing a tied head quantizes the shared embedding.

Output layout:

| File | Content |
|---|---|
| `layers-NN.safetensors` | decoder layer NN, each quantized matrix stored as bf16 on its grid |
| `head.safetensors` | LM head and final norm |
| `rest.safetensors` | embedding, MTP layers, vision tower, other tensors |
| `model.safetensors.index.json` | weight map with variant metadata |
| `quant4.json` | per-layer projection formats and quantization method |
| `config.json`, tokenizer files | model config and original tokenizer |

## Grid checks and packed checkpoints

```sh
python tools/verify_grid.py EXPORT_DIR             # torch only: every listed matrix on its grid
python tools/pack_tensix.py EXPORT_DIR [--device]  # ttnn: pack, unpack, and compare
```

Both check layer projections (fused and separate experts), quantized LM heads, and `bfp4`/`bfp8` matrices under `global_linears` and `extra` in `quant4.json` (`--layers` filters layer projections only; missing or ambiguous entries fail). `qkv_row_order` in `quant4.json` records fused `self_attn.q_k_v_proj` row ordering (`"spark-llama"` pairs rotary rows in Q/K heads while leaving V in place).

Hugging Face exports ship in packed format (TT-NN tile bytes at 4.5 or 8.5 bits per weight instead of bf16 grid tensors). `tensix_bfp/packed.py` runs standalone with `torch` and `safetensors` only:

```sh
python -m tensix_bfp.packed verify PACKED_DIR
python -m tensix_bfp.packed unpack PACKED_DIR OUT_DIR
python -m tensix_bfp.packed pack EXPORT_DIR OUT_DIR [--at-pack REGEX=FMT]
```

In Python, `load_bf16(PACKED_DIR)` returns a `state_dict` and `iter_bf16` streams tensors one by one. Packed tensors keep their names as `U8 [n_tiles, 576]` (BFP4) or `[n_tiles, 1088]` (BFP8), with a leading experts axis for 3-D tensors. Each 32x32 tile stores 64 shared exponents (one per 16-value row of its four 16x16 faces) followed by sign + 3-bit or 7-bit magnitudes. `tensix_pack.json` records format, shapes, orientation, and decoded bf16 SHA-256. Decoding recovers the bf16 export bit-for-bit (`-0.0` becomes `+0.0`). Matrices whose dimensions are not multiples of 32 stay bf16; `--at-pack` rounds matching bf16 tensors (such as `mtp.*`); use `tools/pack_tensix.py` when `qkv_row_order` is present.

## Evaluation (`kl` and `answers`)

```sh
python -m tensix_bfp.kl --config configs/qwen3-4b.toml --base Qwen3-4B --model Qwen3-4B-BFP4 [--device DEVICE]
python -m tensix_bfp.answers run Qwen3-4B --tokenizer Qwen3-4B --out bf16.json
python -m tensix_bfp.answers run Qwen3-4B-BFP4 --tokenizer Qwen3-4B --out export.json
python -m tensix_bfp.answers score export.json --ref bf16.json
```

`tensix_bfp.kl` scores mean KL(bf16 || export), top-1 agreement, and top-5 overlap over the full vocabulary on the config's sequences (raw or chat-templated), spooling reference log-probs under `TMPDIR` (~16 GiB for 16 sequences x 1,024 positions at 262,144 vocab).

`tensix_bfp.answers` runs 33 fixed English and Korean prompts (`tensix_bfp/answers.json`) greedily and scores items where bf16's top-2 logit gap is at least 1.0 (`--thinking` plus `--think`/`--think-ref` keeps a reasoning item when thinking mode answers it right; `prompts` dumps token IDs for external runners).

## Reproduce a published export

Pin `torch 2.10`, `transformers 5.22.1`, `safetensors 0.8.0`, `tokenizers 0.23.3` (plus `flash-linear-attention 0.6.0` for Qwen3.5) and match the calibration text hashes. Copy `--variant` from `quant4.json`, map `rounding.method` to `--method` and `rounding.bfp8` to `--bfp8`, and pass `--manifest-format 1` if `lm_head_tensor` is absent.

`--method gptq --bfp8 rtn` reproduces v0.2.0 and earlier LM heads across all three formats:

| Head | Rounding | Matches earlier head with |
|---|---|---|
| `bf16` | none | any rounding options |
| `bfloat4_b` | follows `--method` when GPTQ is enabled | `--method gptq`, or GPTQ off |
| `bfloat8_b` | follows `--bfp8` | `--bfp8 rtn`, or `--bfp8 gptq` with GPTQ off |
