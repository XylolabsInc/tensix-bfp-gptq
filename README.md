<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/xylolabs-lockup-dark.svg">
    <img src="assets/xylolabs-lockup.svg" alt="Xylolabs" width="360">
  </picture>
</p>

<h1 align="center">tensix-bfp-gptq</h1>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-555555" alt="Apache-2.0 license"></a>
  <img src="https://img.shields.io/badge/language-Python-007ec6" alt="Language Python">
  <a href="https://huggingface.co/collections/Xylolabs/tenstorrent-tensix-bfp4-bfp8-6b043e4d8a67f2e9f58155cb"><img src="https://img.shields.io/badge/Hugging%20Face-collection-ffbf00" alt="Hugging Face collection"></a>
  <a href="docs/"><img src="https://img.shields.io/badge/docs-read-007ec6" alt="Documentation"></a>
</p>

Quantize Hugging Face model weights to BFP4 or BFP8, the 4-bit and 8-bit block floating-point formats of Tenstorrent Tensix chips. With `Qwen/Qwen3-4B` downloaded to `Qwen3-4B/` and the [calibration data](#export-a-model) fetched, this exports Qwen3-4B:

```sh
python -m tensix_bfp.export --config configs/qwen3-4b.toml --model Qwen3-4B --out Qwen3-4B-BFP4 \
  --variant all=bfp4,lm_head=bf16,gptq
```

The packed BFP4 export of Qwen3-4B agreed with BF16 on [89.30%](https://huggingface.co/Xylolabs/Qwen3-4B-Tenstorrent-Tensix/blob/021c5b8b357854f29c16801de88cc08b7dcb3f25/BENCHMARKS.md#L9) of top-token predictions across English and Korean text from WikiText-2 and Korean Wikipedia, with and without the chat template.

[Hugging Face collection](https://huggingface.co/collections/Xylolabs/tenstorrent-tensix-bfp4-bfp8-6b043e4d8a67f2e9f58155cb) · [Xylolabs](https://xylolabs.com)

## Quickstart for humans

These steps are for Linux or macOS and need no Tenstorrent card. They install the package with [uv](https://docs.astral.sh/uv/), download Qwen3-0.6B (1.5 GB), round its weights to BFP4 on the CPU and check the result:

```sh
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
git clone --branch v0.5.0 --depth 1 https://github.com/XylolabsInc/tensix-bfp-gptq
cd tensix-bfp-gptq
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install --torch-backend cpu -e .

uvx hf download Qwen/Qwen3-0.6B --local-dir Qwen3-0.6B
python -m tensix_bfp.export --config configs/qwen3-0.6b.toml --model Qwen3-0.6B \
  --out Qwen3-0.6B-BFP4 --variant all=bfp4,lm_head=bf16
python tools/verify_grid.py Qwen3-0.6B-BFP4
```

The export takes a few minutes. The last command prints:

```text
196 matrices checked, 0 off the grid
```

`Qwen3-0.6B-BFP4/` is a normal checkpoint whose weights already sit on the BFP4 grid, so TT-NN, Tenstorrent's library, packs them without rounding again.

This is plain rounding. GPTQ, which uses calibration text, keeps more accuracy: [Export a model](#export-a-model) shows it, together with packing and evaluation, and it is much faster on a CUDA GPU (leave out `--torch-backend cpu`). [docs/reference.md](docs/reference.md) has the variant syntax and the packed format, and [docs/models.md](docs/models.md) lists the configs.

## Quickstart for agents

Start Claude Code, Codex or another coding agent in an empty folder and paste this:

```text
Set up https://github.com/XylolabsInc/tensix-bfp-gptq for me.
Read README.md, AGENTS.md and docs/agent-quickstart.md there first, then follow
docs/agent-quickstart.md. Show me the real output of the smoke test. It should end with:
d239e3fe520c8c2bc73b5a0ca506cb98f999974b05031330bfd6567d970f3e2b
Ask me before you use sudo, install a driver or open a card.
```

[docs/agent-quickstart.md](docs/agent-quickstart.md) has the host checks, install steps with fixed versions and fixes for common errors.

## Format and method

TT-NN computes `x @ W` with `W` transposed to `[in, out]`. Each 16-element tile row shares one 8-bit exponent (the max of the 16), plus sign and mantissa with an explicit leading 1: 3 mantissa bits for BFP4 (4.5 bits per weight) and 7 for BFP8 (8.5 bits per weight). `tensix_bfp.bfp.bfp()` matches `tt-metal`'s host packer bit-for-bit.

GPTQ (Frantar et al., 2022) quantizes one input channel at a time and propagates error across remaining columns. For BFP4, the default `exp` method also tries one exponent step lower per block and keeps the smaller error. Weights stay exact in `ttnn.as_tensor`, `tt-transformers --use_hf_rope`, and `tt-metal` demos at matching dtypes (`tt-transformers` without `--use_hf_rope` and `tt-forge`'s `experimental_weight_dtype` re-quantize them).

## Export a model

```sh
# 1. Fetch calibration texts (WikiText-2 + Korean Wikipedia extracts)
python -m tensix_bfp.data fetch

# 2. Export a model to BFP4 with GPTQ (one layer in memory at a time)
python -m tensix_bfp.export --config configs/qwen3-4b.toml --model Qwen3-4B --out Qwen3-4B-BFP4 \
    --variant all=bfp4,lm_head=bf16,gptq

# 3. Check grid exactness and pack native tile bytes (4.5 / 8.5 bpw)
python tools/verify_grid.py Qwen3-4B-BFP4
python -m tensix_bfp.packed pack Qwen3-4B-BFP4 Qwen3-4B-BFP4-packed

# 4. Evaluate KL divergence and fixed-prompt answers
python -m tensix_bfp.kl --config configs/qwen3-4b.toml --base Qwen3-4B --model Qwen3-4B-BFP4
python -m tensix_bfp.answers run Qwen3-4B --tokenizer Qwen3-4B --out bf16.json
python -m tensix_bfp.answers run Qwen3-4B-BFP4 --tokenizer Qwen3-4B --out export.json
python -m tensix_bfp.answers score export.json --ref bf16.json
```

Variant syntax, packed tile wire format, reproduction pins, and evaluation flags live in [docs/reference.md](docs/reference.md).

Inkling-2 and Varloop use `--variant bfp4` with a local checkpoint. The exporter rounds the text
weights without calibration and writes `top.safetensors`, one shard per layer, and `export.json`.
See the [Inkling-2 and Varloop recipe](docs/models.md#inkling-2-and-varloop).

## Supported models

29 model families under `configs/`: Qwen3, Qwen2.5, Qwen3.5/3.8, Qwen3.5/3.6 MoE, Qwen4 MoE, Gemma 4, Llama 3.x, Ministral 3, LFM3, GLM-4.6V-Flash, MiniCPM5 MoE, Raon-1-mini, GigaChat4, Maxwell MoE, Nemotron-H, FLUNG-8B, Inkling-2, LemonDecider, Granite Embedding Vision, Whisper, Cohere Transcribe 2.0, Qwen3-TTS, Chronos-3, GR00T, RLDX-1.1, Z-Image-Turbo, Ming-Image, and Kandinsky ImageSR 2.0. See [docs/models.md](docs/models.md) for the full config table and per-family export workflows.

## Tests

```sh
pytest                           # ttnn tests skip without ttnn or a chip
python tests/test_ttnn_pack.py   # ttnn packer tests alone
ruff check . && ruff format --check .
```

## License

Apache-2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)). Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Tenstorrent Inc. Tenstorrent, Tensix, Blackhole, and Wormhole are trademarks or registered trademarks of Tenstorrent Inc.
