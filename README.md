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

Quantize Hugging Face model weights to BFP4 or BFP8 for Tenstorrent Tensix. [Prepare the model and calibration data](#export-a-model), then export Qwen3-4B.

```sh
python -m tensix_bfp.export --config configs/qwen3-4b.toml --model Qwen3-4B --out Qwen3-4B-BFP4 \
  --variant all=bfp4,lm_head=bf16,gptq
```

The packed BFP4 export of Qwen3-4B agreed with BF16 on [89.30%](https://huggingface.co/Xylolabs/Qwen3-4B-Tenstorrent-Tensix/blob/021c5b8b357854f29c16801de88cc08b7dcb3f25/BENCHMARKS.md#L9) of top-token predictions across English and Korean text from WikiText-2 and Korean Wikipedia, with and without the chat template.

[Hugging Face collection](https://huggingface.co/collections/Xylolabs/tenstorrent-tensix-bfp4-bfp8-6b043e4d8a67f2e9f58155cb) · [Xylolabs](https://xylolabs.com)

## How to start with agents

Start Claude Code, Codex, Antigravity or another coding agent in an empty folder and paste this:

```text
Set up https://github.com/XylolabsInc/tensix-bfp-gptq for me.
1. Read its README.md and AGENTS.md on GitHub first; the quickstart clones the repository itself.
2. Run the prerequisite checks and tell me what is missing before you install anything.
3. Follow "Quickstart (for agents)" in the README with the release it names: use the CPU build of PyTorch.
4. Run the smoke test. It should end with:
   d239e3fe520c8c2bc73b5a0ca506cb98f999974b05031330bfd6567d970f3e2b
5. Show me the real output, say whether it matches, and list what you installed and where.
Ask me before you use sudo, install or load a driver, or open a card.
```

Then ask for what you need, for example:

- "Quantize Qwen3-0.6B to BFP4 with GPTQ and compare its KL with plain rounding."
- "Export the result as a packed folder for tensix-runner."

Everything here runs on a CPU, and a GPU makes exports faster. Only the `ttnn` checks need a Tenstorrent card, and the agent asks before it opens one. While cloning a release, git may warn that the tag "is not a commit"; that is harmless. [AGENTS.md](AGENTS.md) has the rules for working on the code.

## Format and method

TT-NN computes `x @ W` with `W` transposed to `[in, out]`. Each 16-element tile row shares one 8-bit exponent (the max of the 16), plus sign and mantissa with an explicit leading 1: 3 mantissa bits for BFP4 (4.5 bits per weight) and 7 for BFP8 (8.5 bits per weight). `tensix_bfp.bfp.bfp()` matches `tt-metal`'s host packer bit-for-bit.

GPTQ (Frantar et al., 2022) quantizes one input channel at a time and propagates error across remaining columns. For BFP4, the default `exp` method also tries one exponent step lower per block and keeps the smaller error. Weights stay exact in `ttnn.as_tensor`, `tt-transformers --use_hf_rope`, and `tt-metal` demos at matching dtypes (`tt-transformers` without `--use_hf_rope` and `tt-forge`'s `experimental_weight_dtype` re-quantize them).

## Quickstart (for agents)

The CPU path needs no Tenstorrent card.

```sh
uname -sm                  # any OS for the CPU path; Linux x86_64 for the ttnn extra
python3 --version          # Python 3.11 or newer; 3.12 for the ttnn extra
uv --version               # uv 0.9.8 or newer
df -Pk . | awk 'NR==2 {print ($4 >= 4194304) ? "disk-ok" : "need 4 GiB"}'   # disk-ok
```

Only for the `ttnn` extra and a card, on Linux:

```sh
ldd --version | head -1    # glibc 2.34 or newer
ls /dev/tenstorrent        # needs the device: one node per chip (0 1 2 3 by-id on a QuietBox 2)
```

Install v0.5.0 with pinned versions (CPU build of PyTorch):

```sh
git clone --branch v0.5.0 --depth 1 https://github.com/XylolabsInc/tensix-bfp-gptq
cd tensix-bfp-gptq
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python --torch-backend cpu -e ".[test]" \
  torch==2.16.0 transformers==5.27.1 safetensors==0.8.0 tokenizers==0.23.3 \
  accelerate==1.16.0 pytest==9.2.0 ruff==0.17.8
source .venv/bin/activate
```

Drop `--torch-backend cpu` to get the CUDA build; `tensix_bfp.export` picks `cuda:0` when PyTorch sees a GPU (`--device` overrides it).

Smoke test: round a fixed 64x64 tensor to BFP4 and hash the result.

```sh
python -c "import hashlib, torch; from tensix_bfp.bfp import bfp; w = ((torch.arange(4096) * 2654435761 % 65521) - 32760).float().reshape(64, 64) / 1024; print(hashlib.sha256(bfp(w, 3).numpy().tobytes()).hexdigest())"
# d239e3fe520c8c2bc73b5a0ca506cb98f999974b05031330bfd6567d970f3e2b
```

Needs the device: a Tenstorrent card, or ttsim v1.16.0 and SFPI 7.96.0 set up as in [docs/reference.md](docs/reference.md#ttsim-and-sfpi-setup). Linux x86_64 with Python 3.12 only.

```sh
./scripts/install.sh --ttnn      # adds ttnn==0.83.0 to .venv
python tests/test_ttnn_pack.py   # bfp() against ttnn's own packer, plus a device DRAM round trip
```

Common failures:

- `AttributeError: module 'torch._C' has no attribute '_dlpack_exchange_api'` → another PyTorch's `lib/` is on `LD_LIBRARY_PATH` (CUDA containers set this); `unset LD_LIBRARY_PATH`.
- `No module named pip` → uv venvs ship without pip; install with `uv pip install --python .venv/bin/python ...`.
- `install.sh: --ttnn requires Linux x86_64 with Python 3.12.` → run the ttnn steps on a Linux x86_64 host.
- `ttnn is not installed: skipped` from `tests/test_ttnn_pack.py` → install the `ttnn` extra.
- `ttnn sees no Tenstorrent card or simulator: skipped (...)` → export `TT_METAL_SIMULATOR` as in docs/reference.md, or run on a card.

Outputs: the environment in `.venv/`, calibration texts in `$TENSIX_BFP_DATA` (default `~/.cache/tensix_bfp/data`), exports and packed checkpoints in the directories passed as `--out` and to `packed pack`, answer files at each `--out` path, and downloaded wheels in uv's cache (`uv cache dir`).

### Slow start (for humans)

tensix-bfp-gptq rounds the linear-layer weights of a Hugging Face model to the BFP4 or BFP8 grid TT-NN uses on Tensix and writes a bf16 safetensors checkpoint that TT-NN packs as it is. Quantization runs on a CPU or a CUDA GPU; only the ttnn checks need a card or ttsim.

1. `./scripts/install.sh` creates `.venv` and installs the package with pytest and ruff. `--check` also runs the tests; `--ttnn` adds `ttnn` 0.83.0 (Linux x86_64, Python 3.12). To use an existing environment instead, run `pip install .`, `pip install ".[ttnn]"` or `pip install ".[test]"`.
2. `source .venv/bin/activate`, then follow [Export a model](#export-a-model): fetch the calibration texts, export, check the grid, pack, evaluate.
3. [docs/reference.md](docs/reference.md) has the variant syntax, the packed tile format and the ttsim setup; [docs/models.md](docs/models.md) lists every config. [AGENTS.md](AGENTS.md) has the rules for changing the code.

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
