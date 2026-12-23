<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Set up tensix-bfp-gptq with a coding agent

```sh
claude "Set up https://github.com/XylolabsInc/tensix-bfp-gptq by following its docs/agent-quickstart.md"
```

Start it in an empty folder. Codex and other coding agents take the same text.

## For the agent

- Ask the user before you use sudo, install or load a driver, or open a card.
- Read [README.md](../README.md) and [AGENTS.md](../AGENTS.md) first. The steps below clone the repository themselves; git may warn that the release tag "is not a commit", which is harmless.
- Run the prerequisite checks. If something is missing, tell the user and ask before you install it. If not, carry on without asking. Skip everything marked "needs the device" unless the user wants to use a card.
- Follow [Steps](#steps) with the release they name, as far as the smoke test. Use the CPU build of PyTorch. Stop there; the rest of the page is for later requests. The last output line should be:

  ```text
  d239e3fe520c8c2bc73b5a0ca506cb98f999974b05031330bfd6567d970f3e2b
  ```

- Show the user the real output, say whether it matches, and list what you installed and where.

## What to ask for next

- "Quantize Qwen3-0.6B to BFP4 with GPTQ and compare its KL with plain rounding."
- "Export the result as a packed folder for tensix-runner."

Everything here runs on a CPU, and a GPU makes exports faster. Only the `ttnn` checks need a Tenstorrent card.

## Steps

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

Needs the device: a Tenstorrent card, or ttsim v1.16.0 and SFPI 7.96.0 set up as in [docs/reference.md](reference.md#ttsim-and-sfpi-setup). Linux x86_64 with Python 3.12 only.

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
