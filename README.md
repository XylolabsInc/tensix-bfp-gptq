<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/xylolabs-lockup-dark.svg">
    <img src="assets/xylolabs-lockup.svg" alt="Xylolabs" width="360">
  </picture>
</p>

<h1 align="center">tensix-bfp-gptq</h1>

<p align="center"><b>GPTQ to BFP4 and BFP8 for Tenstorrent Tensix</b></p>

<p align="center">
  <img alt="BFP4 / BFP8: supported" src="https://img.shields.io/badge/BFP4%20%2F%20BFP8-supported-41B9B9">
  <img alt="GPTQ: supported" src="https://img.shields.io/badge/GPTQ-supported-41B9B9">
  <img alt="Round to nearest: supported" src="https://img.shields.io/badge/round%20to%20nearest-supported-41B9B9">
  <img alt="tt-metal packer match: bit for bit" src="https://img.shields.io/badge/tt--metal%20packer%20match-bit%20for%20bit-41B9B9">
  <img alt="Model families: 26" src="https://img.shields.io/badge/model%20families-26-41B9B9">
  <br>
  <img alt="Tenstorrent Tensix" src="https://img.shields.io/badge/Tenstorrent-Tensix-6C3BAA">
  <img alt="Python 3.11+" src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&amp;logoColor=white">
  <img alt="PyTorch 2.6+" src="https://img.shields.io/badge/PyTorch-2.6%2B-EE4C2C?logo=pytorch&amp;logoColor=white">
  <img alt="transformers 5.13+" src="https://img.shields.io/badge/transformers-5.13%2B-FFD21E?logo=huggingface&amp;logoColor=black">
  <img alt="ttnn 0.83.0" src="https://img.shields.io/badge/ttnn-0.83.0-6C3BAA">
  <img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-555555">
</p>

[Hugging Face](https://huggingface.co/Xylolabs)

tensix-bfp-gptq quantizes the linear layers of a Hugging Face LLM to TT-NN's block floating point formats,
`ttnn.bfloat4_b` (BFP4) and `ttnn.bfloat8_b` (BFP8), with GPTQ or round to nearest. The output is a
bf16 safetensors checkpoint whose values already sit on the grid: TT-NN packs it without quantizing
again, and transformers runs the same weights.

## Format and method

TT-NN computes `x @ W` with `W` laid out `[in, out]`, the transpose of a PyTorch `Linear` weight. In
tile layout, each block of 16 consecutive values in a row shares one 8-bit exponent, the largest of
the 16. Each value keeps a sign and a mantissa with an explicit leading one: 3 bits for BFP4, 7 for
BFP8, so 4.5 and 8.5 bits a weight. `tensix_bfp.bfp.bfp()` matches tt-metal's host packer bit for bit.

GPTQ (Frantar et al., 2022) quantizes one input channel at a time and spreads each column's error
over the columns not yet quantized. For BFP4 the default method `exp` also tries each block's
exponent one step lower and keeps whichever gives the smaller error.

The values stay exact wherever a runtime packs them as `[in, out]` at their own format or a wider
one: `ttnn.as_tensor`, tt-transformers with `--use_hf_rope`, and the tt-metal demos at matching
dtypes. tt-transformers without `--use_hf_rope` and tt-forge's `experimental_weight_dtype`
re-quantize them.

## Install

```
pip install .            # torch, safetensors, transformers, tokenizers, accelerate
pip install ".[ttnn]"    # also ttnn 0.83.0, for tools/pack_tensix.py and the ttnn tests
pip install ".[test]"    # pytest
```

The package needs Python 3.11 or later; the `ttnn` extra needs Python 3.12 on Linux x86_64 with
glibc 2.34 or later. ttnn packs on the host but still needs a Tenstorrent card or Tenstorrent's
simulator, [ttsim](https://github.com/tenstorrent/ttsim) (v1.16.0). Device round trips (`--device`,
the DRAM test) also need SFPI 7.96.0:

```
curl -LO https://github.com/tenstorrent/ttsim/releases/download/v1.16.0/libttsim_bh.so
curl -L -o soc_descriptor.yaml https://raw.githubusercontent.com/tenstorrent/tt-metal/v0.83.0/tt_metal/soc_descriptors/blackhole_140_arch.yaml
export TT_METAL_SIMULATOR=$PWD/libttsim_bh.so TT_METAL_SLOW_DISPATCH_MODE=1
curl -LO https://github.com/tenstorrent/sfpi/releases/download/7.96.0/sfpi_7.96.0_x86_64_debian.txz
echo 'e66f4452a3cb50ed1477e690e5af1e2dbdc06894c2472e11dc91c8038a9d1d9e  sfpi_7.96.0_x86_64_debian.txz' | sha256sum -c -
tar -xJf sfpi_7.96.0_x86_64_debian.txz -C "$(python -c 'import os, ttnn; print(os.path.dirname(ttnn.__file__))')/runtime"
```

For tt-metal older than v0.83, `soc_descriptor.yaml` must sit beside the simulator library.

## Models

| Config `family` | Models | Configs |
|---|---|---|
| `qwen3` | Qwen3 dense | `qwen3-0.6b`, `qwen3-4b`, `qwen3-8b`, `qwen3-14b`, `qwen3-32b` |
| `qwen2` | Qwen2.5 (q, k and v biases kept as stored) | `qwen25-7b` |
| `glm4v_text` | GLM-4.6V-Flash text decoder (BFP4 recipe with BFP8 fused gate/up and BFP8 q/k/v and down_proj in layers 0-2; BFP8 control with `--variant all=bfp8,lm_head=bf16`) | `glm46v-flash` |
| `qwen3_5` | Qwen3.5 / Qwen3.8 dense (Gated DeltaNet and gated attention) | `qwen35-0.8b`, `qwen35-4b`, `qwen35-9b`, `qwen38-27b`, `arete-27b` |
| `lfm3` | LFM3-1.7B and LFM3-Omni-2B text decoder (Transformers 5.25.0 or later) | `lfm3-1.7b`, `lfm3-omni-2b-text` |
| `gemma4` | Gemma 4 E2B, E4B, 31B | `gemma4-e2b`, `gemma4-e2b-qat`, `gemma4-e4b`, `gemma4-31b` |
| `gemma4_unified` | Gemma 4 12B | `gemma4-12b` |
| `ministral3` | Ministral 3 (text model, from a text-only copy) | `ministral3-14b` |
| `llama` | Llama 3.x | `llama-3.1-8b`, `llama-3.1-8b-cal4x` |
| `chronos3` | Chronos-3 (time-series forecasting) | `chronos-3-tiny`, `chronos-3-mini`, `chronos-3-small`, `chronos-3-base`, `chronos-3-large` |
| `whisper` | Whisper (speech recognition) | `whisper-large-v3`, `whisper-large-v3-turbo` |
| `qwen3_tts` | Qwen3-TTS 12 Hz (speech synthesis) | `qwen3-tts-12hz-0.6b-customvoice`, `qwen3-tts-12hz-1.7b-customvoice`, `qwen3-tts-12hz-1.7b-voicedesign`, `qwen3-tts-12hz-0.6b-base`, `qwen3-tts-12hz-1.7b-base` |
| `qwen4_moe` | Qwen4 MoE (mHC, PLE, sigmoid GDN, routed and shared experts) | `qwen4-35b-a3b` |
| `minicpm5_moe` | MiniCPM5 MoE (gated attention; 160 routed experts with a correction bias and a shared expert; BFP8; a BFP4 routed-expert recipe runs on a tiny checkpoint) | `minicpm5-15b-a2.5b` |
| `gigachat4` | GigaChat4-37B-A4B and base (BFP4 routed experts with BFP8 projections; Noncommercial License 1.0) | `gigachat4-37b-a4b` |
| `maxwell_moe` | Maxwell MoE (mHC, sigmoid routing with expert bias, shared expert; data-free rounding, `[model] layers` for a reduced copy) | `maxwell-v1-flash` |
| `gr00t` | NVIDIA GR00T-N1.7-3B, N1.6-3B, N1.5-3B, and N1-2B (VLA policies) | `gr00t-n17-3b`, `gr00t-n16-3b`, `gr00t-n15-3b`, `gr00t-n1-2b` |
| `flung` | FLUNG-8B (flow-matching Text-DiT) | `flung-8b` |
| `inkling2_loop` | Inkling-2-Mini and TML-d24-varloop (recurrent MoE) | `inkling-2-mini`, `tml-d24-varloop` |
| `cohere_transcribe_v2` | Cohere Transcribe 2.0 and 2.0-Nano (Conformer ASR + alignment) | `cohere-transcribe-2.0`, `cohere-transcribe-2.0-nano` |
| `kandinsky_sr2` | Kandinsky-ImageSR-2.0 (1-step super-resolution DiT) | `kandinsky-imagesr-2.0` |
| `lemondecider` | LemonDecider-4B-preview (hybrid GDN + bidirectional attention classifier) | `lemondecider-4b` |
| `granite_vision` | Granite-Embedding-748M-Vision-R2 (ModernBERT, SigLIP2 NaFlex and Q-Former embedding model) | `granite-embedding-748m-vision-r2` |
| `nemotron_h` | NVIDIA-Nemotron-3-Nano-4B (dense Nemotron-H: Mamba-2, attention, ReLU-squared MLP) | `nemotron-3-nano-4b` |
| `z_image_turbo` | Z-Image-Turbo (text-to-image) | `z-image-turbo` |
| `ming_image` | Ming-Image-0.2-Design (text-to-image bundle: Bailing MoE conditioning, Qwen2 connector, DiT, Qwen-Image VAE) | `ming-image-0.2-design` |

## Usage

### Calibration texts

```
python -m tensix_bfp.data fetch [--data DIR] [--extra]   # default $TENSIX_BFP_DATA or ~/.cache/tensix_bfp/data
python -m tensix_bfp.data check [--data DIR] [--extra]
```

`--extra` also fetches two more calibration texts, `calib3_en` and `calib3_ko`, which
`configs/llama-3.1-8b-cal4x.toml` uses for four times the calibration tokens (262,144).

The texts are WikiText-2 (train and test; CC BY-SA 3.0 and GFDL) and extracts of Korean Wikipedia
articles (CC BY-SA 4.0, most text also GFDL). Both are downloaded from their sources, not shipped
here. `tensix_bfp/data.py` records each file's source and SHA-256.

Calibration takes `[calib] tokens` tokens, split evenly over `[calib] texts` in sequences of
`[calib] seq`. For Llama, Ministral 3 and Gemma 4, each sequence starts with the begin-of-sequence
token.

### Export

```
python -m tensix_bfp.export --config configs/qwen3-4b.toml --model Qwen3-4B --out Qwen3-4B-BFP4 \
    --variant all=bfp4,lm_head=bf16,gptq [--device DEVICE] [--data DIR]
```

`--model` is the original checkpoint. The exporter processes one decoder layer at a time, so memory
must hold one layer and its calibration activations.

A variant is a comma list:

- `GROUP=FMT` for `attn_qkv`, `attn_o`, `mlp_gate_up`, `mlp_down` and `lm_head` (Qwen3.5 adds
  `gdn_in`, `gdn_out` and `ab`);
- `all=FMT`, `mix=FMT` (the token mixers) and `mlp=FMT`;
- `GROUP@LAYERS=FMT` for some layers only, with LAYERS like `36-39+50`;
- `gptq` to quantize the BFP4 groups with GPTQ (otherwise with round to nearest), and `damp=X` for
  its damping.

The formats are `bf16`, `bfp8` and `bfp4`. Unnamed groups stay bf16 (Qwen3.5's `ab` stays bfp8).

The other options:

- `--method exp|gptq`: BFP4 GPTQ with the exponent search (the default) or without it.
- `--bfp8 rtn|exp|gptq`: BFP8 with round to nearest (the default), the exponent search or GPTQ.
- `--manifest-format 1|2`: whether `quant4.json` records the LM head's source tensor (2, the
  default, does).
- `--no-tf32`: turns off TF32 for float32 matrix multiplications.
- `--ple-format bfp4|int2_b32_sym|bf16`: selects the Qwen4 MoE PLE n-gram table format.

`--method` and `--bfp8` also apply to the LM head. Quantizing a tied head also quantizes the shared
embedding.

The output contains these files:

| file | content |
|---|---|
| `layers-NN.safetensors` | decoder layer NN, each quantized matrix as bf16 on its grid |
| `head.safetensors` | the LM head and the final norm |
| `rest.safetensors` | every other tensor: the embedding, MTP layers, a vision tower |
| `model.safetensors.index.json` | the weight map, with the variant in its metadata |
| `quant4.json` | each projection's format per layer and the quantization method |
| `config.json`, tokenizer files | model config and the original tokenizer |

The GLM-4.6V-Flash `glm4v_text` export contains a text decoder and LM head. Its config names
`Glm4vTextModel`. Use `tensix-runner run` for text generation. To load the decoder in
Transformers 5.13.0, map the original tensor prefix to the text model:

```python
from transformers.models.glm4v.modeling_glm4v import Glm4vTextModel

model = Glm4vTextModel.from_pretrained(
    export_dir, key_mapping={r"^model\.language_model\.": ""}, local_files_only=True
)
```

Ministral 3's BF16 release is a vision-language checkpoint, so it needs a text-only copy first:

```
python -m tensix_bfp.ministral3 Ministral-3-14B-Instruct-2512-BF16 Ministral-3-14B-text
```

Chronos-3 takes `--variant bfp4` or `--variant bfp8` and generates its own calibration series for
BFP4. Pass `--source-revision` with the source checkpoint's Hugging Face commit if the download
metadata is unavailable.

Use the local `Tongyi-MAI/Z-Image-Turbo` checkpoint at revision `f332072a`.

```sh
python -m tensix_bfp.export --config configs/z-image-turbo.toml --model Z-Image-Turbo \
    --out z-image-turbo-bfp8 --device cpu
```

The bundle includes the tokenizer, fixed-shift scheduler, full Qwen3 backbone, diffusion
transformer and BF16 VAE decoder. The BFP8 control rounds attention and MLP weights to nearest
and writes native tile bytes. BFP8 defaults to CPU even on a CUDA host. The exporter verifies the
pinned source files before publishing and records their digest and the export runtime in the root
config. When rerun with the same inputs and runtime, it clears abandoned staging files and
rechecks each published component and its `COMPLETE` marker.
Check the packed matrices again with `tensix-bfp-packed verify` on the
`text_encoder` and `transformer` subdirectories.

For the mixed recipe, run from this checkout in a reference environment with
Diffusers 0.36.0, Transformers 4.57.1, PyTorch, Accelerate and safetensors. Point
`CLIP` at the local safetensors copy of the pinned OpenAI CLIP checkpoint and processor.
The prompt files under `configs/z-image-turbo-prompts/` are original captions under this
repository's Apache-2.0 license. Their SHA-256 digests and seeds are frozen in
`configs/z-image-turbo.toml`.
[Public checkpoint](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo/tree/f332072aa78be7aecdf3ee76d5c247082da564a6)
· [CLIP evaluator](https://huggingface.co/openai/clip-vit-large-patch14/tree/32bd64288804d66eefd0ccbe215aa642df71cc41)

```sh
CONFIG=configs/z-image-turbo.toml
python -m tensix_bfp.zimage_calibration --config "$CONFIG" --model "$MODEL" \
    --out "$OUT/hessians" --device cuda:0
python -m tensix_bfp.export --config "$CONFIG" --model "$MODEL" \
    --variant mixed --hessians "$OUT/hessians" --out "$OUT/mixed" --device cuda:0
python -m tensix_bfp.export --config "$CONFIG" --model "$MODEL" \
    --variant bfp8 --out "$OUT/bfp8" --device cpu
python -m tensix_bfp.zimage_quality --config "$CONFIG" --model "$MODEL" \
    --mixed "$OUT/mixed" --control "$OUT/bfp8" --clip "$CLIP" \
    --out "$OUT/quality" --device cuda:0
```

Capture uses the original BF16 projection inputs for the eight positive noise levels.
Qwen is evaluated once per caption because each size and seed uses the same caption
encoding. Learned caption pad rows flow through the refiners and joint blocks.
The capture checkpoints cumulative FP32 Gram triangles and the completed prompt
prefix per site. The dry run can store caption inputs as exact BF16 factors with their
original row boundaries. The full profile always accumulates FP32 Grams. Restart capture
with the same inputs and runtime after an interruption. Use fresh directories for artifacts
from before the source and runtime receipts were introduced.

The mixed bundle applies activation-order GPTQ to the BF16 MLP weights with
0.1 times the mean Hessian diagonal and exponent offsets -1 and 0. Attention
uses BFP8 round-to-nearest. Add calibration-selected MLP promotions to
`[quant.promotions]` before the held-out run. The scorer checks the mixed bundle's
calibration prompt digests, ordered IDs, seeds, sizes and steps against the config.
It decodes the rounded weights into PyTorch and scores both candidates against the
Diffusers BF16 reference using the same FP32 initial latent. The quality directory
contains final FP32 latents, RGB in [0,1] before PNG conversion and `report.json` with
`quantization_passed`, per-size metrics and prompt tails.

Release acceptance requires scoring the native runner's outputs with the saved FP32 initial
latents. At load, the runner must use `runner_load_checks` in the root config to check the two
FP32 rotary files against their manifest digests and component shapes. It checks `qkv_order`
before importing and fusing Q, K and V, and checks the DiT's even-then-odd per-head permutation
on the declared Q/K projections and norm gains. The tile data already uses that permutation.

For the CPU dry run, use `--device cpu` throughout, add `--dry-run --checkpoint-every 2`
to capture and `--dry-run` to scoring. This uses 256x256, four calibration prompts and
two held-out prompts with one seed each. Its report records `quantization_passed` as `null`.

Whisper calibrates on FLEURS dev clips (CC BY 4.0) from tt-metal v0.81.1's Whisper demo: pass that
demo's `dataset` folder as `--data`; the configs pin each clip's SHA-256. BFP4 is
`--variant all=bfp8,enc_fc1=bfp4,enc_fc2=bfp4,lm_head=bf16,gptq --method exp --bfp8 rtn`; BFP8 is
`--variant all=bfp8,lm_head=bf16`.

Qwen3-TTS calibrates on the same English texts as the LLMs, run through the qwen-tts 0.1.1 reference in
its own environment (`TENSIX_SPEECH_ORACLE_PYTHON`); the talker, code predictor and speech tokenizer are exported
together.

### Check an export

```
python tools/verify_grid.py EXPORT_DIR             # torch only: every listed matrix on its grid
python tools/pack_tensix.py EXPORT_DIR [--device]  # ttnn: pack each matrix, unpack, compare
```

Both tools cover the layer projections (fused experts and separately stored experts included), a
quantized LM head, and the `bfp4` and `bfp8` matrices under `global_linears` and `extra` in
`quant4.json`. `--layers` limits the layer projections only. A missing or ambiguous declared
projection fails.

`qkv_row_order` in `quant4.json` names the row order in which a fused `self_attn.q_k_v_proj` lies
on the grid. The supported value, `"spark-llama"`, puts each rotary pair side by side in the q and
k heads and leaves the v rows in place.

### Packed checkpoints

A packed checkpoint, as the Hugging Face model repos carry it, stores each BFP4 or BFP8 matrix as
the tile bytes TT-NN keeps for it, 4.5 or 8.5 bits a weight, instead of bf16 values on the grid.
`tensix_bfp/packed.py` reads and writes it with torch and safetensors only, also when copied on its
own; each model repo ships it.

```
python -m tensix_bfp.packed verify PACKED_DIR             # decode and check every packed tensor
python -m tensix_bfp.packed unpack PACKED_DIR OUT_DIR     # the bf16 checkpoint, for transformers
python -m tensix_bfp.packed pack EXPORT_DIR OUT_DIR [--at-pack REGEX=FMT]
```

In Python, `load_bf16(PACKED_DIR)` returns `{name: tensor}` for `load_state_dict`, and
`iter_bf16` yields the tensors one at a time.

A packed tensor keeps its name and is stored as `U8 [n_tiles, 576]` (BFP4) or `[n_tiles, 1088]`
(BFP8), with a leading experts axis for a 3-D tensor. Each 32x32 tile holds 64 shared exponents,
one for each 16-value row of its four 16x16 faces, then the values: a sign and a 3-bit or 7-bit
magnitude each. `tensix_pack.json` records each packed tensor's format, shapes, orientation and
the SHA-256 of its decoded bf16 values. Every other tensor is stored as it was.

Decoding gives the bf16 export bit for bit, except that a `-0.0` loads as `+0.0`. `verify` compares
each tensor's hash and its bytes with the ones TT-NN writes for its values.

`pack` packs the matrices that `quant4.json` lists (layer projections, the LM head,
`global_linears` and `extra`), transposed to TT-NN's `[in, out]`. Matrices whose sides are not
multiples of 32 stay bf16. `--at-pack` also rounds the bf16 tensors whose names match (for example
a drafter's `mtp.*` matrices) and records that in `tensix_pack.json`. `packed.pack` cannot pack an
export whose `quant4.json` has a `qkv_row_order`; `tools/pack_tensix.py` applies that order.

### KL divergence

```
python -m tensix_bfp.kl --config configs/qwen3-4b.toml --base Qwen3-4B --model Qwen3-4B-BFP4 [--device DEVICE]
```

The config's evaluation sequences run through the bf16 original and the export, raw or as the
model's reply in its chat template. The output is the mean KL(bf16 || export) over the full
vocabulary, top-1 agreement and top-5 overlap, per sequence, per text and overall.

Reference log-probabilities are spooled to temporary files under `TMPDIR`: about 16 GiB for 16
sequences with 1,024 scored positions each and a 262,144-token vocabulary.

### Answer check

```
python -m tensix_bfp.answers run Qwen3-4B --tokenizer Qwen3-4B --out bf16.json
python -m tensix_bfp.answers run Qwen3-4B-BFP4 --tokenizer Qwen3-4B --out export.json
python -m tensix_bfp.answers score export.json --ref bf16.json
```

It runs 33 fixed prompts in English and Korean with known answers (`tensix_bfp/answers.json`),
answered greedily. An export loses an item when it gets wrong, or breaks, an answer the bf16 model
gets right; items where bf16's top-2 logit gap is under 1.0 do not count. With `run --thinking` for
both models (`score --think ... --think-ref ...`), a reasoning item lost with thinking off counts as
kept when the export gets it right with thinking on. `prompts` writes the token ids for another
runner.

## Reproduce a published export

Use torch 2.10, transformers 5.22.1, safetensors 0.8.0, tokenizers 0.23.3, and calibration texts
that match the recorded hashes. For Qwen3.5, also use flash-linear-attention 0.6.0.
Take the variant from the export's `quant4.json`. Its `rounding.method` maps to `--method` and
`rounding.bfp8` to `--bfp8`. If the manifest has no `lm_head_tensor`, pass `--manifest-format 1`.

`--method gptq --bfp8 rtn` reproduces the LM head of v0.2.0 or earlier in all three formats:

| Head | Rounding | Same as the earlier head with |
|---|---|---|
| `bf16` | none | any rounding options |
| `bfloat4_b` | follows `--method` when GPTQ is enabled | `--method gptq`, or GPTQ disabled |
| `bfloat8_b` | follows `--bfp8` | `--bfp8 rtn`, or `--bfp8 gptq` with GPTQ disabled |

## Tests

```
pytest                           # the ttnn tests skip without ttnn or a chip
python tests/test_ttnn_pack.py   # the ttnn tests alone
```

## License

Apache-2.0 ([LICENSE](LICENSE)). [ORIGINS.md](ORIGINS.md) lists each file's source.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Tenstorrent Inc. Tenstorrent, Tensix, Blackhole, and Wormhole are trademarks or registered trademarks of Tenstorrent Inc.
