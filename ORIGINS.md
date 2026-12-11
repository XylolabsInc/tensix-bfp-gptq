# Origins

## Classes

- **ours**: written for this repository.
- **ours, follows tt-metal**: its structure follows a named tt-metal file (https://github.com/tenstorrent/tt-metal, Apache-2.0), so it is treated as a
  modified version of that file: it carries that file's Tenstorrent SPDX lines above ours, and [NOTICE](NOTICE) names
  the file. No text is copied beyond calls of tt-metal's public APIs.
- **adapted**: taken from a public repository under its declared license (the source, license and changes are in the
  "Source" and "Notes" columns and in the last section); it keeps that source's copyright line beside ours.

Every file is ours. No file is copied from another code base: the GPTQ step implements the algorithm of Frantar
et al., 2022 (arXiv:2210.17323) from the paper, and the BFP rounding follows TT-NN's `bfloat8_b` and
`bfloat4_b` formats and is compared with stock ttnn's own packing. The code calls the public APIs of torch,
safetensors, tokenizers, transformers and ttnn.

## Files

One row per tracked file, except `LICENSE` (the text of the Apache License, Version 2.0), `NOTICE` and this file;
`tests/test_origins.py` checks that each appears exactly once. "Source" names the file a row follows
or is adapted from. "Lines compared" counts the lines of 30 or more characters (whitespace-normalized), every line
counted, duplicates included; "Lines in tt-metal" counts those also found in the tt-metal tree described below.

| File | Class | Source | Lines compared | Lines in tt-metal | Notes |
|---|---|---|---|---|---|
| `.gitignore` | ours |  | 0 | 0 | ignore patterns |
| `AGENTS.md` | ours |  | 40 | 0 | instructions for coding agents |
| `CHANGELOG.md` | ours |  | 126 | 0 | documentation |
| `CLAUDE.md` | ours |  | 0 | 0 | symbolic link to AGENTS.md |
| `README.md` | ours |  | 218 | 0 | documentation |
| `assets/xylolabs-lockup-dark.svg` | ours |  | 1 | 0 | Xylolabs' logo, hand-written SVG; no generator script |
| `assets/xylolabs-lockup.svg` | ours |  | 1 | 0 | Xylolabs' logo, hand-written SVG; no generator script |
| `configs/arete-27b.toml` | ours |  | 2 | 0 | the export configuration of a published checkpoint |
| `configs/chronos-3-base.toml` | ours |  | 1 | 1 | Chronos-3 base export configuration |
| `configs/chronos-3-large.toml` | ours |  | 1 | 1 | Chronos-3 large export configuration |
| `configs/chronos-3-mini.toml` | ours |  | 1 | 1 | Chronos-3 mini export configuration |
| `configs/chronos-3-small.toml` | ours |  | 2 | 1 | Chronos-3 small export configuration, including the mixed BFP4 recipe |
| `configs/chronos-3-tiny.toml` | ours |  | 1 | 1 | Chronos-3 tiny export configuration |
| `configs/cohere-transcribe-2.0-nano.toml` | ours |  | 5 | 1 | Cohere Transcribe 2.0-Nano portable component export configuration |
| `configs/cohere-transcribe-2.0.toml` | ours |  | 5 | 1 | Cohere Transcribe 2.0 portable component export configuration |
| `configs/flung-8b.toml` | ours |  | 5 | 1 | FLUNG-8B denoising-trajectory export configuration |
| `configs/gemma4-12b.toml` | ours |  | 2 | 0 | the export configuration of a published checkpoint |
| `configs/gemma4-31b.toml` | ours |  | 4 | 0 | the export configuration of a published checkpoint |
| `configs/gemma4-e2b-qat.toml` | ours |  | 2 | 0 | the export configuration of a published checkpoint |
| `configs/gemma4-e2b.toml` | ours |  | 2 | 0 | the export configuration of a published checkpoint |
| `configs/gemma4-e4b.toml` | ours |  | 2 | 0 | the export configuration of a published checkpoint |
| `configs/gigachat4-37b-a4b.toml` | ours |  | 3 | 0 | GigaChat4 mixed BFP4-expert export configuration |
| `configs/glm46v-flash.toml` | ours | GLM-4.6V-Flash config at `411bb4d` | 3 | 0 | Text decoder quantization recipe with BFP8 fused gate/up |
| `configs/gr00t-n1-2b.toml` | ours |  | 2 | 1 | GR00T-N1-2B Spectral-Gram CD export configuration |
| `configs/gr00t-n15-3b.toml` | ours |  | 2 | 1 | GR00T-N1.5-3B Spectral-Gram CD export configuration |
| `configs/gr00t-n16-3b.toml` | ours |  | 2 | 1 | GR00T-N1.6-3B Spectral-Gram CD export configuration |
| `configs/gr00t-n17-3b.toml` | ours |  | 2 | 1 | GR00T-N1.7-3B Spectral-Gram CD export configuration |
| `configs/granite-embedding-748m-vision-r2.toml` | ours |  | 3 | 1 | Granite-Embedding-748M-Vision-R2 Spectral-Gram CD export configuration |
| `configs/inkling-2-mini.toml` | ours |  | 3 | 1 | Inkling-2-Mini recurrent MoE export configuration |
| `configs/kandinsky-imagesr-2.0.toml` | ours |  | 3 | 1 | Kandinsky-ImageSR-2.0 DiT Spectral-Gram CD export configuration |
| `configs/lemondecider-4b.toml` | ours |  | 3 | 1 | LemonDecider-4B-preview hybrid decision classifier export configuration |
| `configs/lfm3-1.7b.toml` | ours |  | 1 | 0 | LFM3-1.7B BFP8 export |
| `configs/lfm3-omni-2b-text.toml` | ours |  | 1 | 0 | LFM3-Omni-2B text BFP8 export |
| `configs/llama-3.1-8b-cal4x.toml` | ours |  | 6 | 0 | the export configuration of a published checkpoint |
| `configs/llama-3.1-8b.toml` | ours |  | 2 | 0 | the export configuration of a published checkpoint |
| `configs/maxwell-v1-flash.toml` | ours |  | 7 | 0 | Maxwell-V1-Flash export configuration |
| `configs/ming-image-0.2-design.toml` | ours |  | 4 | 1 | Ming-Image-0.2-Design bundle export configuration |
| `configs/minicpm5-15b-a2.5b.toml` | ours |  | 2 | 0 | MiniCPM5-15B-A2.5B BFP8 export configuration |
| `configs/ministral3-14b.toml` | ours |  | 2 | 0 | the export configuration of a published checkpoint |
| `configs/nemotron-3-nano-4b.toml` | ours |  | 3 | 1 | NVIDIA-Nemotron-3-Nano-4B export configuration |
| `configs/qwen25-7b.toml` | ours |  | 1 | 0 | the export configuration of a published checkpoint |
| `configs/qwen3-0.6b.toml` | ours |  | 9 | 0 | the export configuration of a published checkpoint |
| `configs/qwen3-14b.toml` | ours |  | 9 | 0 | the export configuration of a published checkpoint |
| `configs/qwen3-32b.toml` | ours |  | 9 | 0 | the export configuration of a published checkpoint |
| `configs/qwen3-4b.toml` | ours |  | 2 | 0 | the export configuration of a published checkpoint |
| `configs/qwen3-8b.toml` | ours |  | 2 | 0 | the export configuration of a published checkpoint |
| `configs/qwen3-tts-12hz-0.6b-base.toml` | ours |  | 6 | 1 | Qwen3-TTS 0.6B Base export configuration |
| `configs/qwen3-tts-12hz-0.6b-customvoice.toml` | ours |  | 6 | 1 | Qwen3-TTS 0.6B CustomVoice export configuration |
| `configs/qwen3-tts-12hz-1.7b-base.toml` | ours |  | 6 | 1 | Qwen3-TTS 1.7B Base export configuration |
| `configs/qwen3-tts-12hz-1.7b-customvoice.toml` | ours |  | 6 | 1 | Qwen3-TTS 1.7B CustomVoice export configuration |
| `configs/qwen3-tts-12hz-1.7b-voicedesign.toml` | ours |  | 6 | 1 | Qwen3-TTS 1.7B VoiceDesign export configuration |
| `configs/qwen35-0.8b.toml` | ours |  | 10 | 0 | the export configuration of a published checkpoint |
| `configs/qwen35-4b.toml` | ours |  | 3 | 0 | the export configuration of a published checkpoint |
| `configs/qwen35-9b.toml` | ours |  | 3 | 0 | the export configuration of a published checkpoint |
| `configs/qwen38-27b.toml` | ours |  | 2 | 0 | the export configuration of a published checkpoint |
| `configs/qwen4-35b-a3b.toml` | ours |  | 4 | 0 | Qwen4-35B-A3B MoE export configuration |
| `configs/rldx-1.1-ft-gr1.toml` | ours |  | 4 | 1 | RLDX-1.1 GR-1 policy export and decoder calibration configuration |
| `configs/tml-d24-varloop.toml` | ours |  | 4 | 1 | TML-d24-varloop recurrent MoE export configuration |
| `configs/whisper-large-v3-turbo.toml` | ours |  | 61 | 1 | Whisper large-v3-turbo export configuration and pinned calibration clips |
| `configs/whisper-large-v3.toml` | ours |  | 60 | 1 | Whisper large-v3 export configuration and pinned calibration clips |
| `configs/z-image-turbo-prompts/SHA256SUMS` | ours |  | 2 | 0 | Digests of the frozen Z-Image-Turbo prompt sets |
| `configs/z-image-turbo-prompts/calibration.jsonl` | ours |  | 128 | 0 | Original English and Chinese calibration prompts |
| `configs/z-image-turbo-prompts/held_out.jsonl` | ours |  | 64 | 0 | Original English and Chinese held-out prompts |
| `configs/z-image-turbo.toml` | ours |  | 9 | 1 | Z-Image-Turbo BFP8 and mixed export configuration |
| `pyproject.toml` | ours |  | 25 | 0 | package metadata |
| `tensix_bfp/__init__.py` | ours |  | 5 | 1 | package marker |
| `tensix_bfp/answers.json` | ours |  | 47 | 0 | the answer-check items, written for this repository |
| `tensix_bfp/answers.py` | ours |  | 389 | 10 | the answer check (answers.json's items, greedy, against the bf16 model) |
| `tensix_bfp/bfp.py` | ours |  | 69 | 1 | TT-NN's bfloat8_b and bfloat4_b rounding in torch, written from TT-NN's documented format and compared with stock ttnn's own packing (`tests/test_ttnn_pack.py`) |
| `tensix_bfp/chronos3.py` | ours |  | 252 | 7 | Chronos-3 checkpoint export, calibration forward pass and synthetic CC0-1.0 series |
| `tensix_bfp/cohere_transcribe_v2.py` | ours |  | 298 | 7 | Cohere Transcribe 2.0 and 2.0-Nano portable component exporter |
| `tensix_bfp/data.py` | ours |  | 86 | 4 | downloads the calibration and evaluation texts at run time; no text is shipped |
| `tensix_bfp/export.py` | ours |  | 709 | 15 | the exporter, using transformers' public API for LLMs and dispatching Chronos-3 to its exporter |
| `tensix_bfp/flung.py` | ours |  | 146 | 7 | FLUNG-8B denoising-trajectory calibration and BFP export |
| `tensix_bfp/gigachat4.py` | ours |  | 105 | 5 | GigaChat4 BFP checkpoint export and layerwise calibration |
| `tensix_bfp/gptq.py` | ours |  | 95 | 1 | GPTQ (Frantar et al., 2022, arXiv:2210.17323), implemented from the paper |
| `tensix_bfp/gr00t.py` | ours |  | 169 | 5 | GR00T-N1.7/N1.6/N1.5/N1-2B Spectral-Gram CD calibration and BFP export |
| `tensix_bfp/granite_vision.py` | ours |  | 81 | 4 | Granite-Embedding-748M-Vision-R2 text, vision and Q-Former Spectral-Gram CD exporter |
| `tensix_bfp/inkling2.py` | ours |  | 114 | 4 | Inkling-2 / Varloop NVFP4 and BFP upload-grid export |
| `tensix_bfp/kandinsky_sr2.py` | ours |  | 61 | 5 | Kandinsky-ImageSR-2.0 DiT Spectral-Gram CD exporter |
| `tensix_bfp/kl.py` | ours |  | 58 | 2 | mean KL, top-1 and top-5 against the bf16 model; its sequences are cut as llama.cpp's perplexity tool cuts them (the behavior, not its code) |
| `tensix_bfp/lemondecider.py` | ours |  | 73 | 5 | LemonDecider-4B-preview hybrid decision classifier exporter |
| `tensix_bfp/maxwell.py` | ours |  | 123 | 5 | Maxwell MoE data-free exporter and reduced-layer copies |
| `tensix_bfp/ming_image.py` | ours |  | 254 | 9 | Ming-Image-0.2-Design text-to-image bundle exporter |
| `tensix_bfp/minicpm5.py` | ours |  | 153 | 5 | MiniCPM5 MoE export: numbered experts, the gated attention's q_proj and layerwise GPTQ calibration |
| `tensix_bfp/ministral3.py` | ours |  | 39 | 3 | Ministral 3's release to a text-only checkpoint |
| `tensix_bfp/nemotron_h.py` | ours |  | 81 | 4 | NVIDIA-Nemotron-3-Nano-4B (dense Nemotron-H) exporter |
| `tensix_bfp/packed.py` | ours |  | 457 | 8 | packed checkpoints in TT-NN's tile byte layout, written to a written spec of our own design, compared with tt-metal v0.81.1's public packer source and stock ttnn (`tests/test_ttnn_pack.py`); holds the one list of declared tensors (`declared_tensors`) that both check tools use, so it still runs alone |
| `tensix_bfp/qwen3_tts.py` | ours |  | 129 | 6 | Qwen3-TTS talker, code predictor and speech tokenizer export |
| `tensix_bfp/qwen4.py` | ours |  | 367 | 8 | Qwen4 MoE exporter, GPTQ/RTN routing, and INT2-b32 PLE sidecar packing |
| `tensix_bfp/rldx.py` | ours |  | 124 | 3 | RLDX-1.1 GR-1 policy export and packed tile layout |
| `tensix_bfp/speech_calibration.py` | ours |  | 127 | 6 | Qwen3-TTS calibration through the offline qwen-tts reference |
| `tensix_bfp/whisper.py` | ours |  | 106 | 3 | Whisper checkpoint export and audio calibration |
| `tensix_bfp/zimage.py` | ours |  | 300 | 6 | Z-Image-Turbo component exporter using the public checkpoint and Diffusers v0.36.0 layouts |
| `tensix_bfp/zimage_baseline.py` | ours |  | 278 | 5 | Paired Diffusers baselines and the Q4_K_M gate on the frozen Z-Image-Turbo suite |
| `tensix_bfp/zimage_calibration.py` | ours |  | 186 | 10 | Resumable Z-Image-Turbo projection Gram capture |
| `tensix_bfp/zimage_quality.py` | ours |  | 266 | 8 | PyTorch scoring of Z-Image-Turbo quantization against the public BF16 reference |
| `tensix_bfp/zimage_reference.py` | ours |  | 166 | 9 | Pinned public checkpoint, prompt sets and sampling for the Z-Image-Turbo reference |
| `tests/test_bfp.py` | ours |  | 119 | 4 | adds directed edge vectors frozen from TT-NN 0.81.1 (ties, clamp, subnormal flush, zeros, signs), compared by bit pattern so that a zero's sign counts |
| `tests/test_cache_paths.py` | ours |  | 40 | 7 | cache confinement, directory creation, and a new cache file for a changed weight, with a stand-in for ttnn |
| `tests/test_check_tools.py` | ours |  | 232 | 16 | adds the row-order, global-linear and extra-matrix tests |
| `tests/test_cohere_transcribe_v2.py` | ours |  | 134 | 6 | Cohere Transcribe 2.0 / 2.0-Nano portable component exporter tests |
| `tests/test_data.py` | ours |  | 20 | 1 |  |
| `tests/test_declared_sections.py` | ours |  | 164 | 4 | every declared section is packed and run through `packed.verify` and `tools/verify_grid.py`, conflicting formats and qkv_row_order exports are refused |
| `tests/test_export_tiny.py` | ours |  | 899 | 32 |  |
| `tests/test_flung.py` | ours |  | 75 | 4 | FLUNG-8B exporter, grid parity, and config tests |
| `tests/test_gptq.py` | ours |  | 39 | 4 |  |
| `tests/test_gr00t.py` | ours |  | 98 | 5 | GR00T-N1.7-3B exporter, Spectral-Gram CD, and verify_grid tests |
| `tests/test_granite_vision.py` | ours |  | 60 | 6 | Granite-Embedding-748M-Vision-R2 exporter and grid tests |
| `tests/test_head_rounding.py` | ours |  | 114 | 7 | the LM head goes through the routine its format and the options name, on its grid, and unchanged for --method gptq --bfp8 rtn |
| `tests/test_inkling2.py` | ours |  | 61 | 3 | Inkling-2 / Varloop exporter and export.json schema tests |
| `tests/test_kandinsky_sr2.py` | ours |  | 52 | 5 | Kandinsky-ImageSR-2.0 DiT exporter and grid tests |
| `tests/test_lemondecider.py` | ours |  | 56 | 5 | LemonDecider-4B-preview exporter, visual strip, and GDN gate BFP8 tests |
| `tests/test_maxwell_export.py` | ours |  | 101 | 6 | Maxwell MoE exporter grid, manifest and reduction tests |
| `tests/test_ming_image.py` | ours |  | 146 | 4 | Ming-Image-0.2-Design bundle export on a tiny random checkpoint |
| `tests/test_nemotron_h.py` | ours |  | 68 | 6 | dense Nemotron-H exporter tests on a tiny synthetic checkpoint |
| `tests/test_origins.py` | ours |  | 20 | 4 | every tracked file is listed in ORIGINS.md exactly once |
| `tests/test_packed.py` | ours |  | 269 | 16 |  |
| `tests/test_qwen4_export.py` | ours |  | 140 | 7 | Qwen4 MoE exporter, INT2-b32 PLE packing, and grid tests |
| `tests/test_shard_names.py` | ours |  | 141 | 9 | shard names that leave their directory, and cache-style snapshots |
| `tests/test_ttnn_pack.py` | ours |  | 150 | 14 | bfp.py and packed.py against stock ttnn's packer; the checker on global linears, extra matrices, conflicting formats and a cache-style snapshot |
| `tests/test_zimage_baseline.py` | ours |  | 109 | 1 | Host tests for the Z-Image-Turbo baseline scoring |
| `tests/test_zimage_calibration.py` | ours |  | 130 | 3 | Host tests for Z-Image-Turbo Gram capture, scoring and resume checks |
| `tools/pack_tensix.py` | ours |  | 84 | 6 | packs a checkpoint with `ttnn.as_tensor` and checks the round trip; applies a declared `qkv_row_order`; checks every declared section through `packed.py`'s `declared_tensors`; names each cache file by the matrix it packs |
| `tools/row_order.py` | ours |  | 46 | 1 | the `spark-llama` row order of a fused q/k/v projection, written to a written spec of our own design from the public Spark-X2.6-4B config and model code; shared by both check tools |
| `tools/verify_grid.py` | ours |  | 86 | 5 | checks that every quantized matrix is on its grid; applies a declared `qkv_row_order`; checks every declared section through `packed.py`'s `declared_tensors` |

## Method

The counts in 1 and 2 are from a run on 2026-11-25 over the files of this tree (on `d214f19` with this change), against
the version this repository pins, tt-metal v0.81.1. The table's two count columns are from the recount in 4, except
the rows of `README.md` and `CHANGELOG.md`, which are from 5.
The rows of `configs/qwen3-0.6b.toml`, `configs/qwen3-14b.toml`, `configs/qwen3-32b.toml` and
`configs/qwen35-0.8b.toml` were counted on 2026-12-04 the same way against tt-metal v0.81.1.
The Chronos-3 recount in 6 updates the rows it names.

1. **Line comparison.** Every line of 30 or more characters (whitespace-normalized), every line counted and duplicates
   included, of each file in the table was looked up in tt-metal v0.81.1 (its source checkout at tag `v0.81.1`,
   24,522 text files, plus the runtime tree of the `ttnn` 0.81.1 wheel, 6,665) and in
   transformers v5.13.0 (5,909), the GPTQ reference implementation
   [IST-DASLab/gptq](https://github.com/IST-DASLab/gptq) (commit `2d65066`, 41),
   [AutoGPTQ](https://github.com/AutoGPTQ/AutoGPTQ) (commit `9f7d370`, 172) and
   [llama.cpp](https://github.com/ggml-org/llama.cpp) (commit `d3c3e24`, 4,152). Of 3,215 lines
   compared, 131 are found in tt-metal's tree and 8 only in one of the other four trees. The lines found
   are license headers, import lines, calls of public APIs and common idioms.
2. **Tokens.** Each of the 23 `.py`, `.cpp`, `.h` and `.sh` files was compared with every Python, C, C++, CUDA and
   shell file of the same trees as a set of distinct 10-token sequences (comments dropped, and docstrings for Python):
   at most 3.70 % of a file's distinct sequences occur in any one upstream file (the highest is `tests/test_data.py`, closest
   to `tt-metal/models/demos/unet_3d/demo/config.py`; a file of 20 lines compared, so few sequences); 6 files reach 2.5 % or more. Among
   the files of class "ours" with 50 or more lines compared, the highest is 3.37 % (`tools/pack_tensix.py`).
3. **v0.3.0.** The release adds or changes `CHANGELOG.md`, `DEVELOPMENT.md`, `ORIGINS.md`, `README.md`,
   `pyproject.toml`, `tensix_bfp/__init__.py`, `tensix_bfp/export.py`, `tensix_bfp/packed.py`,
   `tests/test_bfp.py`, `tests/test_check_tools.py`, `tests/test_declared_sections.py`,
   `tests/test_head_rounding.py`, `tests/test_origins.py`, `tests/test_packed.py`, `tests/test_shard_names.py`,
   `tests/test_ttnn_pack.py`, `tools/pack_tensix.py`, `tools/row_order.py`, and `tools/verify_grid.py`.
   All 19 files are class "ours". The 2026-11-27 comparison used the same six upstream trees at the same
   versions as in 1. Using the line comparison in 1, 106 of 2,356 lines matched at least one tree, including
   99 in the tt-metal source checkout. The share of each Python file's distinct 10-token sequences (comments and
   docstrings dropped) found in any one upstream Python, C, C++ or shell file was at most 3.4 %
   (`tools/pack_tensix.py`). The `ttnn` 0.81.1 wheel's runtime tree contained 5,489 text files in this run
   (6,665 in the earlier inventory). The tt-metal source and transformers counts differed by 13 and 4 files,
   respectively. The other three counts stayed the same.
4. **v0.4.1.** The release changes `CHANGELOG.md`, `ORIGINS.md`, `pyproject.toml`, `tensix_bfp/__init__.py`,
   `tensix_bfp/bfp.py`, `tensix_bfp/packed.py`, `tests/test_bfp.py`, `tests/test_cache_paths.py`,
   `tests/test_packed.py` and `tools/pack_tensix.py`, all class "ours". On 2026-11-28 both count columns were
   recounted for every row with the line comparison in 1, against tt-metal's source tree at tag `v0.81.1` (24,522
   text files) and the `ttnn` 0.81.1 wheel's runtime tree (5,489). The rows of files changed since their last count,
   by v0.4.0 or by this release, now hold current counts; the other rows came out as before. Of 3,543 lines
   compared, 145 are found in tt-metal's tree. One line this release adds is among them: the new test in
   `tests/test_cache_paths.py` writes the index file with the same line as the test before it. The other four
   trees of 1 and the token comparison of 2 were not run again.
5. **README wording, 2026-12-04.** `README.md`, reworded, and `CHANGELOG.md`, changed since 4, were counted again
   with the line comparison in 1 against the same tt-metal source tree and `ttnn` wheel runtime tree. None of
   their 215 lines compared is found there.
6. **Chronos-3 exports, 2026-12-05.** The five Chronos-3 configs, `tensix_bfp/chronos3.py`,
   `tensix_bfp/export.py`, `tensix_bfp/gptq.py`, `tensix_bfp/packed.py`, `tests/test_export_tiny.py`,
   `README.md` and `CHANGELOG.md` were counted with the line comparison in 1 and the tt-metal v0.81.1 line index.
7. **Whisper exports, 2026-12-06.** The two Whisper configs, `tensix_bfp/whisper.py`, `tensix_bfp/export.py`,
   `tests/test_export_tiny.py`, `README.md` and `CHANGELOG.md` were counted the same way.
8. **Qwen3-TTS exports, 2026-12-06.** The five Qwen3-TTS configs, `tensix_bfp/qwen3_tts.py`,
   `tensix_bfp/speech_calibration.py`, `tensix_bfp/export.py`, `tensix_bfp/packed.py`, `tools/pack_tensix.py`,
   `tools/verify_grid.py`, `tests/test_export_tiny.py`, `README.md` and `CHANGELOG.md` were counted the same way.
9. **RLDX-1.1 GR-1 exports, 2026-12-06.** The RLDX config and exporter, `tensix_bfp/export.py`,
   `tests/test_check_tools.py`, `tests/test_export_tiny.py`, `tools/pack_tensix.py`, `tools/verify_grid.py`
   and `CHANGELOG.md` were counted the same way.
10. **Qwen4 MoE, GR00T-N1.7-3B, FLUNG-8B and Inkling-2 / Varloop exports, 2026-12-07.** The five configs, `tensix_bfp/qwen4.py`, `tensix_bfp/gr00t.py`, `tensix_bfp/flung.py`, `tensix_bfp/inkling2.py`, `tensix_bfp/export.py`, their four test files, `README.md` and `CHANGELOG.md` were counted the same way.
11. **LFM3 exports, 2026-12-10.** The two LFM3 configs (`configs/lfm3-1.7b.toml`, `configs/lfm3-omni-2b-text.toml`),
    `tensix_bfp/export.py`, `tensix_bfp/answers.py`, `tests/test_export_tiny.py`, `README.md`, `CHANGELOG.md` and
    `pyproject.toml` were
    counted again on 2026-12-10 against tt-metal v0.81.1; both columns of their rows are current.
12. **Granite-Embedding-748M-Vision-R2 export, 2026-12-11.** `configs/granite-embedding-748m-vision-r2.toml`,
    `tensix_bfp/granite_vision.py`, `tests/test_granite_vision.py`, `tensix_bfp/export.py`, `README.md` and `CHANGELOG.md`
    were counted again on 2026-12-11 against tt-metal v0.81.1; both columns of their rows are current.
13. **NVIDIA-Nemotron-3-Nano-4B export, 2026-12-11.** `configs/nemotron-3-nano-4b.toml`, `tensix_bfp/nemotron_h.py`,
    `tests/test_nemotron_h.py`, `tensix_bfp/export.py`, `README.md` and `CHANGELOG.md` were counted on 2026-12-11
    against tt-metal v0.81.1; both columns of their rows are current.
14. **Z-Image-Turbo export, 2026-12-11.** `configs/z-image-turbo.toml`, the files in `configs/z-image-turbo-prompts/`,
    the five `tensix_bfp/zimage*.py` modules, `tests/test_zimage_baseline.py`, `tests/test_zimage_calibration.py`,
    `tensix_bfp/export.py`, `tensix_bfp/gptq.py`, `tests/test_export_tiny.py`, `README.md` and `CHANGELOG.md` were counted
    on 2026-12-11 against tt-metal v0.81.1; both columns of their rows are current.
15. **MiniCPM5 MoE export, 2026-12-11.** `configs/minicpm5-15b-a2.5b.toml`, `tensix_bfp/minicpm5.py`,
    `tensix_bfp/export.py`, `tests/test_export_tiny.py`, `README.md` and `CHANGELOG.md` were counted on 2026-12-11
    against tt-metal v0.81.1; both columns of their rows are current.
16. **GigaChat4 export, 2026-12-11.** `configs/gigachat4-37b-a4b.toml`, `tensix_bfp/gigachat4.py`,
    `tensix_bfp/export.py`, `tests/test_export_tiny.py`, `README.md` and `CHANGELOG.md` were counted on 2026-12-11
    against tt-metal v0.81.1; both columns of their rows are current.
17. **GLM-4.6V-Flash text export, 2026-12-11.** `configs/glm46v-flash.toml`, `tensix_bfp/export.py`,
    `tests/test_export_tiny.py`, `README.md` and `CHANGELOG.md` were counted on 2026-12-11 against tt-metal v0.81.1;
    both columns of their rows are current.
18. **Maxwell-V1-Flash export, 2026-12-12.** `configs/maxwell-v1-flash.toml`, `tensix_bfp/maxwell.py`,
    `tests/test_maxwell_export.py`, `tensix_bfp/export.py`, `README.md` and `CHANGELOG.md` were counted on 2026-12-12
    against tt-metal v0.81.1; both columns of their rows are current.
19. **GLM-4.6V-Flash early-layer BFP8, 2026-12-12.** `configs/glm46v-flash.toml`, `README.md` and `CHANGELOG.md`
    were counted again on 2026-12-12 against tt-metal v0.81.1; both columns of their rows are current.
20. **Ming-Image-0.2-Design export, 2026-12-12.** `configs/ming-image-0.2-design.toml`, `tensix_bfp/ming_image.py`,
    `tests/test_ming_image.py`, `tensix_bfp/export.py`, `README.md` and `CHANGELOG.md` were counted on 2026-12-12 against
    tt-metal v0.81.1; both columns of their rows are current.

## Third-party model code and configs

None. The LLM families use transformers' public API at run time. Chronos-3 uses a PyTorch forward pass
for calibration. The configs are written for this repository.
No audio is shipped: the Whisper configs name FLEURS dev clips (CC BY 4.0) by path and SHA-256.
