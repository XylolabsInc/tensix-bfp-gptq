# Changelog

## Unreleased

### Added

- Raon-1-mini (`raon1_mini`) exports MXFP8 experts to BF16 safetensors on BFP4 and BFP8 grids.
  Loading and scoring use the model's `dequantize` MoE backend.
  `[calib] prior_rows` mixes input statistics from random rows of the layer into every expert's own, so experts that see
  few or no calibration rows get GPTQ too (`configs/raon-1-mini-prior.toml`).
- Qwen3.5 and Qwen3.6 MoE (`qwen3_5_moe`): BFP8 and BFP4 exports with GPTQ
  (`configs/qwen-agentworld-35b-a3b.toml`, `configs/kat-coder-v2.5-dev.toml`). Each routed expert's down projection uses
  the inputs of the tokens sent to it; an expert that no calibration token reached is rounded to nearest. Checkpoints that
  number their experts are written with stacked expert tensors, as transformers stores them. On the first four layers of
  Qwen3.6-35B-A3B the errors match the published BFP4 pack; no full export has run yet.
- `[quant] max_growth` bounds GPTQ: an input channel whose rounded values exceed this factor times the channel's largest
  original weight goes back to plain rounding. Channels that the calibration data hardly uses can otherwise grow by orders of
  magnitude. The two Qwen3.5 MoE configs set it to 2. Other configs keep their output; they now warn beyond a factor of 4.

### Fixed

- GPTQ rounds the weights of an input channel to nearest if the channel was zero in the whole calibration. Earlier versions
  set these weights to zero. Weights exported before keep the zeros until they are exported again.
- GPTQ stops with an error if an input channel loses all its weights, or if a weight is NaN or Inf. `tensix_bfp.export`
  prints how many matrices it checked.
- Earlier versions of the Inkling-2 exporter could not read the published checkpoints.
  The exporter now reads their expert weights and writes the text-only layout.

## 0.5.0 (2026-12-22)

### Added

- `scripts/install.sh` creates `.venv` and installs the package with its test tools; `--ttnn` adds ttnn 0.83.0 and
  `--check` runs the tests.
- Configs for Qwen3-0.6B, Qwen3-14B, Qwen3-32B and Qwen3.5-0.8B.
- Ming-Image-0.2-Design (`ming_image`): BFP8 bundle export (`configs/ming-image-0.2-design.toml`) with the Bailing MoE
  conditioner, Qwen2 connector, DiT and Qwen-Image VAE, for square sides 256, 1024 and 2048. The exporter's `mixed`
  recipe runs on the host only, so the config lists it once a device run passes.
- Maxwell-V1-Flash (`maxwell_moe`): data-free export (`configs/maxwell-v1-flash.toml`) with BFP4 routed experts and BFP8
  dense weights for a 32 GB card, a BFP8 control, and `[model] layers` for reduced-layer copies.
- GLM-4.6V-Flash text decoder (`glm4v_text`): the decoder and LM head without the vision tower
  (`configs/glm46v-flash.toml`: BFP4 with BFP8 fused gate/up, GPTQ, and BFP8 q/k/v and down_proj in layers 0-2), a
  BFP8 control variant, and transformers loading through a key mapping. The three BFP8 layers cut the mean KL to BF16
  from 0.055 to 0.022 and add 112 MB.
- GigaChat4 (`gigachat4`): GigaChat4-37B-A4B and its base, with BFP4 routed experts rounded to nearest and BFP8 for the
  other projections (`configs/gigachat4-37b-a4b.toml`), the export behind the runner's full-model check. An all-BFP8
  control does not fit a 32 GB card, and the GPTQ expert recipe runs only on a tiny checkpoint. The checkpoint is
  under the Noncommercial License 1.0, so its exports are for noncommercial use only.
- MiniCPM5 MoE (`minicpm5_moe`): BFP8 export (`configs/minicpm5-15b-a2.5b.toml`) with numbered experts and the gated
  attention's query split. The exporter's BFP4 routed-expert GPTQ recipe (`all=bfp8,experts=bfp4,gptq`) runs only
  on a tiny checkpoint, so the config lists it once a real export passes the KL and answer checks.
- Z-Image-Turbo (`z_image_turbo`): BFP8 bundle export (`configs/z-image-turbo.toml`) with the tokenizer, scheduler,
  Qwen3 caption encoder, diffusion transformer and BF16 VAE decoder; a mixed recipe with activation-order GPTQ on the MLP
  weights from captured Grams (`tensix_bfp.zimage_calibration`); and scoring against the Diffusers BF16 reference and a
  Q4_K_M baseline (`tensix_bfp.zimage_quality`, `tensix_bfp.zimage_baseline`).
- NVIDIA-Nemotron-3-Nano-4B (`nemotron_h`): BFP8 export rounded to nearest (`configs/nemotron-3-nano-4b.toml`),
  keeping the vocabulary tables, norms and SSM tensors in BF16; routed-expert checkpoints are refused. The exporter's
  `bfp4` variant (Mamba `in_proj` and MLP `up_proj`/`down_proj` in BFP4 with Spectral-Gram CD) runs only on a
  tiny checkpoint, so the config lists it once a real export passes the KL and answer checks.
- granite-embedding-748m-vision-r2 (`granite_vision`): text encoder, SigLIP2 vision tower and Q-Former export
  (`configs/granite-embedding-748m-vision-r2.toml`).
- LFM3-1.7B and the LFM3-Omni-2B text decoder (`lfm3`): BFP8 exports (`configs/lfm3-1.7b.toml`,
  `configs/lfm3-omni-2b-text.toml`) with Omni text-only tensor filtering, the attention gate name alias, Liquid's partial
  RoPE mapped to the proportional rotary type, and a Transformers 5.25.0 minimum for LFM3 export, KL and answer checks. A
  BFP4 recipe follows once a real export passes those checks.
- Cohere Transcribe 2.0 and 2.0-Nano (`cohere_transcribe_v2`) portable component exporter and configs
  (`configs/cohere-transcribe-2.0.toml`, `configs/cohere-transcribe-2.0-nano.toml`) keeping x8 subsampling
  matrices in native BF16 while packing encoder/decoder weights onto exact BFP8 / FF4 grids, folding BatchNorm
  and Macaron residual scales, permuting Q/K for pairwise RoPE, and emitting static frame-bucket constants and
  optional CTC / word-boundary alignment heads.
- GR00T-N1.6-3B, GR00T-N1.5-3B, and GR00T-N1-2B (`gr00t`) Spectral-Gram CD configs (`configs/gr00t-n16-3b.toml`,
  `configs/gr00t-n15-3b.toml`, `configs/gr00t-n1-2b.toml`) alongside GR00T-N1.7-3B (`configs/gr00t-n17-3b.toml`).
- Kandinsky-ImageSR-2.0 (`kandinsky_sr2`) DiT Spectral-Gram CD exporter and `configs/kandinsky-imagesr-2.0.toml`.
- LemonDecider-4B-preview (`lemondecider`) exporter and `configs/lemondecider-4b.toml` stripping unused
  `backbone.visual.*` tensors, keeping `readout.weight` and norms in native BF16/FP32, and preserving GDN
  `in_proj_a`/`in_proj_b` in BFP8 for the `bfp4` variant.
- Qwen4 MoE (`qwen4_moe`) exporter and `configs/qwen4-35b-a3b.toml` with routed/shared expert quantization,
  `--ple-format` (`bfp4`, `int2_b32_sym`, `bf16`), and INT2-b32 symmetric PLE sidecar packing.
- FLUNG-8B (`flung`) exporter and `configs/flung-8b.toml` using denoising-trajectory Hessian calibration and
  block-16 shared-exponent search with Jacobi coordinate descent, including the `p2_pareto` hybrid precision
  variant (BFP8 attention, modulation, conditioning, and sensitive-layer MLPs `{0, 1, 4, 31, 32, 33}` with
  BFP4 MLPs on the remaining layers).
- Inkling-2 / Varloop (`inkling2_loop`) exporter and configs (`configs/inkling-2-mini.toml`,
  `configs/tml-d24-varloop.toml`) writing `export.json` upload-grid layouts.
- Chronos-3 exports for tiny, mini, small, base and large. BFP4 uses synthetic CC0-1.0 calibration
  series. The small BFP4 recipe uses BFP8 for the final encoder block's projections and the
  quantile head.
- Whisper large-v3 and large-v3-turbo exports. BFP4 rounds the encoder MLPs to BFP4 with GPTQ on
  hash-pinned FLEURS dev clips (CC BY 4.0) and the other matrices to BFP8; the LM head stays bf16.
- Qwen3-TTS 12 Hz exports (0.6B and 1.7B CustomVoice, 1.7B VoiceDesign, 0.6B and 1.7B Base) in BFP4 and BFP8, with
  the talker, code predictor and speech tokenizer; `pack_tensix.py` and `verify_grid.py` read their two indices.
- RLDX-1.1 GR-1 policy exports in BFP8 and mixed BFP4, with calibrated decoder tiles for BFP4; the packing and grid
  check tools read the policy tile records.

### Changed

- The `ttnn` extra pins ttnn 0.83.0, and the README's simulator steps use tt-metal v0.83.0 and SFPI 7.96.0.
- The `test` extra also installs ruff 0.17.8.

### Fixed

- Fixed `Lfm3RotaryEmbedding` `device` constructor compatibility in `tensix_bfp/export.py`, guarded optional
  `accelerate` handling in `tensix_bfp/answers.py`, and converted `tests/test_ttnn_pack.py` pack checks to run
  in-process to avoid UMD subprocess lock deadlocks when a device is open.
- `tools/verify_grid.py` and `tools/pack_tensix.py` copied without `packed.py` and `row_order.py` name the
  files they need instead of stopping with a `ModuleNotFoundError`.
- `answers` refuses a verdict when the main reference run lacks a selected item.
- An RTN export fails on a missing expected projection, and `--no-tf32` turns TF32 off in a reused interpreter.
- `bfp_search` flushes a forced candidate whose shared exponent field is zero, as the packer does.
- `kl` keeps reference log-probabilities in float32, spooled to temporary files so host memory
  stays at two sequences. KL and top-5 overlap can differ slightly from earlier releases.
  Identical models report KL 0. `ref_logprobs` now requires a `cache_dir` and returns a one-shot
  iterator.
- `packed.verify` checks each tensor record separately, and reports a malformed shape field or a record with zero experts
  instead of raising.

## 0.4.1 (2026-11-28)

### Fixed

- `tools/pack_tensix.py --cache-dir` names each TT-NN cache file by the tensor, its format,
  dtype, shape and bytes as packed. It used the tensor name alone, and `ttnn.as_tensor` loads an
  existing file, so a rerun with the same cache directory after a weight or the `qkv_row_order`
  changed round-tripped the old data. Cache files written by 0.4.0 are not reused.
- `pack` and `unpack` of `tensix_bfp/packed.py` give the output directory the destination's
  mode. It was left 0700, the mode of the staging directory, so other users could not read it.
- `bfp()` returns +0.0 for a value that rounds to zero, as tt-metal's packer stores it; a
  negative input gave -0.0. Values do not change, nor do the tile bytes of a packed checkpoint;
  a bf16 export can differ from one made with 0.4.0 in the sign bit of such zeros.
- `tensix_bfp/packed.py` refuses a `tensix_pack.json` tensor record that is not an object with
  a `TypeError` naming the tensor, which `verify` reports as a problem. `verify` raised an
  `AttributeError`.

## 0.4.0 (2026-11-28)

### Changed

- GPTQ exports using a configured `rms_norm_eps` other than the previous helper default can
  produce different packed values from v0.3.0 with the same arguments. Tied quantized-head
  exports also change the embedding values and emitted tensor keys. These corrected exports
  are not bit-for-bit reproducible from v0.3.0; there is no legacy export option. Existing
  v0.3.0 packed files remain readable.
- Chat evaluation now uses contiguous response chunks, so evaluation inputs and results change.
- TT-NN cache filenames now use hashes; caches under the old names are not reused.

## 0.3.0 (2026-11-27)

### Added

- `tests/test_bfp.py`: directed edge vectors for `bfp()` in both formats (ties, the clamp at the top
  code, subnormal inputs flushed to zero, zero blocks, one non-zero value, both signs), with
  expected values frozen from stock TT-NN 0.81.1 and compared with ttnn again when it is installed.
- `tools/verify_grid.py` and `tools/pack_tensix.py` apply a declared `qkv_row_order` to fused q/k/v
  projections before checking or packing. Both tools now check the quantized matrices listed under
  `global_linears` and `extra` in `quant4.json`.

### Fixed

- A `bf16` LM head is stored without BFP rounding. A `bfloat4_b` head follows `--method` when GPTQ
  is enabled, and a `bfloat8_b` head follows `--bfp8`. In v0.2.0 and earlier, quantized heads used
  plain GPTQ for `bfloat4_b` with GPTQ enabled and round to nearest otherwise, so the `rounding.*`
  record could misdescribe the head. A `bf16` head matches the earlier export with any rounding
  options. A `bfloat4_b` head matches with `--method gptq` or with GPTQ disabled, and a `bfloat8_b`
  head matches with `--bfp8 rtn` or with `--bfp8 gptq` and GPTQ disabled. The other settings
  round the head differently and can change its weights, so reevaluate accuracy if they change.
- Shard names of `model.safetensors.index.json` are inspected when the index is read: a name that
  is not a plain `.safetensors` file name (a path separator, `..`, an absolute path) is refused
  with a `ValueError` naming it, by `packed.py`, `tools/pack_tensix.py` and `tools/verify_grid.py`.
  `unpack` and `pack` also refuse a symbolic-link output directory or output shard path, and
  write nothing before every name has passed. A cache-style snapshot (shard files that are links
  to `../../blobs/<hash>`) still reads, also through `tools/pack_tensix.py`.
- `packed.pack`, `tools/pack_tensix.py` and `tools/verify_grid.py` take their tensors from one
  list, `declared_tensors` in `tensix_bfp/packed.py`: layer projections, the LM head,
  `global_linears` and `extra`.
  `pack` now packs the global linears and extras, a tensor declared with two different formats is
  an error, and a format that is neither `bfp4`, `bfp8` nor `bf16` is an error. `packed.pack` refuses an
  export with a `qkv_row_order`, and `tools/row_order.py` checks the fused row count without
  `assert`. `packed.py` still works copied on its own.

## 0.2.0 (2026-11-18)

### Added

- `tensix_bfp/packed.py`: packed checkpoints, format `tensix-bfp-tiles` version 1. A packed
  checkpoint stores each BFP4 or BFP8 matrix as the tile bytes TT-NN keeps for it, 4.5 or 8.5 bits
  a weight, and lists those matrices in `tensix_pack.json`. Decoding gives the bf16 export bit for
  bit, except that a `-0.0` loads as `+0.0`. The commands are `verify`, `unpack` and `pack`, and
  `load_bf16` and `iter_bf16` load a packed checkpoint in Python. It needs only torch and
  safetensors and also works copied on its own, as the Hugging Face model repos ship it. The
  console script is `tensix-bfp-packed`.
- `tests/test_packed.py`, and a check in `tests/test_ttnn_pack.py` that the packed bytes are the
  ones TT-NN writes to its weight cache.
- `DEVELOPMENT.md`, how the repository is developed and how a release is reviewed before it is
  published.

### Changed

- `pyproject.toml` names ruff's lint rules (`E4`, `E7`, `E9`, `F`, `I`), so that a newer ruff's
  defaults do not change them.

The exports are unchanged: every option and default writes what 0.1.0 wrote.

## 0.1.0 (2026-11-16)

The first release: BFP4 and BFP8 rounding bit for bit with tt-metal's host packer, GPTQ with the
per-block exponent search, the layer-by-layer export and its variants, the KL and answer checks,
and the export checks `tools/verify_grid.py` and `tools/pack_tensix.py`.
