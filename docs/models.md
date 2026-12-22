<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Supported models and family recipes

All 29 model families and configs shipped under `configs/`.

| Config `family` | Models | Configs |
|---|---|---|
| `qwen3` | Qwen3 dense | `qwen3-0.6b`, `qwen3-4b`, `qwen3-8b`, `qwen3-14b`, `qwen3-32b` |
| `qwen2` | Qwen2.5 (q, k and v biases kept as stored) | `qwen25-7b` |
| `glm4v_text` | GLM-4.6V-Flash text decoder (BFP4 with BFP8 fused gate/up and BFP8 q/k/v, down_proj in layers 0-2; BFP8 control via `--variant all=bfp8,lm_head=bf16`) | `glm46v-flash` |
| `qwen3_5` | Qwen3.5 / Qwen3.8 dense (Gated DeltaNet and gated attention) | `qwen35-0.8b`, `qwen35-4b`, `qwen35-9b`, `qwen38-27b`, `arete-27b` |
| `qwen3_5_moe` | Qwen3.5 / Qwen3.6 MoE (the dense family's mixers, routed experts and a shared expert; stacked or numbered experts, written stacked) | `qwen-agentworld-35b-a3b`, `kat-coder-v2.5-dev` |
| `lfm3` | LFM3-1.7B and LFM3-Omni-2B text decoder (Transformers 5.25.0+) | `lfm3-1.7b`, `lfm3-omni-2b-text` |
| `gemma4` | Gemma 4 E2B, E4B, 31B | `gemma4-e2b`, `gemma4-e2b-qat`, `gemma4-e4b`, `gemma4-31b` |
| `gemma4_unified` | Gemma 4 12B | `gemma4-12b` |
| `ministral3` | Ministral 3 (text model, from a text-only copy) | `ministral3-14b` |
| `llama` | Llama 3.x | `llama-3.1-8b`, `llama-3.1-8b-cal4x` |
| `chronos3` | Chronos-3 (time-series forecasting) | `chronos-3-tiny`, `chronos-3-mini`, `chronos-3-small`, `chronos-3-base`, `chronos-3-large` |
| `whisper` | Whisper (speech recognition) | `whisper-large-v3`, `whisper-large-v3-turbo` |
| `qwen3_tts` | Qwen3-TTS 12 Hz (speech synthesis) | `qwen3-tts-12hz-0.6b-customvoice`, `qwen3-tts-12hz-1.7b-customvoice`, `qwen3-tts-12hz-1.7b-voicedesign`, `qwen3-tts-12hz-0.6b-base`, `qwen3-tts-12hz-1.7b-base` |
| `qwen4_moe` | Qwen4 MoE (mHC, PLE, sigmoid GDN, routed and shared experts) | `qwen4-35b-a3b` |
| `minicpm5_moe` | MiniCPM5 MoE (gated attention; 160 routed experts with correction bias and shared expert; BFP8; BFP4 routed-expert recipe runs on a tiny checkpoint) | `minicpm5-15b-a2.5b` |
| `raon1_mini` | KRAFTON/Raon-1-mini (BFP4 GPTQ for routed gate and up in layers 4 to 20, BFP8 for other projections, BF16 output) | `raon-1-mini`, `raon-1-mini-prior` |
| `gigachat4` | GigaChat4-37B-A4B and base (BFP4 routed experts with BFP8 projections; Noncommercial License 1.0) | `gigachat4-37b-a4b` |
| `maxwell_moe` | Maxwell MoE (mHC, sigmoid routing with expert bias, shared expert; data-free rounding, `[model] layers` for a reduced copy) | `maxwell-v1-flash` |
| `gr00t` | NVIDIA GR00T-N1.7-3B, N1.6-3B, N1.5-3B, and N1-2B (VLA policies) | `gr00t-n17-3b`, `gr00t-n16-3b`, `gr00t-n15-3b`, `gr00t-n1-2b` |
| `rldx` | RLDX-1.1 fine-tuned for GR-1 (robot policy, BFP8 and mixed BFP4) | `rldx-1.1-ft-gr1` |
| `flung` | FLUNG-8B (flow-matching Text-DiT) | `flung-8b` |
| `inkling2_loop` | Inkling-2-Mini and TML-d24-varloop (recurrent MoE) | `inkling-2-mini`, `tml-d24-varloop` |
| `cohere_transcribe_v2` | Cohere Transcribe 2.0 and 2.0-Nano (Conformer ASR + alignment) | `cohere-transcribe-2.0`, `cohere-transcribe-2.0-nano` |
| `kandinsky_sr2` | Kandinsky-ImageSR-2.0 (1-step super-resolution DiT) | `kandinsky-imagesr-2.0` |
| `lemondecider` | LemonDecider-4B-preview (hybrid GDN + bidirectional attention classifier) | `lemondecider-4b` |
| `granite_vision` | Granite-Embedding-748M-Vision-R2 (ModernBERT, SigLIP2 NaFlex, Q-Former) | `granite-embedding-748m-vision-r2` |
| `nemotron_h` | NVIDIA-Nemotron-3-Nano-4B (Mamba-2, attention, ReLU-squared MLP) | `nemotron-3-nano-4b` |
| `z_image_turbo` | Z-Image-Turbo (text-to-image) | `z-image-turbo` |
| `ming_image` | Ming-Image-0.2-Design (Bailing MoE conditioning, Qwen2 connector, DiT, Qwen-Image VAE) | `ming-image-0.2-design` |

## Family-specific export details

### GLM-4.6V-Flash

The `glm4v_text` export contains a text decoder and LM head (`Glm4vTextModel`). Use `tensix-runner run` for generation. To load the decoder in Transformers 5.13.0, remap the tensor prefix:

```python
from transformers.models.glm4v.modeling_glm4v import Glm4vTextModel

model = Glm4vTextModel.from_pretrained(
    export_dir, key_mapping={r"^model\.language_model\.": ""}, local_files_only=True
)
```

### Ministral 3

Ministral 3's BF16 release is a vision-language checkpoint, so strip the vision tower into a text-only copy first:

```sh
python -m tensix_bfp.ministral3 Ministral-3-14B-Instruct-2512-BF16 Ministral-3-14B-text
```

### Chronos-3

Chronos-3 accepts `--variant bfp4` or `--variant bfp8` and generates its own calibration series for BFP4. Pass `--source-revision` with the source Hugging Face commit if download metadata is absent.

### Raon-1-mini

Use a local copy of [KRAFTON/Raon-1-mini](https://huggingface.co/KRAFTON/Raon-1-mini) and fetch the calibration texts first:

```sh
python -m tensix_bfp.data fetch --extra --data texts
python -m tensix_bfp.export --config configs/raon-1-mini-prior.toml --model Raon-1-mini --data texts \
    --out Raon-1-mini-BFP4M --device cuda:0
```

`raon-1-mini-prior` calibrates on six texts (270,336 tokens). For each routed expert it mixes the second moment of its own rows with that of 8,192
random rows of the layer; an expert with n rows weights its own by n / (n + 128). `raon-1-mini` uses four texts (66,560 tokens) and no
prior, and rounds experts with fewer than 128 rows to nearest. The Korean texts come from Wikipedia and change over time, so a new
fetch can give a slightly different export.

### Inkling-2 and Varloop

Use a local copy of the published Inkling-2-Mini checkpoint:

```sh
python -m tensix_bfp.export --config configs/inkling-2-mini.toml --model Inkling-2-Mini \
    --out Inkling-2-Mini-BFP4 --variant bfp4
```

Use `configs/tml-d24-varloop.toml` for TML-d24-varloop-research. The exporter reads NVFP4, MXFP8,
and plain floating-point experts. Dequantization and grid rounding use float32 before the
export stores the rounded weights as BF16. Each block of 16 values takes the shared exponent, its
largest or one lower, that gives the smaller squared error.

Expert matrices are stored as `[expert, in, out]`. The BFP4 `mlp.experts.gate_up` stores up
columns first and gate columns second. The expert down projection, attention linears, and
unembedding use BFP8. The exporter crops the unembedding to `unpadded_vocab_size`, and
the embedding too in the Varloop layout, and drops MTP, vision, and audio tensors.

The export contains `top.safetensors`, one `layers-NN.safetensors` per layer, and `export.json`
with tensor shapes, precisions, and shard checksums.

### Z-Image-Turbo

Use a local copy of [Tongyi-MAI/Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo/tree/f332072aa78be7aecdf3ee76d5c247082da564a6) at revision `f332072a`:

```sh
python -m tensix_bfp.export --config configs/z-image-turbo.toml --model Z-Image-Turbo \
    --out z-image-turbo-bfp8 --device cpu
```

The bundle holds the tokenizer, fixed-shift scheduler, full Qwen3 backbone, diffusion transformer, and BF16 VAE decoder. BFP8 rounds attention and MLP weights to nearest, writes native tile bytes, and defaults to CPU even on CUDA hosts. Before publishing, the exporter checks pinned source digests and records them plus runtime metadata in the root config; reruns with identical inputs clear abandoned staging files and recheck each component's `COMPLETE` marker. Check packed matrices with `tensix-bfp-packed verify` on `text_encoder` and `transformer`.

For the mixed recipe, use Diffusers 0.36.0, Transformers 4.57.1, PyTorch, Accelerate, safetensors, and a local copy of [openai/clip-vit-large-patch14](https://huggingface.co/openai/clip-vit-large-patch14/tree/32bd64288804d66eefd0ccbe215aa642df71cc41) (`CLIP`). Prompts under `configs/z-image-turbo-prompts/` are original captions under Apache-2.0 with digests and seeds pinned in `configs/z-image-turbo.toml`:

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

Calibration captures original BF16 projection inputs across the eight positive noise levels (evaluating Qwen once per caption with learned caption pad rows flowing through refiners and joint blocks) and checkpoints cumulative FP32 Gram triangles per site (restarts resume cleanly with matching inputs; use fresh directories for older pre-receipt artifacts).

The mixed bundle applies activation-order GPTQ to BF16 MLP weights (`0.1x` mean Hessian diagonal, exponent offsets `-1` and `0`) and BFP8 RTN to attention. Put calibration-selected MLP promotions under `[quant.promotions]` before held-out runs. `zimage_quality` checks prompt digests, IDs, seeds, sizes, and steps against the config, scores both candidates against Diffusers BF16 from the same FP32 initial latent, and writes final FP32 latents, `[0, 1]` RGB arrays, and `report.json` (`quantization_passed`, per-size metrics, prompt tails).

Release acceptance scores native runner outputs from the saved FP32 initial latents. On load, the runner uses `runner_load_checks` in the root config to check the two FP32 rotary files against their manifest digests and shapes, checks `qkv_order` before fusing Q/K/V, and checks the DiT's even-then-odd per-head permutation on declared Q/K projections and norm gains (already applied in tile data).

For a CPU dry run (256x256, 4 calibration prompts, 2 held-out prompts, 1 seed each, `quantization_passed: null`), pass `--device cpu` throughout, `--dry-run --checkpoint-every 2` to capture (stores exact BF16 factors with original row boundaries), and `--dry-run` to scoring.

### Whisper and Qwen3-TTS

- Whisper calibrates on FLEURS dev clips (CC BY 4.0) from `tt-metal` v0.81.1's Whisper demo (`--data` pointing at that demo's `dataset` directory; SHA-256 hashes are pinned in the configs). BFP4 uses `--variant all=bfp8,enc_fc1=bfp4,enc_fc2=bfp4,lm_head=bf16,gptq --method exp --bfp8 rtn`; BFP8 uses `--variant all=bfp8,lm_head=bf16`.
- Qwen3-TTS calibrates on the same English texts as the LLMs through `qwen-tts 0.1.1` in its own environment (`TENSIX_SPEECH_ORACLE_PYTHON`), exporting the talker, code predictor, and speech tokenizer together.
