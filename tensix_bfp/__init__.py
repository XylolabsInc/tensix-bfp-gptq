# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""BFP4 and BFP8 (TT-NN bfloat4_b and bfloat8_b) weight rounding with GPTQ, for Tenstorrent Tensix
NPUs (Wormhole, Blackhole).

Modules: bfp (the block floating point grids), gptq (GPTQ onto them), export (the checkpoint
export), data (the calibration and evaluation texts), kl (KL divergence against the bf16 model),
answers (the answer check), ministral3 (Ministral 3's text-only copy), packed (packed checkpoints:
TT-NN tile bytes).
"""

__version__ = "0.4.1"
