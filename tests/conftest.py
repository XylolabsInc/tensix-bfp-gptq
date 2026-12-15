# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Test-suite environment guards so TT-NN HAL only opens the selected chip."""

import os


def apply_device_env(env):
    """Map TENSIX_DEVICE_ID to TT_VISIBLE_DEVICES before ttnn initializes UMD HAL."""
    if not env.get("TT_VISIBLE_DEVICES") and env.get("TENSIX_DEVICE_ID"):
        env["TT_VISIBLE_DEVICES"] = env["TENSIX_DEVICE_ID"]


apply_device_env(os.environ)
