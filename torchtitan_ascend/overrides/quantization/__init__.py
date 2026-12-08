# SPDX-License-Identifier: Apache-2.0
"""Opt-in config transforms for Ascend quantized computation."""

from .mxfp8 import MXFP8Transform
from .w4a8 import W4A8GroupedLinear, W4A8QATTransform

__all__ = ["MXFP8Transform", "W4A8GroupedLinear", "W4A8QATTransform"]
