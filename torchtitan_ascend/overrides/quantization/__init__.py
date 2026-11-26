# SPDX-License-Identifier: Apache-2.0
"""Opt-in config transforms for Ascend quantized computation."""

from .w4a8 import W4A8GroupedLinear, W4A8QATTransform

__all__ = ["W4A8GroupedLinear", "W4A8QATTransform"]
