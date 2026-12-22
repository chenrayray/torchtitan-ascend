# SPDX-License-Identifier: BSD-3-Clause
"""Opt-in config transforms for Ascend quantized computation."""

from .hif8 import HIF8Config, HIF8GroupedLinearTransform, HIF8LinearTransform
from .mxfp8 import MXFP8GroupedLinearTransform, MXFP8LinearTransform
from .w4a8 import W4A8GroupedLinear, W4A8QATTransform

__all__ = [
    "HIF8Config",
    "HIF8GroupedLinearTransform",
    "HIF8LinearTransform",
    "MXFP8GroupedLinearTransform",
    "MXFP8LinearTransform",
    "W4A8GroupedLinear",
    "W4A8QATTransform",
]
