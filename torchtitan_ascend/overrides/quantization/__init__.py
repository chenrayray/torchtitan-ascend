# SPDX-License-Identifier: BSD-3-Clause
"""Opt-in config transforms for Ascend quantized computation."""

from .hif8 import HIF8Config, HIF8Transform
from .mxfp8 import MXFP8Transform
from .w4a8 import W4A8GroupedLinear, W4A8QATTransform

__all__ = [
    "HIF8Config",
    "HIF8Transform",
    "MXFP8Transform",
    "W4A8GroupedLinear",
    "W4A8QATTransform",
]
