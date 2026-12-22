# SPDX-License-Identifier: BSD-3-Clause
"""HIF8 scale policy shared by dense and grouped projections."""

import math
from dataclasses import dataclass
from numbers import Real


@dataclass(frozen=True, kw_only=True, slots=True)
class HIF8Config:
    """Per-tensor scale is amax(abs(tensor)) / dst_type_max.

    Defaults are framework-selected ranges, not the native HIF8 maximum.
    None selects the quantizer's native range.

    Training ranges recommended in torchao-ascend-1201,
    docs/HiFloat8_usage.md (the dst_type_max section).
    """

    input_dst_type_max: float | None = 15.0
    weight_dst_type_max: float | None = 15.0
    grad_dst_type_max: float | None = 224.0

    def __post_init__(self) -> None:
        for name in ("input_dst_type_max", "weight_dst_type_max", "grad_dst_type_max"):
            value = getattr(self, name)
            if value is not None and (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"{name} must be finite and positive or None")


def validate_hif8_config(quantization: object) -> None:
    if not isinstance(quantization, HIF8Config):
        raise ValueError("quantization must be an HIF8Config")
