# SPDX-License-Identifier: BSD-3-Clause
"""Check the quantized grouped projections before binding MoonEP experts."""

from .settings import ExpertPrecision


def check_projections(precision: ExpertPrecision, w13, w2):
    """Fused experts bypass module forward, so wrappers cannot be ignored."""
    from torchtitan_ascend.overrides.quantization.hif8 import AscendHIF8GroupedLinear
    from torchtitan_ascend.overrides.quantization.mxfp8.grouped import (
        AscendMXFP8GroupedLinear,
    )
    from torchtitan_ascend.overrides.quantization.w4a8 import W4A8GroupedLinear

    expected_config = {
        "mxfp8": AscendMXFP8GroupedLinear.Config,
        "hifloat8": AscendHIF8GroupedLinear.Config,
        "w4a8": W4A8GroupedLinear.Config,
    }[precision]
    if type(w13) is not expected_config or type(w2) is not expected_config:
        raise ValueError(f"MoonEP requires both w13 and w2 transformed for {precision}")
