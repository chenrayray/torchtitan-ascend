# SPDX-License-Identifier: BSD-3-Clause
"""Use Ascend device and quantization information for MFU reporting."""

import logging
import math
from functools import wraps

from torchtitan_ascend.device import get_cube_core_num
from torchtitan_ascend.patches import patch

logger = logging.getLogger(__name__)

# CANN 9.2.1 platform_config: Cube cores * nominal clock * 2 * 16**3.
_ASCEND_910B_BF16_PEAK_FLOPS = {
    "910B1": 363.7248e12,
    "910B2": 353.8944e12,
    "910B2C": 353.8944e12,
    "910B3": 294.912e12,
    "910B4": 245.76e12,
    "910B4-1": 245.76e12,
}
_ASCEND_950_BF16_PEAK_FLOPS = {
    "Ascend950PR": {32: 432e12, 28: 378e12},
    "Ascend950DT": {36: 486e12, 32: 432e12, 28: 378e12},
}


@patch(target="torchtitan.tools.utils:get_peak_flops", kind="wrap")
def apply(original):
    @wraps(original)
    def get_peak_flops(device_name: str) -> float:
        soc = device_name.removeprefix("Ascend")
        if soc.startswith("910B"):
            peak_flops = _ASCEND_910B_BF16_PEAK_FLOPS.get(soc)
            if peak_flops is not None:
                return peak_flops
            logger.warning(
                "BF16 peak FLOPS unavailable for %s; MFU will be reported as N/A",
                device_name,
            )
            return math.nan
        if "Ascend910_93" in device_name:
            return 354e12
        for name, peak_flops_by_core_num in _ASCEND_950_BF16_PEAK_FLOPS.items():
            if name in device_name:
                cube_core_num = get_cube_core_num()
                if cube_core_num not in peak_flops_by_core_num:
                    logger.warning(
                        "BF16 peak FLOPS unavailable for %s with %s Cube cores; "
                        "MFU will be reported as N/A",
                        device_name,
                        cube_core_num,
                    )
                    return math.nan
                return peak_flops_by_core_num[cube_core_num]
        return original(device_name)

    return get_peak_flops


@patch(
    target="torchtitan.observability.metrics:compute_training_performance_metrics",
    deferred=True,
)
def omit_unavailable_mfu(original):
    @wraps(original)
    def compute(*, gpu_peak_flops, has_quantization, **kwargs):
        return original(
            gpu_peak_flops=gpu_peak_flops,
            has_quantization=has_quantization or math.isnan(gpu_peak_flops),
            **kwargs,
        )

    return compute


@patch(target="torchtitan.quantization.utils:has_quantization", deferred=True)
def detect_ascend_quantization(original):
    @wraps(original)
    def has_quantization(model_config) -> bool:
        if original(model_config):
            return True

        from torchtitan.models.base.module import Module

        from torchtitan_ascend.overrides.quantization import W4A8GroupedLinear
        from torchtitan_ascend.overrides.quantization.hif8 import (
            AscendHIF8GroupedLinear,
            AscendHIF8Linear,
        )

        from torchtitan_ascend.overrides.quantization.mxfp8.grouped import (
            AscendMXFP8GroupedLinear,
        )
        from torchtitan_ascend.overrides.quantization.mxfp8.linear import (
            AscendMXFP8Linear,
        )

        quantized_configs = (
            AscendMXFP8Linear.Config,
            AscendMXFP8GroupedLinear.Config,
            AscendHIF8Linear.Config,
            AscendHIF8GroupedLinear.Config,
            W4A8GroupedLinear.Config,
        )
        return any(
            isinstance(config, quantized_configs)
            for _, config, _, _ in model_config.traverse(Module.Config, recurse=True)
        )

    return has_quantization


@patch(
    target="torchtitan.training_engine:has_quantization", kind="replace", deferred=True
)
def bind_quantization_check(_original):
    # The engine can already hold the original function when setup() is called.
    from torchtitan.quantization.utils import has_quantization

    return has_quantization
