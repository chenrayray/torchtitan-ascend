# SPDX-License-Identifier: BSD-3-Clause
"""Local Ascend MXFP8 projection with native TorchTitan parameter handling."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from typing import cast

import spmd_types as spmd
import torch
from torchtitan.config import derive
from torchtitan.models.common.linear import (
    ColumnParallelLinear,
    Linear,
    RowParallelLinear,
)
from torchtitan.models.common.linear.inplace_wgrad_accum import (
    reject_inplace_wgrad_accum,
)
from torchtitan.quantization.utils import get_quantized_linear

from torchtitan_ascend.device import require_device
from torchtitan_ascend.overrides.quantization.mxfp8 import (
    MXFP8_BLOCK_SIZE,
    MXFP8_FORMAT,
)


@cache
def _load_mxfp8_mm() -> Callable[..., torch.Tensor]:
    import torchao_ascend  # noqa: F401 - activates the NPU mx_mm implementation
    from torchao.prototype.moe_training.mxfp8_linear import mx_mm
    from torchao.prototype.mx_formats.config import ScaleCalculationMode
    from torchao.quantization.quantize_.common import KernelPreference
    from torchao_ascend.features.training.mxfp8 import MXFP8LinearConfig

    spmd.register_local_autograd_function(mx_mm)
    config = MXFP8LinearConfig(
        quant_format=MXFP8_FORMAT,
        block_size=MXFP8_BLOCK_SIZE,
        enable_fsdp_low_precision_all_gather=False,
    )

    def linear(input: torch.Tensor, *, weight: torch.Tensor) -> torch.Tensor:
        # Match the TorchAO-Ascend MXFP8LinearConfig jit_quant handler. The
        # plugin has no functional wrapper that takes an explicit weight.
        return mx_mm.apply(
            input,
            weight,
            config.get_key_dtype("inputs"),
            config.get_key_dtype("weight"),
            config.get_key_dtype("grads"),
            config.block_size,
            KernelPreference.AUTO,
            None,
            None,
            ScaleCalculationMode.FLOOR,
            False,
            None,
            config.quant_mode,
        )

    return linear


class AscendMXFP8Linear(Linear):
    @dataclass(kw_only=True, slots=True)
    class Config(Linear.Config):
        inplace_wgrad_accum: bool = False

        def __post_init__(self) -> None:
            config = cast(Linear.Config, self)
            if (
                min(config.num_linears, config.in_features, config.out_features) <= 0
                or config.in_features % MXFP8_BLOCK_SIZE
                or config.out_features % MXFP8_BLOCK_SIZE
            ):
                raise ValueError(
                    "MXFP8 requires positive dimensions and I/O aligned to 32"
                )
            reject_inplace_wgrad_accum(
                config, "TorchAO-Ascend MXFP8 returns a new WGRAD"
            )

    def __init__(self, config: Config):
        require_device("Ascend950", feature="MXFP8 linear")
        super().__init__(config)
        self._mxfp8_mm = _load_mxfp8_mm()

    def _linear(
        self,
        input: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
    ) -> torch.Tensor:
        # Each stacked projection's local width must end on an MX block
        # boundary before pack/unpack across the stacked output dimension.
        if weight.shape[-1] % MXFP8_BLOCK_SIZE or weight.shape[-2] % MXFP8_BLOCK_SIZE:
            raise ValueError("MXFP8 requires local I/O dimensions aligned to 32")
        flat_weight, flat_bias = Linear._flatten_weight_and_bias(weight, bias)
        output = self._mxfp8_mm(input, weight=flat_weight)
        return output if flat_bias is None else output + flat_bias


def mxfp8_linear_config(config: Linear.Config) -> AscendMXFP8Linear.Config:
    """Replace local compute while preserving any native TP forward."""
    owner = config._owner
    if owner not in (Linear, ColumnParallelLinear, RowParallelLinear):
        raise ValueError(f"MXFP8 cannot convert {type(config).__qualname__}")
    quantized = get_quantized_linear(AscendMXFP8Linear, owner)
    return derive(config, quantized.Config, inplace_wgrad_accum=False)
