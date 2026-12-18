# SPDX-License-Identifier: BSD-3-Clause
"""Local Ascend HIF8 projection with native TorchTitan parameter handling."""

from dataclasses import dataclass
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

from . import backend
from .config import HIF8Config


class AscendHIF8Linear(Linear):
    @dataclass(kw_only=True, slots=True)
    class Config(Linear.Config):
        inplace_wgrad_accum: bool = False
        quantization: HIF8Config = HIF8Config()

        def __post_init__(self) -> None:
            config = cast(Linear.Config, self)
            if min(config.num_linears, config.in_features, config.out_features) <= 0:
                raise ValueError("HIF8 linear requires positive dimensions")
            reject_inplace_wgrad_accum(
                config, "TorchAO-Ascend HIF8 returns a new WGRAD"
            )

    def __init__(self, config: Config):
        require_device("Ascend950", feature="HIF8 linear")
        super().__init__(config)
        linear, _, config_cls, _ = backend._load_hif8_backend()
        self._hif8_linear = linear
        self._quant_config = config_cls(
            input_dst_type_max=config.quantization.input_dst_type_max,
            weight_dst_type_max=config.quantization.weight_dst_type_max,
            grad_dst_type_max=config.quantization.grad_dst_type_max,
            compute_dtype=torch.bfloat16,
        )

    def _linear(
        self, input: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None
    ) -> torch.Tensor:
        # HIF8 kernels cannot participate in global DTensor shard propagation.
        with spmd.no_typecheck():
            weight_OI, bias_O = Linear._flatten_weight_and_bias(weight, bias)
            output = self._hif8_linear(
                input, weight_OI, bias_O, config=self._quant_config
            ).to(input.dtype)
        if spmd.is_type_checking():
            stack = "_" if weight.dim() == 3 else ""
            output_type = spmd.rules.einsum(
                f"...k,{stack}nk->...n", input, weight, linear_in=(0, 1)
            )
            if bias is not None:
                output_type = spmd.rules.einsum(
                    f"...n,{stack}n->...n", output_type, bias, linear_in=((0, 1),)
                )
            spmd.rules.output(output, output_type)
        return output


def hif8_linear_config(
    config: Linear.Config, *, quantization: HIF8Config = HIF8Config()
) -> AscendHIF8Linear.Config:
    owner = config._owner
    if owner not in (Linear, ColumnParallelLinear, RowParallelLinear):
        raise ValueError(f"HIF8 cannot convert {type(config).__qualname__}")
    quantized = get_quantized_linear(AscendHIF8Linear, owner)
    return derive(
        config, quantized.Config, inplace_wgrad_accum=False, quantization=quantization
    )
