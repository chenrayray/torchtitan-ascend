# SPDX-License-Identifier: BSD-3-Clause
"""TileKernels RMSNorm on Ascend. T = local rows, D = normalized width."""

from dataclasses import dataclass
from importlib import import_module

import torch
from torch.distributed.tensor import DTensor
from torchtitan.config import derive, override
from torchtitan.models.common.nn_modules import RMSNorm

from torchtitan_ascend.device import require_device
from torchtitan_ascend.overrides.common.norm import AscendRMSNorm


class _TileRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight_D, eps):
        from tile_kernels.quant.norm_forward_kernel import norm_forward

        x_TD = x.reshape(-1, x.size(-1))
        if x_TD.stride(-1) != 1 or x_TD.stride(0) % 16 != 0:
            x_TD = x_TD.clone(memory_format=torch.contiguous_format)
        y_TD, rstd_T, norm_input_TD = norm_forward(x_TD, weight_D, eps, with_rstd=True)
        ctx.save_for_backward(norm_input_TD, weight_D, rstd_T)
        return y_TD.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        from tile_kernels.quant.norm_backward_kernel import norm_backward

        x_TD, weight_D, rstd_T = ctx.saved_tensors
        dx_TD, dw_D = norm_backward(
            grad.contiguous().view_as(x_TD), x_TD, weight_D, rstd_T
        )
        return dx_TD.view_as(grad), dw_D, None


class TileRMSNorm(AscendRMSNorm):
    @dataclass(kw_only=True, slots=True)
    class Config(AscendRMSNorm.Config):
        pass

    def __init__(self, config: Config) -> None:
        width = config.normalized_shape
        if not isinstance(width, int) or width <= 0 or width % 128 != 0:
            raise ValueError(
                f"TileKernels RMSNorm requires a positive normalized width divisible by 128, got {width!r}."
            )
        super().__init__(config)
        require_device("Ascend950", feature="TileKernels RMSNorm")
        import_module("tile_kernels")

    def forward(self, input):
        weight = self.weight
        supported_dtypes = (torch.bfloat16, torch.float32)
        if isinstance(input, DTensor) or input.device.type != "npu":
            raise ValueError("TileKernels RMSNorm requires a local NPU input tensor.")
        if input.shape[-1:] != self.normalized_shape:
            raise ValueError(
                f"Expected trailing dimension {self.normalized_shape}, got {tuple(input.shape)}."
            )
        if input.dtype not in supported_dtypes:
            raise ValueError(
                f"TileKernels RMSNorm requires BF16 or FP32 input, got {input.dtype}."
            )
        if input.dtype == torch.bfloat16 and input.size(-1) > 32768:
            raise ValueError("TileKernels RMSNorm requires BF16 width at most 32768.")
        if weight is not None and (
            isinstance(weight, DTensor)
            or input.device != weight.device
            or weight.dtype not in supported_dtypes
            or not weight.is_contiguous()
        ):
            raise ValueError(
                "TileKernels RMSNorm requires contiguous local BF16 or FP32 weight "
                "on the same NPU as the input."
            )
        eps = torch.finfo(input.dtype).eps if self.eps is None else self.eps
        return _TileRMSNorm.apply(input, weight, eps)


@override(target=RMSNorm.Config, exact=True, description="Ascend TileKernels RMSNorm")
def npu_rmsnorm(config: RMSNorm.Config) -> TileRMSNorm.Config:
    return derive(config, TileRMSNorm.Config)
