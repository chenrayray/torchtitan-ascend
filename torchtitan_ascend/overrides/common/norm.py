# SPDX-License-Identifier: BSD-3-Clause
"""AscendC RMSNorm, gated RMSNorm, and fused residual-add RMSNorm."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torchtitan.config import derive, override
from torchtitan.models.common.nn_modules import RMSNorm
from torchtitan.models.common.norm import GatedRMSNorm

from torchtitan_ascend.models.common.norm import AddRMSNorm

__all__ = [
    "AddRMSNorm",
    "AscendAddRMSNorm",
    "AscendRMSNorm",
    "AscendGatedRMSNorm",
    "rmsnorm_forward",
    "npu_add_rmsnorm",
    "npu_rmsnorm",
    "npu_gated_rmsnorm",
]


def rmsnorm_forward(x, weight, eps):
    """Keep the original parameter, epsilon, and output shape."""
    import torch_npu

    # CANN requires FP32 gamma when the input is FP32.
    if x.dtype == torch.float32:
        weight = weight.float()
    epsilon = eps if eps is not None else torch.finfo(x.dtype).eps
    return torch_npu.npu_rms_norm(x, weight, epsilon=epsilon)[0]


class AscendRMSNorm(RMSNorm):
    weight: torch.Tensor | None
    eps: float | None
    normalized_shape: tuple[int, ...]

    @dataclass(kw_only=True, slots=True)
    class Config(RMSNorm.Config):
        pass

    def forward(self, input):
        weight = self.weight
        if weight is None:
            normalized_shape = self.normalized_shape
            if tuple(input.shape[-len(normalized_shape) :]) != normalized_shape:
                raise ValueError(
                    f"Expected trailing dimensions {normalized_shape}, "
                    f"got input shape {tuple(input.shape)}"
                )
            weight = torch.ones(
                normalized_shape, dtype=input.dtype, device=input.device
            )
        return rmsnorm_forward(input, weight, self.eps)


@override(target=RMSNorm.Config, exact=True, description="Ascend C RMSNorm")
def npu_rmsnorm(config):
    return derive(config, AscendRMSNorm.Config)


class AscendGatedRMSNorm(GatedRMSNorm):
    weight: torch.Tensor | None
    eps: float | None
    activation_fn: Callable[[torch.Tensor], torch.Tensor]

    @dataclass(kw_only=True, slots=True)
    class Config(GatedRMSNorm.Config):
        pass

    def forward(self, input: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        normalized = rmsnorm_forward(input.float(), self.weight, self.eps)
        return (normalized * self.activation_fn(gate.float())).to(input.dtype)


@override(target=GatedRMSNorm.Config, exact=True, description="Ascend C gated RMSNorm")
def npu_gated_rmsnorm(config: GatedRMSNorm.Config) -> AscendGatedRMSNorm.Config:
    return derive(config, AscendGatedRMSNorm.Config)


class _AddRMSNorm(torch.autograd.Function):
    """CANN fused residual-add RMSNorm with unrounded FP32 residual-sum grads."""

    @staticmethod
    def forward(
        ctx,
        x_TD: torch.Tensor,
        residual_TD: torch.Tensor,
        weight_D: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        import torch_npu

        output_TD, rstd_T1, summed_TD = torch_npu.npu_add_rms_norm(
            x_TD, residual_TD, weight_D, eps
        )
        ctx.save_for_backward(x_TD, residual_TD, weight_D, rstd_T1)
        ctx.set_materialize_grads(False)
        return output_TD, summed_TD

    @staticmethod
    def backward(ctx, grad_output_TD, grad_sum_TD):
        x_TD, residual_TD, weight_D, rstd_T1 = ctx.saved_tensors
        grad_TD = grad_sum_TD
        grad_weight_D = None
        if grad_output_TD is not None:
            # The kernel normalizes the FP32 sum before rounding the residual output.
            unit_TD = (x_TD.float() + residual_TD.float()) * rstd_T1
            weighted_TD = grad_output_TD.float() * weight_D.float()
            grad_TD = (
                weighted_TD - unit_TD * (weighted_TD * unit_TD).mean(-1, keepdim=True)
            ) * rstd_T1
            if grad_sum_TD is not None:
                grad_TD = grad_TD + grad_sum_TD.float()
            grad_weight_D = (
                (grad_output_TD.float() * unit_TD)
                .sum_to_size(weight_D.shape)
                .to(weight_D.dtype)
            )
        return (
            grad_TD.to(x_TD.dtype),
            grad_TD.to(residual_TD.dtype),
            grad_weight_D,
            None,
        )


class AscendAddRMSNorm(AddRMSNorm):
    """Fused AscendC residual-add RMSNorm override."""

    @dataclass(kw_only=True, slots=True)
    class Config(AddRMSNorm.Config):
        pass

    def forward(
        self,
        input: torch.Tensor,
        residual: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        flat_TD = input.reshape(-1, input.size(-1)).contiguous()
        output_TD, summed_TD = _AddRMSNorm.apply(
            flat_TD, residual.reshape_as(flat_TD).contiguous(), self.weight, self.eps
        )
        return output_TD.view_as(input), summed_TD.view_as(input)


@override(
    target=AddRMSNorm.Config,
    exact=True,
    description="Ascend C fused residual-add RMSNorm",
)
def npu_add_rmsnorm(config: AddRMSNorm.Config) -> AscendAddRMSNorm.Config:
    return derive(config, AscendAddRMSNorm.Config)
