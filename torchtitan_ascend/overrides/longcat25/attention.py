# SPDX-License-Identifier: BSD-3-Clause
"""Ascend 950 sparse flash attention and FRACTAL_NZ KV projection for LongCat-2.5."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torchtitan.config import derive, override
from torchtitan.models.common.linear import Linear
from torchtitan.models.common.nn_modules import RMSNorm

from torchtitan_ascend.device import require_device
from torchtitan_ascend.models.longcat25.attention import LongCatAttention
from torchtitan_ascend.overrides.common.attention.sparse_flash import (
    sparse_flash_attention,
)
from torchtitan_ascend.overrides.common.norm import npu_rmsnorm

__all__ = [
    "AscendLongCatAttention",
    "npu_longcat_attention",
    "nz_linear",
]


class _NZLinear(torch.autograd.Function):
    """Forward bias-free linear with FRACTAL_NZ weight layout and ND backward.

    Matches Meituan SGLang NPU prefill's transposed FRACTAL_NZ matmul path for
    ``kv_a_proj_with_mqa`` so training aligns numerically with inference.
    """

    @staticmethod
    def forward(ctx, x_TD: torch.Tensor, weight_OD: torch.Tensor) -> torch.Tensor:
        import torch_npu

        ctx.save_for_backward(x_TD, weight_OD)
        weight_nz = torch_npu.npu_format_cast(
            weight_OD.T.contiguous(), torch_npu.Format.FRACTAL_NZ
        )
        flat_TD = x_TD.reshape(-1, x_TD.size(-1))
        return torch.matmul(flat_TD, weight_nz).reshape(
            *x_TD.shape[:-1], weight_OD.size(0)
        )

    @staticmethod
    def backward(ctx, grad_output_TO: torch.Tensor):
        # matmul_backward on Ascend 950 requires the original ND weights.
        x_TD, weight_OD = ctx.saved_tensors
        grad_x = grad_output_TO @ weight_OD if ctx.needs_input_grad[0] else None
        grad_weight = None
        if ctx.needs_input_grad[1]:
            grad_weight = grad_output_TO.reshape(
                -1, weight_OD.size(0)
            ).T @ x_TD.reshape(-1, weight_OD.size(1))
        return grad_x, grad_weight


def nz_linear(x_TD: torch.Tensor, weight_OD: torch.Tensor) -> torch.Tensor:
    """Apply a bias-free linear projection with FRACTAL_NZ weights on NPU."""
    return _NZLinear.apply(x_TD, weight_OD)


class AscendLongCatAttention(LongCatAttention):
    """Ascend 950 override using CANN SFA and FRACTAL_NZ KV projection."""

    @dataclass(kw_only=True, slots=True)
    class Config(LongCatAttention.Config):
        def __post_init__(self) -> None:
            LongCatAttention.Config.__post_init__(self)
            if not (1024 <= self.index_topk <= 8192) or self.index_topk % 1024 != 0:
                raise ValueError(
                    "AscendLongCatAttention requires index_topk to be a multiple of "
                    f"1024 in [1024, 8192], got {self.index_topk}."
                )

    def __init__(self, config: Config, *, has_indexer: bool | None = None) -> None:
        require_device("Ascend950", feature="Sparse flash attention")
        if not (1024 <= config.index_topk <= 8192) or config.index_topk % 1024 != 0:
            raise ValueError(
                "AscendLongCatAttention requires index_topk to be a multiple of "
                f"1024 in [1024, 8192], got {config.index_topk}."
            )
        super().__init__(config, has_indexer=has_indexer)
        if (
            type(self.kv_a_proj_with_mqa) is not Linear
            or self.kv_a_proj_with_mqa.bias is not None
        ):
            raise TypeError(
                "AscendLongCatAttention requires bias-free Linear for kv_a_proj_with_mqa."
            )

    def _kv_a_proj(self, x_TD: torch.Tensor) -> torch.Tensor:
        if x_TD.device.type != "npu":
            raise ValueError(
                "AscendLongCatAttention requires Ascend NPU activation tensors."
            )
        return nz_linear(x_TD, self.kv_a_proj_with_mqa.weight)

    def _attend(
        self,
        absorbed_THR: torch.Tensor,
        kv_T1R: torch.Tensor,
        query_rope_THP: torch.Tensor,
        key_rope_T1P: torch.Tensor,
        indices_TK: torch.Tensor,
        cu_ends_D: torch.Tensor,
    ) -> torch.Tensor:
        return sparse_flash_attention(
            absorbed_THR,
            kv_T1R,
            query_rope_THP,
            key_rope_T1P,
            indices_TK,
            cu_ends_D,
            self.scale,
        )


@override(
    target=LongCatAttention.Config,
    exact=True,
    description="Ascend 950 sparse flash attention and FRACTAL_NZ KV projection",
)
def npu_longcat_attention(
    config: LongCatAttention.Config,
) -> AscendLongCatAttention.Config:
    return derive(
        config,
        AscendLongCatAttention.Config,
        q_a_layernorm=(
            npu_rmsnorm(config.q_a_layernorm)
            if type(config.q_a_layernorm) is RMSNorm.Config
            else config.q_a_layernorm
        ),
        kv_a_layernorm=(
            npu_rmsnorm(config.kv_a_layernorm)
            if type(config.kv_a_layernorm) is RMSNorm.Config
            else config.kv_a_layernorm
        ),
    )
