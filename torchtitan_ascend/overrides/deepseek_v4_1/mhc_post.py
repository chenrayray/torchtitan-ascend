# SPDX-License-Identifier: Apache-2.0
"""Fused manifold hyper-connection post mixing via AscendC operators."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import spmd_types as spmd
import torch

from cann_ops_transformer import ops as cann_ops
from torchtitan.config import derive, override
from torchtitan.models.deepseek_v4.mhc import HcPost

from torchtitan_ascend.device import require_device


class _MhcPost(torch.autograd.Function):
    """Autograd bridge for the fused NPU mHC post operator."""

    @staticmethod
    def forward(
        ctx: Any,
        residual: torch.Tensor,
        comb: torch.Tensor,
        x: torch.Tensor,
        post: torch.Tensor,
    ) -> torch.Tensor:
        ctx.save_for_backward(residual, comb, x, post)
        return cann_ops.mhc_post(residual, comb, x, post)

    @staticmethod
    def backward(
        ctx: Any, grad_output: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:

        residual, comb, x, post = ctx.saved_tensors
        grad_residual, grad_comb, grad_x, grad_post = cann_ops.mhc_post_backward(
            grad_output.contiguous(), residual, comb, x, post
        )
        return grad_residual, grad_comb, grad_x, grad_post


spmd.register_local_autograd_function(_MhcPost)


class AscendHcPost(HcPost):
    """``HcPost`` that runs the post mixing through a fused NPU operator."""

    @dataclass(kw_only=True, slots=True)
    class Config(HcPost.Config):
        pass

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        require_device("Ascend", feature="AscendC fused mHC post mixing")

    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
    ) -> torch.Tensor:

        if x.device.type != "npu":
            raise RuntimeError(
                f"AscendHcPost requires NPU tensors; got {x.device.type}."
            )
        batch_dims = x.shape[:-1]
        dim = x.shape[-1]
        num_stream = residual.shape[-2]
        x = x.reshape(-1, 1, dim)
        residual = residual.reshape(-1, 1, num_stream, dim)
        mixed = _MhcPost.apply(
            residual,
            comb.reshape(-1, 1, num_stream, num_stream),
            x,
            post.reshape(-1, 1, num_stream),
        )
        return mixed.reshape(*batch_dims, num_stream, dim).type_as(x)


@override(
    target=HcPost.Config,
    exact=True,
    description="Fused AscendC mHC post mixing",
)
def ascendc_mhc_post(cfg: HcPost.Config) -> AscendHcPost.Config:
    """Keep the mHC post configuration; run the post mixing on the NPU."""
    return derive(cfg, AscendHcPost.Config)
