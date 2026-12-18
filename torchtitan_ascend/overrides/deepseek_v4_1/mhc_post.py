# SPDX-License-Identifier: BSD-3-Clause
"""Fused manifold hyper-connection post mixing via AscendC operators."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from torchtitan.config import derive, override
from torchtitan.models.deepseek_v4.mhc import HcPost

from torchtitan_ascend.device import require_device


class AscendHcPost(HcPost):
    """``HcPost`` that runs the post mixing through a fused NPU operator."""

    @dataclass(kw_only=True, slots=True)
    class Config(HcPost.Config):
        pass

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        require_device("Ascend", feature="AscendC fused mHC post mixing")
        from .ops._mhc_ops import _MhcPost

        # SPMD type checking may replace Function.apply after construction.
        self._mhc_post = _MhcPost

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
        mixed = self._mhc_post.apply(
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
