# SPDX-License-Identifier: BSD-3-Clause
"""Manifold hyper-connection pre mixing via AscendC operators."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from torchtitan.config import derive, override

from torchtitan_ascend.device import require_device
from torchtitan_ascend.models.deepseek_v4_1.mhc import HcPre


class AscendHcPre(HcPre):
    """``HcPre`` that runs the pre mixing through a fused NPU operator."""

    @dataclass(kw_only=True, slots=True)
    class Config(HcPre.Config):
        pass

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        if self.hc_mult != 4 or self.sinkhorn.sinkhorn_iters != 20:
            raise ValueError(
                "The fused mHC pre operator supports hc_mult=4 and "
                f"sinkhorn_iters=20; got hc_mult={self.hc_mult} and "
                f"sinkhorn_iters={self.sinkhorn.sinkhorn_iters}."
            )
        require_device("Ascend", feature="AscendC mHC pre mixing")
        from .ops._mhc_ops import mhc_pre_sinkhorn

        self._mhc_pre_sinkhorn = mhc_pre_sinkhorn

    def forward(
        self, x: torch.Tensor, pre_mix: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Collapse the branches and emit the coefficients the next step consumes.
        """
        if x.device.type != "npu":
            raise RuntimeError(
                f"AscendHcPre requires NPU tensors; got {x.device.type}."
            )
        hc = self.hc_mult
        batch_dims = x.shape[:-2]
        dim = x.shape[-1]
        h_in, pre, post, comb = self._mhc_pre_sinkhorn(
            x.reshape(-1, 1, hc, dim),
            self.hc_fn,
            self.hc_scale,
            self.hc_base,
            pre_mix.reshape(-1, 1, hc),
            hc_mult=hc,
            num_iters=self.sinkhorn.sinkhorn_iters,
            hc_eps=self.sinkhorn.eps,
            norm_eps=self.norm_eps,
        )
        return (
            h_in.reshape(*batch_dims, dim).type_as(x),
            pre.reshape(*batch_dims, hc),
            post.reshape(*batch_dims, hc),
            comb.reshape(*batch_dims, hc, hc),
        )


@override(
    target=HcPre.Config,
    # Deriving from LoRA's frozen subclass would drop its build-time freeze.
    exact=True,
    description="AscendC mHC pre mixing",
)
def ascendc_mhc_pre(
    cfg: HcPre.Config,
) -> AscendHcPre.Config:
    """Keep the mHC pre configuration; run the pre mixing on the NPU."""
    return derive(cfg, AscendHcPre.Config)
