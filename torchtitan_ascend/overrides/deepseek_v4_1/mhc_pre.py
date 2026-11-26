# SPDX-License-Identifier: Apache-2.0
"""Manifold hyper-connection pre mixing via AscendC operators."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import spmd_types as spmd
import torch

from cann_ops_transformer import ops as cann_ops
from torchtitan.config import derive, override

from torchtitan_ascend.device import require_device
from torchtitan_ascend.models.deepseek_v4_1.mhc import HcPre


class _MhcPreSinkhorn(torch.autograd.Function):
    """Autograd bridge for the fused NPU mHC pre mixing operator."""

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        phi: torch.Tensor,
        alpha: torch.Tensor,
        bias: torch.Tensor,
        premix: torch.Tensor,
        hc_mult: int,
        num_iters: int,
        hc_eps: float,
        norm_eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:

        # Mainline contract: scalars precede the training flag and the
        # optional ``pre_mix`` trails; HF32 follows the global
        # ``torch_npu.npu.aclnn.allow_hf32`` switch inside the dispatch layer.
        (
            h_in,
            h_post,
            h_res,
            h_pre,
            hc_before_norm,
            inv_rms,
            sum_out,
            norm_out,
        ) = cann_ops.mhc_pre_sinkhorn(
            x,
            phi,
            alpha,
            bias,
            hc_mult,
            num_iters,
            hc_eps,
            norm_eps,
            True,
            premix,
        )
        ctx.save_for_backward(
            x,
            phi,
            alpha,
            bias,
            premix,
            h_pre,
            hc_before_norm,
            inv_rms,
            sum_out,
            norm_out,
        )
        ctx.hc_eps = hc_eps
        ctx.set_materialize_grads(False)
        return h_in, h_post, h_res, h_pre

    @staticmethod
    def backward(
        ctx: Any,
        grad_h_in: torch.Tensor | None,
        grad_h_post: torch.Tensor | None,
        grad_h_res: torch.Tensor | None,
        grad_h_pre: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, ...]:

        (
            x,
            phi,
            alpha,
            bias,
            premix,
            h_pre,
            hc_before_norm,
            inv_rms,
            sum_out,
            norm_out,
        ) = ctx.saved_tensors
        hc = h_pre.shape[-1]
        if grad_h_in is None:
            grad_h_in = torch.zeros_like(x.select(-2, 0))
        if grad_h_post is None:
            grad_h_post = torch.zeros_like(h_pre)
        if grad_h_res is None:
            grad_h_res = torch.zeros(
                *h_pre.shape[:-1], hc * hc, dtype=h_pre.dtype, device=h_pre.device
            )
        if grad_h_pre is None:
            grad_h_pre = torch.zeros_like(h_pre)
        # The backward operator handles the collapse gradient and the
        # cross-layer gradient of h_pre together; its h_res contract is
        # [B, S, N, N] while the forward returns [B, S, N * N].  The v2
        # backward takes ``pre_mix`` / ``grad_pre`` / ``hc_eps`` as
        # keyword-only arguments after the 12 positional tensors.
        (
            grad_x,
            grad_phi,
            grad_alpha,
            grad_bias,
            grad_premix,
        ) = cann_ops.mhc_pre_sinkhorn_backward_v2(
            grad_h_in.contiguous(),
            grad_h_post.contiguous(),
            grad_h_res.unflatten(-1, (hc, hc)).contiguous(),
            x,
            phi,
            alpha,
            bias,
            h_pre,
            hc_before_norm,
            inv_rms,
            sum_out,
            norm_out,
            pre_mix=premix,
            grad_pre=grad_h_pre.contiguous(),
            hc_eps=ctx.hc_eps,
        )
        return (
            grad_x,
            grad_phi,
            grad_alpha,
            grad_bias,
            grad_premix,
            None,
            None,
            None,
            None,
        )


spmd.register_local_autograd_function(_MhcPreSinkhorn)


def mhc_pre_sinkhorn(
    x: torch.Tensor,
    phi: torch.Tensor,
    alpha: torch.Tensor,
    bias: torch.Tensor,
    premix: torch.Tensor,
    *,
    hc_mult: int,
    num_iters: int,
    hc_eps: float,
    norm_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run the fused NPU mHC pre mixing.

    ``x`` is [B, S, N, D], ``phi`` is [N * N + 2 * N, N * D], ``alpha`` is
    [3], ``bias`` is [N * N + 2 * N] and ``premix`` is [B, S, N]. Returns
    ``(h_in, h_pre, h_post, h_res)``: ``h_in`` keeps ``x.dtype``, the
    coefficients are FP32 and ``h_res`` is [B, S, N * N].
    """
    if x.device.type != "npu":
        raise RuntimeError(
            f"mhc_pre_sinkhorn requires NPU tensors; got {x.device.type}."
        )
    h_in, h_post, h_res, h_pre = _MhcPreSinkhorn.apply(
        x.contiguous(),
        phi.float().contiguous(),
        alpha.float().contiguous(),
        bias.float().contiguous(),
        premix.float().contiguous(),
        hc_mult,
        num_iters,
        hc_eps,
        norm_eps,
    )
    return h_in, h_pre, h_post, h_res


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
        h_in, pre, post, comb = mhc_pre_sinkhorn(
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
    description="AscendC mHC pre mixing",
)
def ascendc_mhc_pre(
    cfg: HcPre.Config,
) -> AscendHcPre.Config:
    """Keep the mHC pre configuration; run the pre mixing on the NPU."""
    return derive(cfg, AscendHcPre.Config)
