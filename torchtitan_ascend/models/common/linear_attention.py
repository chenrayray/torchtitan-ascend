# Copyright (c) 2026 Tianjin University
# SPDX-License-Identifier: BSD-3-Clause
"""Packed causal convolution shared by GDN and KDA."""

import torch
import torch.nn.functional as functional


class _CausalConv1d(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, offsets, fused_silu_grad):
        from fla_npu.ops import ascendc

        y = ascendc.causal_conv1d_fn(
            x,
            weight,
            None,
            query_start_loc_cpu=offsets,
            activation=None,
        )
        ctx.save_for_backward(x, weight, y if fused_silu_grad else None)
        ctx.offsets = offsets
        return functional.silu(y) if fused_silu_grad else y

    @staticmethod
    def backward(ctx, grad_output):
        from fla_npu.ops import ascendc

        x, weight, preactivation = ctx.saved_tensors
        dx, dw, *_ = ascendc.causal_conv1d_bwd(
            x,
            preactivation,
            weight,
            grad_output.contiguous(),
            query_start_loc=ctx.offsets,
            activation=int(preactivation is not None),
            input_layout="TND",
        )
        return dx, dw, None, None


def causal_conv1d(x, weight, cu_seqlens, *, fused_silu_grad=False):
    offsets = [0, x.shape[0]] if cu_seqlens is None else cu_seqlens
    if isinstance(offsets, torch.Tensor):
        offsets = offsets.tolist()
    weight = weight[:, 0].T.to(x.dtype).contiguous()
    result = _CausalConv1d.apply(x.contiguous(), weight, offsets, fused_silu_grad)
    return result if fused_silu_grad else functional.silu(result)
