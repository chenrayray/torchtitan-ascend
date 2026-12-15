# Copyright (c) 2026 Tianjin University
# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Packed causal convolution shared by GDN and KDA."""

from __future__ import annotations

import torch
import spmd_types as spmd  # usort: skip  # must import after torch on NPU
import torch.nn.functional as functional


__all__ = ["causal_conv1d", "get_causal_conv1d"]

_graph_causal_conv1d_registered = False


def _runtime_offsets(cu_seqlens, num_tokens):
    if cu_seqlens is None:
        return [0, num_tokens]
    if isinstance(cu_seqlens, torch.Tensor):
        return cu_seqlens.tolist()
    return cu_seqlens


def _causal_conv1d_forward(x, weight, offsets):
    from fla_npu.ops import ascendc

    return ascendc.causal_conv1d_fn(
        x, weight, None, query_start_loc_cpu=offsets, activation=None
    )


def _causal_conv1d_backward(x, weight, offsets, grad_output, preactivation):
    from fla_npu.ops import ascendc

    dx, dw, *_ = ascendc.causal_conv1d_bwd(
        x,
        preactivation,
        weight,
        grad_output.contiguous(),
        query_start_loc=offsets,
        activation=int(preactivation is not None),
        input_layout="TND",
    )
    return dx, dw


class _CausalConv1d(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, offsets, fused_silu_grad):
        y = _causal_conv1d_forward(x, weight, offsets)
        ctx.save_for_backward(x, weight, y if fused_silu_grad else None)
        ctx.offsets = offsets
        return functional.silu(y) if fused_silu_grad else y

    @staticmethod
    def backward(ctx, grad_output):
        x, weight, preactivation = ctx.saved_tensors
        dx, dw = _causal_conv1d_backward(
            x, weight, ctx.offsets, grad_output, preactivation
        )
        return dx, dw, None, None


spmd.register_local_autograd_function(_CausalConv1d)


class _GraphCausalConv1d(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x_TC, weight_WC, cu_seqlens, fused_silu_grad):
        y_TC = torch.ops.torchtitan_ascend.causal_conv1d_fwd.default(
            x_TC, weight_WC, cu_seqlens
        )
        ctx.save_for_backward(
            x_TC, weight_WC, cu_seqlens, y_TC if fused_silu_grad else None
        )
        return functional.silu(y_TC) if fused_silu_grad else y_TC

    @staticmethod
    def backward(ctx, grad_output_TC):
        x_TC, weight_WC, cu_seqlens, preactivation_TC = ctx.saved_tensors
        dx_TC, dw_WC = torch.ops.torchtitan_ascend.causal_conv1d_bwd.default(
            x_TC, weight_WC, cu_seqlens, grad_output_TC, preactivation_TC
        )
        return dx_TC, dw_WC, None, None


def _register_graph_causal_conv1d() -> None:
    """Register graph operators during serial model construction in each worker."""
    global _graph_causal_conv1d_registered
    if _graph_causal_conv1d_registered:
        return

    if not hasattr(torch.ops.torchtitan_ascend, "causal_conv1d_fwd"):

        @torch.library.custom_op(
            "torchtitan_ascend::causal_conv1d_fwd", mutates_args=()
        )
        def _causal_conv1d_fwd(
            x_TC: torch.Tensor,
            weight_WC: torch.Tensor,
            cu_seqlens: torch.Tensor | None,
        ) -> torch.Tensor:
            offsets = _runtime_offsets(cu_seqlens, x_TC.shape[0])
            return _causal_conv1d_forward(x_TC, weight_WC, offsets).contiguous()

        @_causal_conv1d_fwd.register_fake
        def _causal_conv1d_fwd_fake(x_TC, weight_WC, cu_seqlens):
            return torch.empty_like(x_TC, memory_format=torch.contiguous_format)

    if not hasattr(torch.ops.torchtitan_ascend, "causal_conv1d_bwd"):

        @torch.library.custom_op(
            "torchtitan_ascend::causal_conv1d_bwd",
            mutates_args=(),
            schema=(
                "(Tensor x_TC, Tensor weight_WC, Tensor? cu_seqlens, "
                "Tensor grad_output_TC, Tensor? preactivation_TC=None) "
                "-> (Tensor, Tensor)"
            ),
        )
        def _causal_conv1d_bwd(
            x_TC: torch.Tensor,
            weight_WC: torch.Tensor,
            cu_seqlens: torch.Tensor | None,
            grad_output_TC: torch.Tensor,
            preactivation_TC: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            offsets = _runtime_offsets(cu_seqlens, x_TC.shape[0])
            dx, dw = _causal_conv1d_backward(
                x_TC, weight_WC, offsets, grad_output_TC, preactivation_TC
            )
            return dx.contiguous(), dw.contiguous()

        @_causal_conv1d_bwd.register_fake
        def _causal_conv1d_bwd_fake(
            x_TC, weight_WC, cu_seqlens, grad_output_TC, preactivation_TC=None
        ):
            return (
                torch.empty_like(x_TC, memory_format=torch.contiguous_format),
                torch.empty_like(weight_WC, memory_format=torch.contiguous_format),
            )

    spmd.register_local_autograd_function(_GraphCausalConv1d)
    _graph_causal_conv1d_registered = True


def _apply_causal_conv1d(apply, x, weight, boundaries, fused_silu_grad):
    weight = weight[:, 0].T.to(x.dtype).contiguous()
    result = apply(x.contiguous(), weight, boundaries, fused_silu_grad)
    return result if fused_silu_grad else functional.silu(result)


def causal_conv1d(x, weight, cu_seqlens, *, fused_silu_grad=False):
    offsets = _runtime_offsets(cu_seqlens, x.shape[0])
    return _apply_causal_conv1d(
        _CausalConv1d.apply, x, weight, offsets, fused_silu_grad
    )


def _graph_causal_conv1d(x, weight, cu_seqlens, *, fused_silu_grad=False):
    if cu_seqlens is not None and not isinstance(cu_seqlens, torch.Tensor):
        cu_seqlens = torch.tensor(cu_seqlens, dtype=torch.int64, device="cpu")
    return _apply_causal_conv1d(
        _GraphCausalConv1d.apply, x, weight, cu_seqlens, fused_silu_grad
    )


def get_causal_conv1d(*, graph_capture: bool):
    """Select the convolution entry during model construction."""
    if graph_capture:
        _register_graph_causal_conv1d()
        return _graph_causal_conv1d
    return causal_conv1d
