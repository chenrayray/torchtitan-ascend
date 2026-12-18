# SPDX-License-Identifier: BSD-3-Clause
"""CANN sparse FlashMLA operators, loaded at module construction."""

import spmd_types as spmd
import torch

from cann_ops_transformer import ops as cann_ops


class _SwaFlashMla(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q_THD: torch.Tensor,
        ori_kv_T1D: torch.Tensor,
        sink_H: torch.Tensor,
        softmax_scale: float,
        window_size: int,
        cu_seqlens: torch.Tensor,
        max_q: int,
    ):
        metadata = cann_ops.sparse_flash_mla_metadata(
            num_heads_q=q_THD.size(1),
            num_heads_kv=1,
            head_dim=ori_kv_T1D.size(-1),
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_ori_kv=cu_seqlens,
            cu_seqlens_cmp_kv=None,
            cmp_residual_kv=None,
            batch_size=cu_seqlens.numel() - 1,
            max_seqlen_q=max_q,
            max_seqlen_ori_kv=max_q,
            max_seqlen_cmp_kv=0,
            ori_topk=0,
            cmp_topk=0,
            cmp_ratio=1,
            ori_mask_mode=4,
            cmp_mask_mode=0,
            ori_win_left=window_size - 1,
            ori_win_right=0,
            layout_q="TND",
            layout_kv="TND",
            has_ori_kv=True,
            has_cmp_kv=False,
        )
        out_THD, softmax_lse_TH = cann_ops.sparse_flash_mla(
            q_THD,
            ori_kv=ori_kv_T1D,
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_ori_kv=cu_seqlens,
            sinks=sink_H,
            metadata=metadata,
            softmax_scale=softmax_scale,
            cmp_ratio=1,
            ori_mask_mode=4,
            ori_win_left=window_size - 1,
            ori_win_right=0,
            layout_q="TND",
            layout_kv="TND",
            return_softmax_lse=True,
        )
        ctx.save_for_backward(
            q_THD, ori_kv_T1D, sink_H, out_THD, softmax_lse_TH, cu_seqlens
        )
        ctx.softmax_scale = softmax_scale
        ctx.window_size = window_size
        ctx.max_q = max_q
        return out_THD

    @staticmethod
    def backward(ctx, grad_output_THD):
        (
            q_THD,
            ori_kv_T1D,
            sink_H,
            out_THD,
            softmax_lse_TH,
            cu_seqlens,
        ) = ctx.saved_tensors
        max_q = ctx.max_q
        metadata = cann_ops.sparse_flash_mla_grad_metadata(
            num_heads_q=q_THD.size(1),
            num_heads_kv=1,
            head_dim=ori_kv_T1D.size(-1),
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_ori_kv=cu_seqlens,
            cu_seqlens_cmp_kv=None,
            cmp_residual_kv=None,
            batch_size=cu_seqlens.numel() - 1,
            max_seqlen_q=max_q,
            max_seqlen_ori_kv=max_q,
            max_seqlen_cmp_kv=0,
            ori_topk=0,
            cmp_topk=0,
            cmp_ratio=1,
            ori_mask_mode=4,
            cmp_mask_mode=0,
            ori_win_left=ctx.window_size - 1,
            ori_win_right=0,
            layout_q="TND",
            layout_kv="TND",
            has_ori_kv=True,
            has_cmp_kv=False,
        )
        gradients = cann_ops.sparse_flash_mla_grad(
            q_THD,
            grad_output_THD.contiguous(),
            out_THD,
            softmax_lse_TH,
            ori_kv=ori_kv_T1D,
            ori_sparse_indices=None,
            cmp_sparse_indices=None,
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_ori_kv=cu_seqlens,
            cu_seqlens_cmp_kv=None,
            seqused_q=None,
            seqused_ori_kv=None,
            seqused_cmp_kv=None,
            cmp_residual_kv=None,
            ori_topk_length=None,
            cmp_topk_length=None,
            sinks=sink_H,
            metadata=metadata,
            softmax_scale=ctx.softmax_scale,
            ori_mask_mode=4,
            ori_win_left=ctx.window_size - 1,
            ori_win_right=0,
            layout_q="TND",
            layout_kv="TND",
            cmp_ratio=1,
        )
        grad_query, grad_ori_kv, _grad_cmp_kv, grad_sinks = gradients[:4]
        return grad_query, grad_ori_kv, grad_sinks, None, None, None, None


spmd.register_local_autograd_function(_SwaFlashMla)


def sparse_flash_mla(
    q_THD: torch.Tensor,
    ori_kv_TD: torch.Tensor,
    sink_H: torch.Tensor,
    softmax_scale: float,
    window_size: int,
    cu_seqlens: torch.Tensor,
    max_q: int,
) -> torch.Tensor:
    """Run the fused causal sliding-window attention with sinks.

    ``q_THD`` is the packed varlen query, ``ori_kv_TD`` the packed SWA
    key/value cache and ``sink_H`` the per-head sinks, which the kernel
    requires in fp32.
    """
    # The fused kernel is opaque to spmd_types: the registered local rule
    # types the result from the inputs without inspecting the kernel.
    return _SwaFlashMla.apply(
        q_THD,
        ori_kv_TD.unsqueeze(1).contiguous(),
        sink_H.float(),
        softmax_scale,
        window_size,
        cu_seqlens,
        max_q,
    )
