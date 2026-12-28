# SPDX-License-Identifier: BSD-3-Clause
"""Shared SparseFlashMla operator wrappers for DeepSeek V4.1 overrides.

Contains the packed-TND CSA2 autograd wrapper, the CP document-bank wrapper,
and the CP fused attention mixin used by both CSA2 and SWA overrides.
"""

from contextlib import nullcontext

import torch
import torch.nn.functional as F

from torchtitan_ascend.models.deepseek_v4_1.cp_attention import (
    _prepare_local_sparse_attention,
)
from torchtitan_ascend.overrides.deepseek_v4_1.indexer_loss import _max_seqlens


def _get_cann_ops():
    from cann_ops_transformer import ops

    return ops


def _metadata(
    ops,
    device: torch.device,
    *,
    backward: bool,
    batch_size: int,
    num_heads: int,
    topk: int,
    compress_ratio: int,
    window_size: int,
    max_seqlen: int,
    max_seqlen_cmp: int,
    cu_seqlens: torch.Tensor,
    cu_seqlens_cmp: torch.Tensor,
    residual: torch.Tensor | None,
    cu_seqlens_ori: torch.Tensor | None = None,
    max_seqlen_ori: int | None = None,
    cmp_topk_length: torch.Tensor | None = None,
    cmp_mask_mode: int = 3,
    has_cmp_kv: bool = True,
):
    metadata_fn = (
        ops.sparse_flash_mla_grad_metadata
        if backward
        else ops.sparse_flash_mla_metadata
    )
    device_context = torch.npu.device(device) if device.type == "npu" else nullcontext()
    with device_context:
        return metadata_fn(
            num_heads_q=num_heads,
            num_heads_kv=1,
            head_dim=512,
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_ori_kv=cu_seqlens if cu_seqlens_ori is None else cu_seqlens_ori,
            cu_seqlens_cmp_kv=cu_seqlens_cmp,
            cmp_residual_kv=residual,
            **(
                {"cmp_topk_length": cmp_topk_length}
                if cmp_topk_length is not None
                else {}
            ),
            batch_size=batch_size,
            max_seqlen_q=max_seqlen,
            max_seqlen_ori_kv=(
                max_seqlen if max_seqlen_ori is None else max_seqlen_ori
            ),
            max_seqlen_cmp_kv=max_seqlen_cmp,
            ori_topk=0,
            cmp_topk=topk,
            cmp_ratio=compress_ratio,
            ori_mask_mode=4,
            cmp_mask_mode=cmp_mask_mode,
            ori_win_left=window_size - 1,
            ori_win_right=0,
            layout_q="TND",
            layout_kv="TND",
            has_ori_kv=True,
            has_cmp_kv=has_cmp_kv,
        )


class _SparseFlashMla(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        query_THD,
        original_kv_TD,
        compressed_kv_SD,
        compressed_indices_T1K,
        attention_sink_H,
        softmax_scale,
        compress_ratio,
        window_size,
        cu_seqlens,
        cu_seqlens_cmp,
        backward_ratio_one_residual,
        cu_seqlens_ori_kv=None,
        cmp_topk_length=None,
        has_cmp_kv=True,
        max_seqlen=None,
        max_seqlen_ori=None,
        max_seqlen_cmp=None,
    ):
        ops = _get_cann_ops()
        sequence_lengths = torch.diff(cu_seqlens)
        residual = (
            None
            if compress_ratio == 1
            else torch.remainder(sequence_lengths, compress_ratio).to(torch.int32)
        )
        if max_seqlen is not None:
            if max_seqlen_ori is None or max_seqlen_cmp is None:
                raise ValueError(
                    "CP SparseFlashMla requires max_seqlen, max_seqlen_ori and "
                    "max_seqlen_cmp together."
                )
            max_q = max_seqlen
            max_k_ori = max_seqlen_ori
            max_k_cmp = max_seqlen_cmp
        elif cu_seqlens_ori_kv is None and cu_seqlens_cmp is not None:
            max_q, max_k_cmp = _max_seqlens(cu_seqlens, cu_seqlens_cmp)
            max_k_ori = max_q
        else:
            max_q = int(sequence_lengths.max())
            max_k_cmp = (
                0 if cu_seqlens_cmp is None else int(torch.diff(cu_seqlens_cmp).max())
            )
            max_k_ori = (
                max_q
                if cu_seqlens_ori_kv is None
                else int(torch.diff(cu_seqlens_ori_kv).max())
            )
        topk = 0 if compressed_indices_T1K is None else compressed_indices_T1K.size(-1)
        metadata_kwargs = dict(
            batch_size=cu_seqlens.numel() - 1,
            num_heads=query_THD.size(1),
            topk=topk,
            compress_ratio=compress_ratio,
            window_size=window_size,
            # Shared per-forward cache: one host sync per microbatch instead
            # of one per CSA2 layer.
            max_seqlen=max_q,
            max_seqlen_cmp=max_k_cmp,
            max_seqlen_ori=max_k_ori,
        )
        metadata = _metadata(
            ops,
            query_THD.device,
            backward=False,
            cu_seqlens=cu_seqlens,
            cu_seqlens_cmp=cu_seqlens_cmp,
            residual=residual,
            cu_seqlens_ori=cu_seqlens_ori_kv,
            cmp_topk_length=cmp_topk_length,
            cmp_mask_mode=3 if has_cmp_kv else 0,
            has_cmp_kv=has_cmp_kv,
            **metadata_kwargs,
        )
        output_THD, softmax_lse_TH = ops.sparse_flash_mla(
            query_THD,
            ori_kv=original_kv_TD,
            cmp_kv=compressed_kv_SD if has_cmp_kv else None,
            cmp_sparse_indices=compressed_indices_T1K if has_cmp_kv else None,
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_ori_kv=(
                cu_seqlens if cu_seqlens_ori_kv is None else cu_seqlens_ori_kv
            ),
            cu_seqlens_cmp_kv=cu_seqlens_cmp,
            cmp_residual_kv=residual,
            **(
                {"cmp_topk_length": cmp_topk_length}
                if cmp_topk_length is not None
                else {}
            ),
            sinks=attention_sink_H,
            metadata=metadata,
            softmax_scale=softmax_scale,
            cmp_ratio=compress_ratio,
            ori_mask_mode=4,
            cmp_mask_mode=3 if has_cmp_kv else 0,
            ori_win_left=window_size - 1,
            ori_win_right=0,
            layout_q="TND",
            layout_kv="TND",
            return_softmax_lse=True,
        )
        ctx.save_for_backward(
            query_THD,
            original_kv_TD,
            compressed_kv_SD,
            compressed_indices_T1K,
            attention_sink_H,
            output_THD,
            softmax_lse_TH,
            cu_seqlens,
            cu_seqlens_cmp,
        )
        ctx.metadata_kwargs = metadata_kwargs
        ctx.softmax_scale = softmax_scale
        ctx.residual = residual
        ctx.backward_ratio_one_residual = backward_ratio_one_residual
        ctx.cu_seqlens_ori_kv = cu_seqlens_ori_kv
        ctx.cmp_topk_length = cmp_topk_length
        ctx.has_cmp_kv = has_cmp_kv
        lse_TH = softmax_lse_TH.squeeze(0)
        ctx.mark_non_differentiable(lse_TH)
        return output_THD, lse_TH

    @staticmethod
    def backward(ctx, grad_output_THD, _grad_softmax_lse_TH):
        (
            query_THD,
            original_kv_TD,
            compressed_kv_SD,
            compressed_indices_T1K,
            attention_sink_H,
            output_THD,
            softmax_lse_TH,
            cu_seqlens,
            cu_seqlens_cmp,
        ) = ctx.saved_tensors
        residual = ctx.residual
        ops = _get_cann_ops()
        metadata = _metadata(
            ops,
            query_THD.device,
            backward=True,
            cu_seqlens=cu_seqlens,
            cu_seqlens_cmp=cu_seqlens_cmp,
            residual=residual,
            cu_seqlens_ori=ctx.cu_seqlens_ori_kv,
            cmp_topk_length=ctx.cmp_topk_length,
            cmp_mask_mode=3 if ctx.has_cmp_kv else 0,
            has_cmp_kv=ctx.has_cmp_kv,
            **ctx.metadata_kwargs,
        )
        if residual is None and ctx.backward_ratio_one_residual:
            residual = cu_seqlens.new_zeros(cu_seqlens.numel() - 1)
        gradients = ops.sparse_flash_mla_grad(
            query_THD,
            grad_output_THD.contiguous(),
            output_THD,
            softmax_lse_TH,
            ori_kv=original_kv_TD,
            cmp_kv=compressed_kv_SD if ctx.has_cmp_kv else None,
            ori_sparse_indices=None,
            cmp_sparse_indices=compressed_indices_T1K if ctx.has_cmp_kv else None,
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_ori_kv=(
                cu_seqlens if ctx.cu_seqlens_ori_kv is None else ctx.cu_seqlens_ori_kv
            ),
            cu_seqlens_cmp_kv=cu_seqlens_cmp,
            seqused_q=None,
            seqused_ori_kv=None,
            seqused_cmp_kv=None,
            cmp_residual_kv=residual,
            ori_topk_length=None,
            **(
                {"cmp_topk_length": ctx.cmp_topk_length}
                if ctx.cmp_topk_length is not None
                else {}
            ),
            sinks=attention_sink_H,
            metadata=metadata,
            softmax_scale=ctx.softmax_scale,
            ori_mask_mode=4,
            cmp_mask_mode=3 if ctx.has_cmp_kv else 0,
            ori_win_left=ctx.metadata_kwargs["window_size"] - 1,
            ori_win_right=0,
            layout_q="TND",
            layout_kv="TND",
            cmp_ratio=ctx.metadata_kwargs["compress_ratio"],
        )
        grad_query, grad_original_kv, grad_compressed_kv, grad_sinks = gradients[:4]
        if not ctx.has_cmp_kv:
            grad_compressed_kv = None
        return (
            grad_query,
            grad_original_kv,
            grad_compressed_kv,
            None,
            grad_sinks,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def _padded_indices(indices: torch.Tensor) -> torch.Tensor:
    """Pad compressed indices to the kernel's fixed 512/1024 width."""
    topk = indices.size(-1)
    width = 512 if topk <= 512 else 1024
    if topk > width:
        raise ValueError(f"SparseFlashMla supports at most 1024 indices, got {topk}.")
    indices = indices.to(torch.int32)
    if topk < width:
        indices = F.pad(indices, (0, width - topk), value=-1)
    return indices.contiguous()


def _sparse_flash_mla(
    query_THD: torch.Tensor,
    original_kv_TD: torch.Tensor,
    compressed_kv_SD: torch.Tensor,
    topk_indices_TK: torch.Tensor,
    attention_sink_H: torch.Tensor,
    softmax_scale: float,
    compress_ratio: int,
    window_size: int,
    cu_seqlens: torch.Tensor,
    cu_seqlens_cmp: torch.Tensor,
    backward_ratio_one_residual: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run CSA2 without gathering KV slots or materializing dense logits."""
    if topk_indices_TK.size(-1) == 0 or compressed_kv_SD.size(0) == 0:
        raise ValueError("SparseFlashMla CSA2 requires a non-empty compressed pool.")
    topk_indices_TK = _padded_indices(topk_indices_TK)
    return _SparseFlashMla.apply(
        query_THD.contiguous(),
        original_kv_TD.unsqueeze(1).contiguous(),
        compressed_kv_SD.unsqueeze(1).contiguous(),
        topk_indices_TK.unsqueeze(1).contiguous(),
        attention_sink_H.float().contiguous(),
        softmax_scale,
        compress_ratio,
        window_size,
        cu_seqlens,
        cu_seqlens_cmp,
        backward_ratio_one_residual,
        None,
        None,
        True,
        None,
        None,
        None,
    )


class _AscendCPSparseAttentionMixin:
    """Fused SMLA compute for CP CSA2/SWA configs; model owns CP layout."""

    def _run_local_sparse_attention(
        self,
        query,
        local_key,
        banks,
        indices,
        sink,
        meta,
        *,
        ratio,
        window,
        scale,
        rope,
        rope_head_dim,
    ):
        if (
            query.device.type != "npu"
            or query.dtype not in (torch.bfloat16, torch.float16)
            or query.size(-1) != 512
        ):
            raise ValueError(
                "CP fused SMLA requires NPU BF16/FP16 query with head_dim=512, "
                f"got {query.device.type}/{query.dtype}/{query.size(-1)}."
            )
        plan, rotated = _prepare_local_sparse_attention(
            local_key,
            meta,
            ratio=ratio,
            window=window,
            rope=rope,
            rope_head_dim=rope_head_dim,
        )
        raw = torch.cat([rotated[seg.doc_id] for seg in meta.segments], dim=0)
        bank = None
        if banks:
            bank = torch.cat([banks[seg.doc_id] for seg in meta.segments], dim=0)
        cu_q, cu_kv, cu_cmp = plan.cu_seqlens(query.device)
        max_q, max_k_ori, max_k_cmp = plan.max_seqlens(has_cmp_kv=bank is not None)
        out, lse = npu_sparse_flash_mla(
            query,
            raw,
            bank,
            indices,
            sink,
            cu_q,
            cu_kv,
            cu_cmp if bank is not None else None,
            scale=scale,
            ratio=ratio if ratio else 1,
            window=window,
            max_seqlen=max_q,
            max_seqlen_ori=max_k_ori,
            max_seqlen_cmp=max_k_cmp,
        )
        return out, lse.float()


def _topk_lengths(indices: torch.Tensor | None) -> torch.Tensor | None:
    """Per-row count of valid compressed slots; -1 slots are padding.

    The vendor kernel faults on partially filled rows unless the valid width is
    passed explicitly.
    """
    if indices is None:
        return None
    return (indices >= 0).sum(dim=-1, keepdim=True).to(torch.int32).contiguous()


def npu_sparse_flash_mla(
    query_THD: torch.Tensor,
    raw_TD: torch.Tensor,
    bank_GD: torch.Tensor | None,
    indices_TK: torch.Tensor | None,
    sink_H: torch.Tensor,
    cu_q,
    cu_kv,
    cu_cmp,
    *,
    scale: float,
    ratio: int,
    window: int,
    max_seqlen: int | None = None,
    max_seqlen_ori: int | None = None,
    max_seqlen_cmp: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused sparse MLA over the packed TND stream; returns (out, lse)."""
    if query_THD.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError(
            "SparseFlashMla requires BF16 or FP16 query, got " f"{query_THD.dtype}."
        )
    if query_THD.size(-1) != 512:
        raise ValueError(
            "SparseFlashMla requires head_dim=512, got "
            f"{query_THD.size(-1)}; disable sparse_flash_mla for this geometry."
        )
    if bank_GD is not None and indices_TK is not None:
        indices_TK = _padded_indices(indices_TK)
    elif bank_GD is not None or indices_TK is not None:
        raise ValueError(
            "SparseFlashMla requires the compressed bank and its indices " "together."
        )
    topk_lengths = _topk_lengths(indices_TK)
    out, lse = _SparseFlashMla.apply(
        query_THD.contiguous(),
        raw_TD.unsqueeze(1).contiguous(),
        bank_GD.unsqueeze(1).contiguous() if bank_GD is not None else None,
        indices_TK.unsqueeze(1).contiguous() if indices_TK is not None else None,
        sink_H.float().contiguous(),
        scale,
        ratio,
        window,
        cu_q,
        cu_cmp,
        False,
        cu_kv,
        topk_lengths,
        bank_GD is not None,
        max_seqlen,
        max_seqlen_ori,
        max_seqlen_cmp,
    )
    return out, lse


__all__ = [
    "_AscendCPSparseAttentionMixin",
    "npu_sparse_flash_mla",
]
