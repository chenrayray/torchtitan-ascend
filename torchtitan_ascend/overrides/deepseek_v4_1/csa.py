# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause
# TorchTitan portions retain BSD-3-Clause (see LICENSE).

"""Packed SparseFlashMla for DeepSeek V4.1 CSA2."""

from contextlib import nullcontext
from dataclasses import dataclass

import spmd_types as spmd
import torch
import torch.nn.functional as F
from torchtitan.config import derive, override

from torchtitan_ascend.device import get_device_name
from torchtitan_ascend.models.deepseek_v4_1.attention import CompressedSparseAttention2
from torchtitan_ascend.overrides.deepseek_v4_1.indexer_loss import _max_seqlens

# T = packed tokens, H = query heads, D = latent width, S = compressed entries,
# K = selected compressed slots. The original and compressed KV have one head.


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
            cu_seqlens_ori_kv=cu_seqlens,
            cu_seqlens_cmp_kv=cu_seqlens_cmp,
            cmp_residual_kv=residual,
            batch_size=batch_size,
            max_seqlen_q=max_seqlen,
            max_seqlen_ori_kv=max_seqlen,
            max_seqlen_cmp_kv=max_seqlen_cmp,
            ori_topk=0,
            cmp_topk=topk,
            cmp_ratio=compress_ratio,
            ori_mask_mode=4,
            cmp_mask_mode=3,
            ori_win_left=window_size - 1,
            ori_win_right=0,
            layout_q="TND",
            layout_kv="TND",
            has_ori_kv=True,
            has_cmp_kv=True,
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
    ):
        ops = _get_cann_ops()
        sequence_lengths = torch.diff(cu_seqlens)
        residual = (
            None
            if compress_ratio == 1
            else torch.remainder(sequence_lengths, compress_ratio).to(torch.int32)
        )
        max_q, max_k_cmp = _max_seqlens(cu_seqlens, cu_seqlens_cmp)
        metadata_kwargs = dict(
            batch_size=cu_seqlens.numel() - 1,
            num_heads=query_THD.size(1),
            topk=compressed_indices_T1K.size(-1),
            compress_ratio=compress_ratio,
            window_size=window_size,
            # Shared per-forward cache: one host sync per microbatch instead
            # of one per CSA2 layer.
            max_seqlen=max_q,
            max_seqlen_cmp=max_k_cmp,
        )
        metadata = _metadata(
            ops,
            query_THD.device,
            backward=False,
            cu_seqlens=cu_seqlens,
            cu_seqlens_cmp=cu_seqlens_cmp,
            residual=residual,
            **metadata_kwargs,
        )
        output_THD, softmax_lse_TH = ops.sparse_flash_mla(
            query_THD,
            ori_kv=original_kv_TD,
            cmp_kv=compressed_kv_SD,
            cmp_sparse_indices=compressed_indices_T1K,
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_ori_kv=cu_seqlens,
            cu_seqlens_cmp_kv=cu_seqlens_cmp,
            cmp_residual_kv=residual,
            sinks=attention_sink_H,
            metadata=metadata,
            softmax_scale=softmax_scale,
            cmp_ratio=compress_ratio,
            ori_mask_mode=4,
            cmp_mask_mode=3,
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
        ctx.mark_non_differentiable(softmax_lse_TH)
        return output_THD, softmax_lse_TH.squeeze(0)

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
            cmp_kv=compressed_kv_SD,
            ori_sparse_indices=None,
            cmp_sparse_indices=compressed_indices_T1K,
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_ori_kv=cu_seqlens,
            cu_seqlens_cmp_kv=cu_seqlens_cmp,
            seqused_q=None,
            seqused_ori_kv=None,
            seqused_cmp_kv=None,
            cmp_residual_kv=residual,
            ori_topk_length=None,
            cmp_topk_length=None,
            sinks=attention_sink_H,
            metadata=metadata,
            softmax_scale=ctx.softmax_scale,
            ori_mask_mode=4,
            cmp_mask_mode=3,
            ori_win_left=ctx.metadata_kwargs["window_size"] - 1,
            ori_win_right=0,
            layout_q="TND",
            layout_kv="TND",
            cmp_ratio=ctx.metadata_kwargs["compress_ratio"],
        )
        grad_query, grad_original_kv, grad_compressed_kv, grad_sinks = gradients[:4]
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
        )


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
    topk = topk_indices_TK.size(-1)
    if topk == 0 or compressed_kv_SD.size(0) == 0:
        raise ValueError("SparseFlashMla CSA2 requires a non-empty compressed pool.")
    padded_topk = 512 if topk <= 512 else 1024
    if topk > padded_topk:
        raise ValueError("SparseFlashMla CSA2 supports at most 1024 indices.")
    if topk < padded_topk:
        topk_indices_TK = F.pad(topk_indices_TK, (0, padded_topk - topk), value=-1)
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
    )


class AscendCompressedSparseAttention2(CompressedSparseAttention2):
    """CSA2 using the fused window/compressed-KV attention forward and backward."""

    @dataclass(kw_only=True, slots=True)
    class Config(CompressedSparseAttention2.Config):
        pass

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self._backward_ratio_one_residual = False
        if config.compress_ratio == 1:
            name = get_device_name().upper().replace("-", "").replace(" ", "")
            # These CANN versions require an explicit zero residual only in backward.
            self._backward_ratio_one_residual = any(
                model in name for model in ("ASCEND910B", "ASCEND910C", "ASCEND910_93")
            )

    def _apply_aux_loss(
        self,
        aux_loss,
        q_THD,
        cmp_k_SD,
        cmp_topk_TK,
        topk_scores_TK,
        lse_TH,
        cu_seqlens,
        *,
        carrier,
        denominator,
        padding_mask_T,
        indexer_features,
    ) -> torch.Tensor:
        from torchtitan_ascend.overrides.deepseek_v4_1.indexer_loss import (
            AscendSparseIndexerLoss,
        )

        if isinstance(aux_loss, AscendSparseIndexerLoss):
            return aux_loss(
                q_THD,
                cmp_k_SD,
                cmp_topk_TK,
                topk_scores_TK,
                lse_TH,
                cu_seqlens,
                carrier=carrier,
                denominator=denominator,
                padding_mask_T=padding_mask_T,
                indexer_features=indexer_features,
            )
        return super()._apply_aux_loss(
            aux_loss,
            q_THD,
            cmp_k_SD,
            cmp_topk_TK,
            topk_scores_TK,
            lse_TH,
            cu_seqlens,
            carrier=carrier,
            denominator=denominator,
            padding_mask_T=padding_mask_T,
            indexer_features=indexer_features,
        )

    def _gather_attn(
        self,
        q_THD,
        swa_k_TD,
        cmp_k_SD,
        cmp_topk_TK,
        attn_sink,
        cu_seqlens,
        *,
        cu_seqlens_k=None,
        topk_scores_TK=None,
        aux_loss_denominator=None,
        padding_mask_T=None,
        indexer_features=None,
    ) -> torch.Tensor:
        if cu_seqlens is None or cu_seqlens_k is None:
            raise ValueError("SparseFlashMla CSA2 requires packed varlen metadata.")
        if q_THD.device.type != "npu" or q_THD.dtype not in (
            torch.bfloat16,
            torch.float16,
        ):
            raise ValueError("SparseFlashMla CSA2 requires BF16 or FP16 NPU tensors.")
        if q_THD.size(-1) != 512 or not 1 <= q_THD.size(1) <= 128:
            raise ValueError(
                "SparseFlashMla CSA2 requires head_dim=512 and 1..128 local heads."
            )
        if swa_k_TD.dtype != q_THD.dtype or cmp_k_SD.dtype != q_THD.dtype:
            raise ValueError("SparseFlashMla CSA2 requires matching Q/KV dtypes.")
        if cmp_topk_TK.dtype != torch.int32:
            raise ValueError("SparseFlashMla CSA2 requires INT32 Top-K indices.")

        with spmd.no_typecheck():
            aux_loss = self.aux_loss if self.training else None
            out_THD, lse_TH = _sparse_flash_mla(
                q_THD,
                swa_k_TD,
                cmp_k_SD,
                cmp_topk_TK,
                attn_sink,
                self.softmax_scale,
                self.compress_ratio,
                self.window_size,
                cu_seqlens,
                cu_seqlens_k,
                self._backward_ratio_one_residual,
            )
            if aux_loss is not None:
                assert topk_scores_TK is not None
                if aux_loss_denominator is None:
                    raise RuntimeError(
                        "SparseIndexerLoss requires aux_loss_denominator."
                    )
                out_THD = self._apply_aux_loss(
                    aux_loss,
                    q_THD.detach(),
                    cmp_k_SD.detach(),
                    cmp_topk_TK,
                    topk_scores_TK,
                    lse_TH.detach(),
                    cu_seqlens,
                    carrier=out_THD,
                    denominator=aux_loss_denominator,
                    padding_mask_T=padding_mask_T,
                    indexer_features=indexer_features,
                )
        if spmd.is_type_checking():
            spmd.assert_type(
                out_THD, spmd.get_local_type(q_THD), spmd.get_partition_spec(q_THD)
            )
        return out_THD


@override(
    target=CompressedSparseAttention2.Config,
    exact=True,
    description="Packed SparseFlashMla CSA2 with native indexer KL gradients",
)
def npu_csa_with_indexer_kl(
    config: CompressedSparseAttention2.Config,
) -> AscendCompressedSparseAttention2.Config:
    from torchtitan_ascend.overrides.deepseek_v4_1.indexer_loss import (
        derive_indexer_loss,
    )

    aux_loss = None if config.aux_loss is None else derive_indexer_loss(config.aux_loss)
    return derive(
        config,
        AscendCompressedSparseAttention2.Config,
        aux_loss=aux_loss,
    )


__all__ = [
    "AscendCompressedSparseAttention2",
    "npu_csa_with_indexer_kl",
]
