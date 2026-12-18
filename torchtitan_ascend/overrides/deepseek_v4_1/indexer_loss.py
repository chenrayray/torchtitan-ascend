# SPDX-License-Identifier: BSD-3-Clause
# Copyright 2026 Huawei Technologies Co., Ltd.
#
"""Native indexer KL loss kernels for DeepSeek V4.1."""

import weakref
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torch.distributed._functional_collectives import all_reduce, wait_tensor
from torchtitan.config import derive
from torchtitan.distributed.spmd_types import spmd_mesh_group, spmd_mesh_size
from torchtitan.models.deepseek_v4.compressor import (
    compressed_cu_seqlens,
    SparseIndexerLoss,
)

from torchtitan_ascend.overrides.deepseek_v4_1.indexer import _INDEXER_FEATURES_ATTR

_MAX_Q_REF: weakref.ReferenceType | None = None
_MAX_Q: int | None = None
_MAX_K_REF: weakref.ReferenceType | None = None
_MAX_K: int | None = None


def _max_seqlens(
    cu_seqlens: torch.Tensor, cu_seqlens_cmp: torch.Tensor
) -> tuple[int, int]:
    global _MAX_Q_REF, _MAX_Q, _MAX_K_REF, _MAX_K
    max_q = _MAX_Q
    max_k_cmp = _MAX_K
    if _MAX_Q_REF is None or _MAX_Q_REF() is not cu_seqlens or max_q is None:
        max_q = int(torch.diff(cu_seqlens).max().item())
        _MAX_Q_REF = weakref.ref(cu_seqlens)
        _MAX_Q = max_q
    if _MAX_K_REF is None or _MAX_K_REF() is not cu_seqlens_cmp or max_k_cmp is None:
        max_k_cmp = int(torch.diff(cu_seqlens_cmp).max().item())
        _MAX_K_REF = weakref.ref(cu_seqlens_cmp)
        _MAX_K = max_k_cmp
    return max_q, max_k_cmp


class _IndexerGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, key, weights, indices, target, ratio):
        ctx.save_for_backward(query, key, weights, indices, target)
        ctx.ratio = ratio
        return query.new_zeros((), dtype=torch.float32)

    @staticmethod
    def backward(ctx, scale):
        from cann_ops_transformer import ops

        query, key, weights, indices, target = ctx.saved_tensors
        batch, length, heads, dim = query.shape
        residual = indices.new_full((batch,), length % ctx.ratio)
        attrs = dict(
            cmp_residual_k=residual,
            layout_q="BSND",
            layout_k="BSND",
            mask_mode=3,
            cmp_ratio=ctx.ratio,
        )
        metadata = ops.sparse_lightning_indexer_kl_loss_grad_metadata(
            heads,
            1,
            dim,
            batch_size=batch,
            max_seqlen_q=length,
            max_seqlen_k=key.size(1),
            topk=indices.size(-1),
            **attrs,
        )
        (
            grad_query,
            grad_key,
            grad_weights,
            _,
        ) = ops.sparse_lightning_indexer_kl_loss_grad(
            query,
            key,
            weights,
            indices,
            target,
            metadata=metadata,
            **attrs,
        )
        return (
            grad_query * scale,
            grad_key * scale,
            grad_weights * scale,
            None,
            None,
            None,
        )


def _native_gradient(
    query_THD: torch.Tensor,
    key_ND: torch.Tensor,
    weights_TH: torch.Tensor,
    indices_TK: torch.Tensor,
    target_TK: torch.Tensor,
    ratio: int,
) -> torch.Tensor:
    """Return a zero scalar carrying the selected student KL gradient."""
    return _IndexerGradient.apply(
        query_THD.unsqueeze(0).bfloat16().contiguous(),
        key_ND.unsqueeze(0).unsqueeze(2).bfloat16().contiguous(),
        weights_TH.unsqueeze(0).float().contiguous(),
        indices_TK.unsqueeze(0).unsqueeze(2).contiguous(),
        target_TK.unsqueeze(0).unsqueeze(2).contiguous(),
        ratio,
    )


def _native_softmax_l1_norm(
    q_THD: torch.Tensor,
    cmp_k_SD: torch.Tensor,
    attn_lse_TH: torch.Tensor,
    topk_indices_TK: torch.Tensor,
    cu_seqlens: torch.Tensor,
    *,
    ratio: int,
    softmax_scale: float,
) -> torch.Tensor:
    """Head-summed ``exp(qk * softmax_scale - attn_lse)`` over the selected
    compressed slots as fp32 ``[T, K]``, from ``SparseFlashMlaSoftmaxL1Norm``.

    ``H`` is the local main-attention head count of ``q_THD``/``attn_lse_TH``.
    ``topk_indices_TK`` holds document-local compressed-entry indices with -1
    in unusable slots, exactly as the Selector emits them; the kernel adds the
    per-document pool base itself.
    """
    from cann_ops_transformer import ops

    sequence_lengths = torch.diff(cu_seqlens)
    cu_seqlens_k = compressed_cu_seqlens(cu_seqlens, ratio)
    residual = (
        None if ratio == 1 else torch.remainder(sequence_lengths, ratio).to(torch.int32)
    )
    attrs = dict(
        cu_seqlens_q=cu_seqlens,
        cu_seqlens_k=cu_seqlens_k,
        cmp_residual_k=residual,
        layout_q="TND",
        layout_k="TND",
        mask_mode=3,
        cmp_ratio=ratio,
    )
    max_q, max_k_cmp = _max_seqlens(cu_seqlens, cu_seqlens_k)
    metadata = ops.sparse_flash_mla_softmax_l1_norm_metadata(
        q_THD.size(1),
        1,
        q_THD.size(-1),
        batch_size=cu_seqlens.numel() - 1,
        max_seqlen_q=max_q,
        max_seqlen_k=max_k_cmp,
        topk=topk_indices_TK.size(-1),
        **attrs,
    )
    sparse_indices_T1K = topk_indices_TK.int().unsqueeze(1).contiguous()
    p_TK = ops.sparse_flash_mla_softmax_l1_norm(
        q_THD,
        cmp_k_SD.unsqueeze(1),
        attn_lse_TH.unsqueeze(0),
        sparse_indices=sparse_indices_T1K,
        metadata=metadata,
        softmax_scale=softmax_scale,
        **attrs,
    )
    return p_TK.squeeze(1)


class AscendSparseIndexerLoss(SparseIndexerLoss):
    """Fused teacher target and native student gradients, plus an optional
    CANN scalar KL metric.
    """

    if TYPE_CHECKING:
        compress_ratio: int
        num_heads: int
        softmax_scale: float
        _logged_kl: Callable[..., torch.Tensor]
        inject: Callable[..., torch.Tensor]

    @dataclass(kw_only=True, slots=True)
    class Config(SparseIndexerLoss.Config):
        def __post_init__(self) -> None:
            SparseIndexerLoss.Config.__post_init__(self)
            if self.mass_weighted:
                raise ValueError("SLIG supports only unweighted SparseIndexerLoss.")

        if TYPE_CHECKING:
            mass_weighted: bool = False

    def _fused_teacher(
        self,
        q_THD: torch.Tensor,
        cmp_k_SD: torch.Tensor,
        topk_indices_TK: torch.Tensor,
        attn_lse_TH: torch.Tensor,
        cu_seqlens: torch.Tensor,
        padding_mask_T: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if q_THD.size(1) * spmd_mesh_size("tp") != self.num_heads:
            raise ValueError(
                "Teacher expects TP * local query heads to equal num_heads."
            )
        p_TK = _native_softmax_l1_norm(
            q_THD,
            cmp_k_SD,
            attn_lse_TH,
            topk_indices_TK,
            cu_seqlens,
            ratio=self.compress_ratio,
            softmax_scale=self.softmax_scale,
        )
        if padding_mask_T is not None:
            p_TK = p_TK.masked_fill(padding_mask_T[:, None], 0.0)
        return self._tp_reduce_sum(p_TK)

    def _tp_reduce_sum(self, p_TK: torch.Tensor) -> torch.Tensor:
        """Reduce the per-rank teacher sums across TP with an explicit wait."""
        group = spmd_mesh_group("tp")
        if group is None:
            return p_TK
        return wait_tensor(all_reduce(p_TK, "sum", group))

    def forward(
        self,
        # The fused teacher consumes the TP-sharded query, the compressed keys,
        # the selected slots and the main attention's LSE.
        q_THD: torch.Tensor,
        cmp_k_SD: torch.Tensor,
        topk_indices_TK: torch.Tensor,
        topk_scores_TK: torch.Tensor,
        attn_lse_TH: torch.Tensor,
        cu_seqlens: torch.Tensor | None,
        *,
        padding_mask_T: torch.Tensor | None = None,
        carrier: torch.Tensor,
        denominator: torch.Tensor,
    ) -> torch.Tensor:
        """Distill the fused teacher into ``carrier`` with native SLIG gradients."""
        if not topk_scores_TK.numel():
            return carrier
        if cu_seqlens is None:
            raise ValueError("SLIG requires packed document boundaries.")
        try:
            idx_q, idx_k, idx_w = getattr(topk_indices_TK, _INDEXER_FEATURES_ATTR)
        except AttributeError as error:
            raise ValueError(
                "SLIG requires the matching DeepSeek V4.1 selector override."
            ) from error
        if idx_q.shape[-2:] != (32, 128) or topk_indices_TK.size(-1) > 1024:
            raise ValueError("SLIG requires 32x128 indexer features and Top-K <= 1024.")

        p_TK = self._fused_teacher(
            q_THD,
            cmp_k_SD,
            topk_indices_TK,
            attn_lse_TH,
            cu_seqlens,
            padding_mask_T,
        )
        target_TK = p_TK / torch.clamp_min(
            p_TK.sum(dim=-1, keepdim=True), torch.finfo(torch.float32).tiny
        )
        slot_valid_TK = torch.isfinite(topk_scores_TK)
        if padding_mask_T is not None:
            slot_valid_TK = torch.where(padding_mask_T[:, None], False, slot_valid_TK)
        with torch.no_grad():
            raw_sum = self._logged_kl(
                p_TK, target_TK, topk_scores_TK.float(), slot_valid_TK
            ).sum()

        native_indices_TK = topk_indices_TK
        if padding_mask_T is not None:
            native_indices_TK = native_indices_TK.masked_fill(
                padding_mask_T[:, None], -1
            )
        cu_seqlens_k = compressed_cu_seqlens(cu_seqlens, self.compress_ratio)
        gradient_terms = []
        for doc in range(cu_seqlens.numel() - 1):
            query_start = int(cu_seqlens[doc])
            query_end = int(cu_seqlens[doc + 1])
            key_start = int(cu_seqlens_k[doc])
            key_end = int(cu_seqlens_k[doc + 1])
            if query_start == query_end or key_start == key_end:
                continue
            gradient_terms.append(
                _native_gradient(
                    idx_q[query_start:query_end],
                    idx_k[key_start:key_end],
                    idx_w[query_start:query_end],
                    native_indices_TK[query_start:query_end].int(),
                    target_TK[query_start:query_end].float(),
                    self.compress_ratio,
                )
            )
        native_sum = (
            torch.stack(gradient_terms).sum()
            if gradient_terms
            else raw_sum.new_zeros(())
        )
        raw_sum = raw_sum.detach() + native_sum / spmd_mesh_size("tp")
        return self.inject(raw_sum, carrier=carrier, denominator=denominator)


def derive_indexer_loss(
    config: SparseIndexerLoss.Config,
) -> AscendSparseIndexerLoss.Config:
    return derive(config, AscendSparseIndexerLoss.Config)


__all__ = ["AscendSparseIndexerLoss", "derive_indexer_loss"]
