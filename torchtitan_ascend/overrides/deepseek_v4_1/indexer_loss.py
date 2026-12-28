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

from torchtitan_ascend.models.deepseek_v4_1.cp_attention import CPSparseIndexerLoss
from torchtitan_ascend.models.deepseek_v4_1.cp_plan import (
    _segment_slice,
    DeepSeekV41CPMetadata,
    SegmentLengths,
)
from torchtitan_ascend.models.deepseek_v4_1.indexer import IndexerFeatures, IndexerKey

_MAX_Q_REF: weakref.ReferenceType | None = None
_MAX_Q: int | None = None
_MAX_K_REF: weakref.ReferenceType | None = None
_MAX_K: int | None = None


def _tp_sum_reduce(tensor: torch.Tensor) -> torch.Tensor:
    """Sum per-head partial scores along TP with an explicit wait."""
    group = spmd_mesh_group("tp")
    if group is None:
        return tensor
    return wait_tensor(all_reduce(tensor, "sum", group))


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


def _indexer_gradient_kernel(
    query: torch.Tensor,
    key: torch.Tensor,
    weights: torch.Tensor,
    indices: torch.Tensor,
    target: torch.Tensor,
    ratio: int,
    row_valid: torch.Tensor | None,
    residual: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from cann_ops_transformer import ops

    batch, length, heads, dim = query.shape
    attrs = dict(
        cmp_residual_k=residual,
        layout_q="BSND",
        layout_k="BSND",
        mask_mode=3,
        cmp_ratio=ratio,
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
    grad_query, grad_key, grad_weights, _ = ops.sparse_lightning_indexer_kl_loss_grad(
        query,
        key,
        weights,
        indices,
        target,
        metadata=metadata,
        **attrs,
    )
    if row_valid is not None:
        grad_query = torch.where(
            row_valid[..., None, None], grad_query, grad_query.new_zeros(())
        )
        grad_weights = torch.where(
            row_valid[..., None], grad_weights, grad_weights.new_zeros(())
        )
    return grad_query, grad_key, grad_weights


class _IndexerGradient(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, query, key, weights, indices, target, ratio, row_valid, residual_k
    ):
        ctx.save_for_backward(query, key, weights, indices, target)
        ctx.ratio = ratio
        ctx.row_valid = row_valid
        ctx.residual_k = residual_k
        return query.new_zeros((), dtype=torch.float32)

    @staticmethod
    def backward(ctx, scale):
        query, key, weights, indices, target = ctx.saved_tensors
        residual = indices.new_full((query.size(0),), ctx.residual_k)
        grad_query, grad_key, grad_weights = _indexer_gradient_kernel(
            query,
            key,
            weights,
            indices,
            target,
            ctx.ratio,
            ctx.row_valid,
            residual,
        )
        return (
            grad_query * scale,
            grad_key * scale,
            grad_weights * scale,
            None,
            None,
            None,
            None,
            None,
        )


def _indexer_gradient_scalar(
    query_THD: torch.Tensor,
    key_ND: torch.Tensor,
    weights_TH: torch.Tensor,
    indices_TK: torch.Tensor,
    target_TK: torch.Tensor,
    ratio: int,
    row_valid: torch.Tensor | None,
    residual_k: int,
) -> torch.Tensor:
    return _IndexerGradient.apply(
        query_THD.unsqueeze(0).bfloat16().contiguous(),
        key_ND.unsqueeze(0).unsqueeze(2).bfloat16().contiguous(),
        weights_TH.unsqueeze(0).float().contiguous(),
        indices_TK.unsqueeze(0).unsqueeze(2).contiguous(),
        target_TK.unsqueeze(0).unsqueeze(2).contiguous(),
        ratio,
        row_valid,
        residual_k,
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
    return _indexer_gradient_scalar(
        query_THD,
        key_ND,
        weights_TH,
        indices_TK,
        target_TK,
        ratio,
        None,
        query_THD.size(0) % ratio,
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


def _native_softmax_l1_norm_cp(
    q_THD: torch.Tensor,
    cmp_k_SD: torch.Tensor,
    attn_lse_TH: torch.Tensor,
    topk_indices_TK: torch.Tensor,
    *,
    seg_len: int,
    rows: int,
    lengths: SegmentLengths,
    ratio: int,
    softmax_scale: float,
) -> torch.Tensor:
    """CP segment teacher without prefix zero padding (mask_mode=0)."""
    from cann_ops_transformer import ops

    cu_q = lengths.cu_q
    cu_k = lengths.cu_k
    assert cu_k is not None
    residual = lengths.residual
    topk_length = (
        (topk_indices_TK >= 0).sum(dim=-1, keepdim=True).to(torch.int32).contiguous()
    )
    attrs = dict(
        cu_seqlens_q=cu_q,
        cu_seqlens_k=cu_k,
        cmp_residual_k=residual,
        layout_q="TND",
        layout_k="TND",
        mask_mode=0,
        cmp_ratio=ratio,
    )
    metadata = ops.sparse_flash_mla_softmax_l1_norm_metadata(
        q_THD.size(1),
        1,
        q_THD.size(-1),
        topk_length=topk_length,
        batch_size=1,
        max_seqlen_q=seg_len,
        max_seqlen_k=rows,
        topk=topk_indices_TK.size(-1),
        **attrs,
    )
    p_TK = ops.sparse_flash_mla_softmax_l1_norm(
        q_THD,
        cmp_k_SD.unsqueeze(1),
        attn_lse_TH.unsqueeze(0),
        sparse_indices=topk_indices_TK.int().unsqueeze(1).contiguous(),
        topk_length=topk_length,
        metadata=metadata,
        softmax_scale=softmax_scale,
        **attrs,
    ).squeeze(1)
    return p_TK.masked_fill(topk_indices_TK < 0, 0.0)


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

    def _local_teacher(
        self,
        q_THD: torch.Tensor,
        cmp_k_SD: IndexerKey,
        topk_indices_TK: torch.Tensor,
        attn_lse_TH: torch.Tensor,
        cu_seqlens,
    ) -> torch.Tensor:
        if not isinstance(cmp_k_SD, torch.Tensor):
            raise ValueError("SLIG requires packed indexer key tensor features.")
        if cu_seqlens is None or not isinstance(cu_seqlens, torch.Tensor):
            raise ValueError("SLIG requires packed document boundaries.")
        if q_THD.size(1) * spmd_mesh_size("tp") != self.num_heads:
            raise ValueError(
                "Teacher expects TP * local query heads to equal num_heads."
            )
        return _native_softmax_l1_norm(
            q_THD,
            cmp_k_SD,
            attn_lse_TH,
            topk_indices_TK,
            cu_seqlens,
            ratio=self.compress_ratio,
            softmax_scale=self.softmax_scale,
        )

    def _native_indexer_sum(
        self,
        idx_q: torch.Tensor,
        idx_k: IndexerKey,
        idx_w: torch.Tensor,
        indices_TK: torch.Tensor,
        target_TK: torch.Tensor,
        cu_seqlens,
    ) -> torch.Tensor:
        if not isinstance(idx_k, torch.Tensor):
            raise ValueError("SLIG requires packed indexer key tensor features.")
        if cu_seqlens is None or not isinstance(cu_seqlens, torch.Tensor):
            raise ValueError("SLIG requires packed document boundaries.")
        cu_seqlens_k = compressed_cu_seqlens(cu_seqlens, self.compress_ratio)
        q_bounds = cu_seqlens.tolist()
        k_bounds = cu_seqlens_k.tolist()
        gradient_terms = []
        for doc in range(len(q_bounds) - 1):
            query_start, query_end = q_bounds[doc], q_bounds[doc + 1]
            key_start, key_end = k_bounds[doc], k_bounds[doc + 1]
            if query_start == query_end or key_start == key_end:
                continue
            gradient_terms.append(
                _native_gradient(
                    idx_q[query_start:query_end],
                    idx_k[key_start:key_end],
                    idx_w[query_start:query_end],
                    indices_TK[query_start:query_end].int(),
                    target_TK[query_start:query_end].float(),
                    self.compress_ratio,
                )
            )
        return (
            torch.stack(gradient_terms).sum()
            if gradient_terms
            else target_TK.new_zeros(())
        )

    def forward(
        self,
        q_THD: torch.Tensor,
        cmp_k_SD: IndexerKey,
        topk_indices_TK: torch.Tensor,
        topk_scores_TK: torch.Tensor,
        attn_lse_TH: torch.Tensor,
        cu_seqlens,
        *,
        padding_mask_T: torch.Tensor | None = None,
        carrier: torch.Tensor,
        denominator: torch.Tensor,
        indexer_features: IndexerFeatures | None = None,
    ) -> torch.Tensor:
        """Distill the fused teacher into ``carrier`` with native SLIG gradients."""
        if not topk_scores_TK.numel():
            return carrier
        if indexer_features is None:
            raise ValueError(
                "SLIG requires explicit IndexerFeatures from HierarchicalIndexer."
            )
        idx_q = indexer_features.query
        idx_k = indexer_features.key
        idx_w = indexer_features.weights
        if idx_q.shape[-2:] != (32, 128) or topk_indices_TK.size(-1) > 1024:
            raise ValueError("SLIG requires 32x128 indexer features and Top-K <= 1024.")

        with torch.no_grad():
            p_TK = self._local_teacher(
                q_THD,
                cmp_k_SD,
                topk_indices_TK,
                attn_lse_TH,
                cu_seqlens,
            )
            if padding_mask_T is not None:
                p_TK = p_TK.masked_fill(padding_mask_T[:, None], 0.0)
            p_TK = _tp_sum_reduce(p_TK)
            tiny = torch.finfo(torch.float32).tiny
            target_TK = p_TK / torch.clamp_min(p_TK.sum(dim=-1, keepdim=True), tiny)
            slot_valid_TK = torch.isfinite(topk_scores_TK)
            if padding_mask_T is not None:
                slot_valid_TK = torch.where(
                    padding_mask_T[:, None], False, slot_valid_TK
                )
            raw_sum = self._logged_kl(
                p_TK, target_TK, topk_scores_TK.float(), slot_valid_TK
            ).sum()
        native_sum = self._native_indexer_sum(
            idx_q,
            idx_k,
            idx_w,
            topk_indices_TK,
            target_TK.float(),
            cu_seqlens,
        )
        raw_sum = raw_sum.detach() + native_sum / spmd_mesh_size("tp")
        return self.inject(raw_sum, carrier=carrier, denominator=denominator)


def _cross_doc_native_gradient(
    query_THD: torch.Tensor,
    key_ND: torch.Tensor,
    weights_TH: torch.Tensor,
    indices_TK: torch.Tensor,
    target_TK: torch.Tensor,
    ratio: int,
    q_hi: int,
) -> torch.Tensor:
    """Return a zero scalar carrying the per-document SLIG student gradient."""
    row_valid = indices_TK.ge(0).any(dim=-1).unsqueeze(0)
    return _indexer_gradient_scalar(
        query_THD,
        key_ND,
        weights_TH,
        indices_TK,
        target_TK,
        ratio,
        row_valid,
        q_hi % ratio,
    )


class AscendCPSparseIndexerLoss(AscendSparseIndexerLoss, CPSparseIndexerLoss):
    """Cross-document fused teacher and SLIG student loss."""

    @dataclass(kw_only=True, slots=True)
    class Config(AscendSparseIndexerLoss.Config, CPSparseIndexerLoss.Config):
        pass

    def _local_teacher(
        self,
        q_THD: torch.Tensor,
        cmp_k_SD: IndexerKey,
        topk_indices_TK: torch.Tensor,
        attn_lse_TH: torch.Tensor,
        cu_seqlens,
    ) -> torch.Tensor:
        if not isinstance(cu_seqlens, DeepSeekV41CPMetadata):
            raise ValueError(
                "Cross-document indexer loss requires DeepSeekV41CPMetadata."
            )
        if not isinstance(cmp_k_SD, dict):
            raise ValueError(
                "Cross-document SLIG requires per-document compressed key banks."
            )
        ratio = self.compress_ratio
        targets = []
        for seg in cu_seqlens.segments:
            sl = _segment_slice(cu_seqlens, seg)
            seg_len = seg.q_hi - seg.q_lo
            rows = seg.q_hi // ratio
            bank = cmp_k_SD[seg.doc_id]
            if bank.size(0) < rows:
                raise ValueError(
                    "Cross-document indexer bank is shorter than q_hi // ratio."
                )
            q_seg = q_THD[sl]
            lse_seg = attn_lse_TH[sl]
            indices_seg = topk_indices_TK[sl]
            lengths = cu_seqlens.segment_lengths(seg, ratio, q_seg.device)
            p_TK = _native_softmax_l1_norm_cp(
                q_seg,
                bank[:rows],
                lse_seg,
                indices_seg,
                seg_len=seg_len,
                rows=rows,
                lengths=lengths,
                ratio=ratio,
                softmax_scale=self.softmax_scale,
            )
            targets.append(p_TK)
        return torch.cat(targets) if targets else q_THD.new_zeros((0, 0))

    def _native_indexer_sum(
        self,
        idx_q: torch.Tensor,
        idx_k: IndexerKey,
        idx_w: torch.Tensor,
        indices_TK: torch.Tensor,
        target_TK: torch.Tensor,
        cu_seqlens,
    ) -> torch.Tensor:
        if not isinstance(cu_seqlens, DeepSeekV41CPMetadata):
            raise ValueError("Cross-document SLIG requires DeepSeekV41CPMetadata.")
        if not isinstance(idx_k, dict):
            raise ValueError(
                "Cross-document SLIG requires per-document indexer key banks."
            )
        terms = []
        for seg in cu_seqlens.segments:
            sl = _segment_slice(cu_seqlens, seg)
            rows = seg.q_hi // self.compress_ratio
            bank = idx_k[seg.doc_id]
            assert bank.size(0) >= rows
            terms.append(
                _cross_doc_native_gradient(
                    idx_q[sl],
                    bank[:rows],
                    idx_w[sl],
                    indices_TK[sl].int(),
                    target_TK[sl],
                    self.compress_ratio,
                    seg.q_hi,
                )
            )
        return torch.stack(terms).sum() if terms else target_TK.new_zeros(())


def derive_indexer_loss(
    config: SparseIndexerLoss.Config,
) -> AscendSparseIndexerLoss.Config:
    if isinstance(config, AscendCPSparseIndexerLoss.Config):
        return config
    if isinstance(config, CPSparseIndexerLoss.Config):
        return derive(config, AscendCPSparseIndexerLoss.Config)
    return derive(config, AscendSparseIndexerLoss.Config)


__all__ = [
    "AscendCPSparseIndexerLoss",
    "AscendSparseIndexerLoss",
    "derive_indexer_loss",
]
