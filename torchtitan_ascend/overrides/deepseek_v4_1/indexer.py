# SPDX-License-Identifier: BSD-3-Clause
# Copyright 2026 Huawei Technologies Co., Ltd.
#
"""QuantLightningIndexer and QuantSparseLightningIndexer for CSA2."""

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torchtitan.config import derive, override
from torchtitan.models.deepseek_v4.compressor import compressed_cu_seqlens

from torchtitan_ascend.models.deepseek_v4_1.cp_plan import (
    make_segment_lengths,
    SegmentLengths,
)
from torchtitan_ascend.models.deepseek_v4_1.indexer import (
    _student_logits,
    FULL,
    REINDEX,
    Selector,
)

_MX_BLOCK_SIZE = 32
_MAX_CANDIDATE_BLOCKS = 2048

# T = packed tokens, L = document tokens, N = document compressed entries,
# H = indexer heads, D = indexer width, K = selected slots.


def _pack_mxfp4(value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    import torch_npu

    if value.shape[-1] != 128 or value.device.type != "npu":
        raise ValueError("MXFP4 lightning indexer requires NPU tensors with D=128.")
    data, scale = torch_npu.npu_dynamic_mx_quant(
        value.contiguous(),
        axis=-1,
        dst_type=torch_npu.float4_e2m1fn_x2,
        block_size=_MX_BLOCK_SIZE,
        round_mode="rint",
        scale_alg=2,
        dst_type_max=0.0,
    )
    return (
        data.view(torch.uint8)
        .reshape(*value.shape[:-1], value.shape[-1] // 2)
        .contiguous(),
        scale.view(torch.uint8)
        .reshape(*value.shape[:-1], value.shape[-1] // 64, 2)
        .contiguous(),
    )


def _make_paged_key(key_ND: torch.Tensor, page_size: int):
    if page_size <= 0 or page_size > 1024 or page_size % 16:
        raise ValueError("QLI page_size must be a multiple of 16 in [16, 1024].")
    key_length = key_ND.size(0)
    pages = math.ceil(key_length / page_size)
    padded = F.pad(key_ND.unsqueeze(0), (0, 0, 0, pages * page_size - key_length))
    paged = padded.reshape(pages, page_size, 1, 128)
    packed_key, key_scale = _pack_mxfp4(paged)
    block_table = torch.arange(pages, dtype=torch.int32, device=key_ND.device).reshape(
        1, pages
    )
    return packed_key, key_scale, block_table


def _pack_sparse_key(key: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    pages, page_size = key.shape[:2]
    return torch.cat(
        (
            key.reshape(pages, page_size // 8, 512),
            scale.reshape(pages, page_size // 8, 32),
        ),
        dim=-1,
    ).contiguous()


def _candidate_ids_from_mask(
    candidates_LN: torch.Tensor, block_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert document-local boolean blocks to the fixed QSLI representation."""
    length, key_length = candidates_LN.shape
    num_blocks = math.ceil(key_length / block_size)
    pad = -key_length % block_size
    padded = F.pad(candidates_LN, (0, pad), value=False) if pad else candidates_LN
    blocks_LB = padded.reshape(length, num_blocks, block_size).any(dim=-1)
    lengths = blocks_LB.sum(dim=-1, dtype=torch.int32).reshape(length, 1)
    if num_blocks > _MAX_CANDIDATE_BLOCKS and (lengths > _MAX_CANDIDATE_BLOCKS).any():
        raise ValueError(
            "QSLI supports at most 2048 selected candidate blocks per row."
        )
    ids_B = torch.arange(num_blocks, device=candidates_LN.device, dtype=torch.int32)
    ordered_LB = torch.where(blocks_LB, ids_B, num_blocks).sort(dim=-1).values
    ordered_LB = ordered_LB[:, :_MAX_CANDIDATE_BLOCKS]
    if ordered_LB.size(1) < _MAX_CANDIDATE_BLOCKS:
        ordered_LB = F.pad(
            ordered_LB,
            (0, _MAX_CANDIDATE_BLOCKS - ordered_LB.size(1)),
            value=num_blocks,
        )
    ordered_LB = ordered_LB.masked_fill(ordered_LB == num_blocks, -1)
    indices = ordered_LB.unsqueeze(1).int()
    return indices.contiguous(), lengths.contiguous()


def _mask_from_candidate_ids(
    candidates,
    lengths,
    *,
    num_queries: int,
    key_length: int,
    block_size: int,
) -> torch.Tensor:
    """Convert QLI block IDs to the model's document-local boolean mask."""
    num_blocks = math.ceil(key_length / block_size)
    ids = candidates.reshape(num_queries, -1).long()
    counts = lengths.reshape(num_queries, 1)
    valid = torch.lt(torch.arange(ids.size(1), device=ids.device).unsqueeze(0), counts)
    slots = torch.where(valid, ids.clamp_min(0).clamp_max(num_blocks - 1), num_blocks)
    selected = ids.new_zeros(num_queries, num_blocks + 1, dtype=torch.bool)
    selected.scatter_(1, slots, True)
    selected = selected[:, :num_blocks]
    return (
        selected.repeat_interleave(block_size, dim=-1)[:, :key_length]
        if key_length
        else selected.new_zeros(num_queries, 0)
    )


def _quant_select(
    query_LHD: torch.Tensor,
    key_ND: torch.Tensor,
    weights_LH: torch.Tensor,
    *,
    topk: int,
    compress_ratio: int,
    page_size: int,
    candidate_topk_blocks: int,
    candidate_block_size: int,
    candidate_mask: torch.Tensor | None,
    lengths: SegmentLengths,
):
    """Run one document through QLI or QSLI with document-local outputs."""
    length, num_heads, head_dim = query_LHD.shape
    key_length = key_ND.size(0)
    if (num_heads, head_dim) != (32, 128):
        raise ValueError("QLI/QSLI require indexer geometry 32x128.")
    if not 1 <= topk <= 8192:
        raise ValueError("QLI/QSLI require Top-K in [1, 8192].")
    packed_query, query_scale = _pack_mxfp4(query_LHD)
    packed_key, key_scale, block_table = _make_paged_key(key_ND, page_size)
    sequence_kwargs = dict(
        cu_seqlens_q=lengths.cu_q,
        seqused_q=lengths.used_q,
        seqused_k=lengths.used_k,
        cmp_residual_k=lengths.residual,
        max_seqlen_q=length,
        mask_mode=3,
        cmp_ratio=compress_ratio,
        layout_q="TND",
        layout_k="PA_BBND",
    )
    metadata_kwargs = dict(
        **sequence_kwargs,
        batch_size=1,
        max_seqlen_k=key_length,
        num_heads_q=32,
        num_heads_k=1,
        head_dim=128,
        topk=topk,
    )
    common_kwargs = dict(
        **sequence_kwargs,
        block_table=block_table,
        output_idx_offset=torch.zeros(
            length, 1, dtype=torch.int32, device=query_LHD.device
        ),
        return_value=False,
    )
    weights = weights_LH.float().contiguous()
    # The ``ops`` arena package (cannbot-dsl-ops 0.3.0) packages the QLI/QSLI
    # entry points and metadata builders; importing it lazily keeps module
    # import CPU-safe.
    from ops.quant_lightning_indexer import quant_lightning_indexer
    from ops.quant_lightning_indexer_metadata import quant_lightning_indexer_metadata
    from ops.quant_sparse_lightning_indexer import quant_sparse_lightning_indexer
    from ops.quant_sparse_lightning_indexer_metadata import (
        quant_sparse_lightning_indexer_metadata,
    )

    if candidate_mask is None:
        metadata = quant_lightning_indexer_metadata(
            **metadata_kwargs,
            candidate_topk_blocks=candidate_topk_blocks,
            candidate_block_size=candidate_block_size,
        )
        indices, _, candidates, candidate_lengths = quant_lightning_indexer(
            packed_query,
            packed_key,
            weights,
            query_scale,
            key_scale,
            topk=topk,
            quant_mode=1,
            candidate_topk_blocks=candidate_topk_blocks,
            candidate_block_size=candidate_block_size,
            metadata=metadata,
            **common_kwargs,
        )
        if candidate_topk_blocks <= 0:
            candidates = candidate_lengths = None
    else:
        candidate_indices, candidate_lengths = _candidate_ids_from_mask(
            candidate_mask, candidate_block_size
        )
        metadata = quant_sparse_lightning_indexer_metadata(
            candidate_lengths,
            **metadata_kwargs,
            quant_mode=1,
            candidate_block_size=candidate_block_size,
        )
        indices, _ = quant_sparse_lightning_indexer(
            packed_query,
            _pack_sparse_key(packed_key, key_scale),
            weights,
            query_scale,
            candidate_indices,
            candidate_lengths,
            descale_k=None,
            topk=topk,
            quant_mode=1,
            candidate_block_size=candidate_block_size,
            metadata=metadata,
            **common_kwargs,
        )
        candidates = candidate_lengths = None
    return indices.reshape(length, topk), candidates, candidate_lengths


class AscendSelector(Selector):
    """Use quantized selection while retaining full-precision student logits."""

    @dataclass(kw_only=True, slots=True)
    class Config(Selector.Config):
        page_size: int = 128

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self.page_size = config.page_size
        if (self.num_index_heads, self.index_head_dim) != (32, 128):
            raise ValueError("QLI/QSLI require indexer geometry 32x128.")
        if self.index_topk != 512 or self.page_size not in (64, 128):
            raise ValueError(
                "QLI/QSLI require index_topk=512 and PA page_size=64 or 128."
            )
        if self.has_candidate_pool and self.candidate_block_size != 8:
            raise ValueError("QLI/QSLI require candidate_block_size=8.")

    def forward(
        self,
        idx_q: torch.Tensor,
        idx_k: torch.Tensor | dict[int, torch.Tensor],
        weights: torch.Tensor,
        attention_metadata,
        *,
        candidates: torch.Tensor | None = None,
    ):
        if isinstance(idx_k, dict):
            return super().forward(
                idx_q, idx_k, weights, attention_metadata, candidates=candidates
            )
        if attention_metadata is None:
            raise ValueError("QLI/QSLI require packed varlen metadata.")
        return self._quant_forward(
            idx_q, idx_k, weights, attention_metadata, candidates
        )

    def _select_cross_doc_segment(
        self,
        idx_q: torch.Tensor,
        weights: torch.Tensor,
        bank: torch.Tensor,
        meta,
        seg,
        candidates: torch.Tensor | None,
        cursor: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        ratio = self.compress_ratio
        seg_len = seg.q_hi - seg.q_lo
        rows = seg.q_hi // ratio
        q_seg = idx_q[cursor : cursor + seg_len]
        w_seg = weights[cursor : cursor + seg_len]
        cand_seg = None
        if candidates is not None:
            cand_seg = candidates[cursor : cursor + seg_len, :rows]
            if cand_seg.size(1) < rows:
                cand_seg = F.pad(cand_seg, (0, rows - cand_seg.size(1)))
        lengths = meta.segment_lengths(seg, ratio, q_seg.device)
        produce_candidates = self.mode is FULL and self.has_candidate_pool
        consume_candidates = self.mode is REINDEX and self.has_candidate_pool
        if consume_candidates and cand_seg is None:
            raise AssertionError(
                "A Reindex Mode indexer with a candidate pool requires the "
                "candidate source's mask."
            )
        topk = min(self.index_topk, rows)
        selected, cand_out = self._quant_select_segment(
            q_seg,
            bank[:rows],
            w_seg,
            lengths,
            cand_seg,
            topk=topk,
            produce_candidates=produce_candidates,
            consume_candidates=consume_candidates,
        )
        scores = _student_logits(
            q_seg,
            bank[:rows],
            w_seg,
            selected,
            None,
            self.compress_ratio,
        )
        return selected, scores, cand_out

    def _quant_select_segment(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        weights: torch.Tensor,
        lengths: SegmentLengths,
        candidate_mask: torch.Tensor | None,
        *,
        topk: int,
        produce_candidates: bool,
        consume_candidates: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        length = query.size(0)
        key_length = key.size(0)
        if topk == 0:
            return key.new_empty((length, 0), dtype=torch.int32), None
        if key_length == 0:
            return key.new_full((length, topk), -1, dtype=torch.int32), None
        selected, block_ids, block_lengths = _quant_select(
            query,
            key,
            weights,
            topk=self.index_topk,
            compress_ratio=self.compress_ratio,
            page_size=self.page_size,
            candidate_topk_blocks=(
                self.candidate_topk_blocks if produce_candidates else -1
            ),
            candidate_block_size=(
                self.candidate_block_size if self.has_candidate_pool else -1
            ),
            candidate_mask=candidate_mask if consume_candidates else None,
            lengths=lengths,
        )
        selected = selected.sort(dim=-1, descending=True).values
        if selected.size(-1) > topk:
            selected = selected[:, :topk]
        cand_out = (
            _mask_from_candidate_ids(
                block_ids,
                block_lengths,
                num_queries=length,
                key_length=key_length,
                block_size=self.candidate_block_size,
            )
            if produce_candidates
            else None
        )
        return selected, cand_out

    def _quant_forward(self, idx_q, idx_k, weights, attention_metadata, candidates):
        cu_seqlens = attention_metadata.cu_seq_q
        cu_seqlens_k = compressed_cu_seqlens(cu_seqlens, self.compress_ratio)
        topk = min(
            self.index_topk,
            attention_metadata.max_k // self.compress_ratio,
            idx_k.size(0),
        )
        produce_candidates = self.mode is FULL and self.has_candidate_pool
        consume_candidates = self.mode is REINDEX and self.has_candidate_pool
        if consume_candidates:
            assert candidates is not None, (
                "A Reindex Mode indexer with a candidate pool requires the "
                "candidate source's mask."
            )
        if produce_candidates and candidates is None:
            candidates = torch.zeros(
                idx_q.size(0), idx_k.size(0), dtype=torch.bool, device=idx_q.device
            )
        q_bounds = cu_seqlens.tolist()
        k_bounds = cu_seqlens_k.tolist()
        selected_rows = []
        for doc in range(len(q_bounds) - 1):
            query_start, query_end = q_bounds[doc], q_bounds[doc + 1]
            key_start, key_end = k_bounds[doc], k_bounds[doc + 1]
            length = query_end - query_start
            key_length = key_end - key_start
            if length == 0:
                continue
            lengths = make_segment_lengths(
                length,
                key_length,
                None if self.compress_ratio == 1 else length % self.compress_ratio,
                idx_q.device,
                with_cu_k=False,
            )
            candidate_mask = (
                candidates[query_start:query_end, key_start:key_end]
                if consume_candidates
                else None
            )
            selected, cand_out = self._quant_select_segment(
                idx_q[query_start:query_end],
                idx_k[key_start:key_end],
                weights[query_start:query_end],
                lengths,
                candidate_mask,
                topk=topk,
                produce_candidates=produce_candidates,
                consume_candidates=consume_candidates,
            )
            selected_rows.append(selected)
            if produce_candidates and cand_out is not None:
                candidates[query_start:query_end, key_start:key_end] = cand_out
        topk_indices = (
            torch.cat(selected_rows)
            if selected_rows
            else idx_k.new_empty(0, topk, dtype=torch.int32)
        )
        scores = _student_logits(
            idx_q,
            idx_k,
            weights,
            topk_indices,
            cu_seqlens,
            self.compress_ratio,
        )
        return topk_indices, scores, candidates


@override(
    target=Selector.Config,
    exact=True,
    description="Ascend QLI/QSLI selection with full-precision student logits",
)
def npu_quant_lightning_indexer(config: Selector.Config) -> AscendSelector.Config:
    return derive(config, AscendSelector.Config)


__all__ = [
    "AscendSelector",
    "npu_quant_lightning_indexer",
]
