# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This code is based on the DeepSeekV4 implementations from the DeepSeek AI team.
# https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro
#
# Modification points:
# 1. Add FULL/REINDEX/REUSE hierarchical indexer modes;
# 2. Add an eager candidate-aware selector and differentiable student scores;
# 3. Support packed documents and reuse upstream compressed gather helpers.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Hierarchical sparse indexer for DeepSeek V4.1 (CSA2).

Inherits upstream V4's :class:`Indexer` for the projection side (query
projection ``wq_b``, per-head ``weights_proj``, RoPE), and overrides the rest
for V4.1's cross-layer design. Where V4's indexer is per-layer and self-contained
(each one owns a compressor and hands ``(idx_q, idx_k, idx_w)`` to the CSA,
which selects), V4.1's indexer is hierarchical across CSA2's three static
modes:

- ``FULL`` owns the compressed KV and projects its own index keys from the
  compressor latent, then scores and selects.
- ``REINDEX`` rescores the shared index keys with its own query.
- ``REUSE`` carries the shared top-k forward without computing anything.

Without a candidate pool, ``Selector`` uses V4's ``InnerIndexer``. Candidate
pools require per-document masking before the local top-k selection.

Shape suffixes: ``T`` = packed tokens, ``H`` = index heads, ``Di`` = index head
dim, ``N`` = compressed pool size, ``K`` = selected slots.
"""

from dataclasses import dataclass
from enum import StrEnum
from types import SimpleNamespace
from typing import Any, cast, NamedTuple, TYPE_CHECKING

import torch
import torch.nn.functional as F
import torch_remat as remat

from torchtitan.models.base.module import Module
from torchtitan.models.common.linear import Linear
from torchtitan.models.common.nn_modules import RMSNorm
from torchtitan.models.common.rope import RoPE
from torchtitan.models.deepseek_v4.attention import (
    DeepSeekV4CompressedSparseAttentionMetadata,
)
from torchtitan.models.deepseek_v4.compressor import (
    compressed_cu_seqlens,
    compressed_gather_indices,
    Indexer,
    InnerIndexer,
)

if TYPE_CHECKING:
    from torchtitan.models.common.attention import VarlenAttentionMetadata


if TYPE_CHECKING:
    from torchtitan.models.base.sharding import ShardingConfig


class IndexerMode(StrEnum):
    """CSA2's static per-layer modes."""

    FULL = "full"
    REINDEX = "reindex"
    REUSE = "reuse"


FULL = IndexerMode.FULL
REINDEX = IndexerMode.REINDEX
REUSE = IndexerMode.REUSE


IndexerKey = torch.Tensor | dict[int, torch.Tensor]


class IndexerFeatures(NamedTuple):
    """Projected indexer tensors passed explicitly to fused KL loss kernels."""

    query: torch.Tensor
    key: IndexerKey
    weights: torch.Tensor


def _document_intervals(
    cu_seqlens: torch.Tensor, cu_seqlens_k: torch.Tensor, *, num_tokens: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(pool_start, pool_end, local)`` per query: its own document's packed
    compressed-entry interval, and its position inside that document.
    """
    positions = torch.arange(num_tokens, device=cu_seqlens.device)
    documents = torch.searchsorted(cu_seqlens[1:], positions, right=True)
    pool_start = cu_seqlens_k.index_select(0, documents).unsqueeze(-1)
    pool_end = cu_seqlens_k.index_select(0, documents + 1).unsqueeze(-1)
    local = (positions - cu_seqlens.index_select(0, documents)).unsqueeze(-1)
    return pool_start, pool_end, local


def _selection_mask(
    cu_seqlens: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    *,
    num_tokens: int,
    num_cmp: int,
    compress_ratio: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Document isolation plus causal completeness over the compressed axis.

    A compressed entry becomes visible once the query has passed its last
    token: entry ``j`` covers tokens ``[j * ratio, (j + 1) * ratio)`` of its
    document, so a query at local position ``t`` sees entries ``j`` with
    ``(j + 1) * ratio <= t + 1``.
    """
    pool_start, pool_end, local = _document_intervals(
        cu_seqlens, cu_seqlens_k, num_tokens=num_tokens
    )
    ends = torch.minimum(pool_end, pool_start + (local + 1) // compress_ratio)
    entry = torch.arange(num_cmp, device=cu_seqlens.device).unsqueeze(0)
    visible = (entry >= pool_start) & (entry < ends)
    return visible, ends - 1, ends > pool_start, pool_start


def _index_metadata(
    cu: torch.Tensor, max_length: int, ratio: int
) -> DeepSeekV4CompressedSparseAttentionMetadata:
    """Only document offsets are used after V4.1 has pooled the shared KV."""
    return DeepSeekV4CompressedSparseAttentionMetadata(
        cu_seq_q=cu,
        cu_seq_k=cu,
        max_q=max_length,
        max_k=max_length,
        cu_seq_compressed=compressed_cu_seqlens(cu, ratio),
        group_start=cu.new_empty(0),
        group_first=cu.new_empty(0, dtype=torch.bool),
    )


def _student_logits(
    idx_q: torch.Tensor,
    idx_k: torch.Tensor,
    weights: torch.Tensor,
    local_TK: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
    compress_ratio: int,
) -> torch.Tensor:
    """The per-head scores at a document-local selection: the pass that
    carries gradient (selection itself is discrete and carries none).
    """
    # Same lookup as idx_k[gather_TK] (invalid slots read row 0), but the
    # backward avoids NPU's sort-based IndexPutWithSortV2 slow path.
    if cu_seqlens is None:
        # A single CP segment already indexes its own document's key bank.
        gather_TK = local_TK.clamp_min(0).long()
    else:
        gather_TK = compressed_gather_indices(
            local_TK,
            _index_metadata(cu_seqlens, idx_q.size(0), compress_ratio),
            compress_ratio,
        )
    selected_TKD = F.embedding(gather_TK, idx_k)
    logits_THK = torch.einsum("thd,tkd->thk", idx_q, selected_TKD)
    logits_THK = logits_THK.relu() * weights.unsqueeze(-1)
    return logits_THK.sum(dim=1).masked_fill(local_TK < 0, -torch.inf)


class Selector(Module):
    """The selection node: scores every visible compressed entry and picks the
    top-k. A small eager implementation standing in for the fused kernel.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        mode: IndexerMode
        compress_ratio: int
        num_index_heads: int
        index_head_dim: int
        index_topk: int
        candidate_topk_blocks: int = -1
        candidate_block_size: int = -1

    def __init__(self, config: Config):
        super().__init__()
        self.mode = config.mode
        self.compress_ratio = config.compress_ratio
        self.num_index_heads = config.num_index_heads
        self.index_head_dim = config.index_head_dim
        self.index_topk = config.index_topk
        self.candidate_topk_blocks = config.candidate_topk_blocks
        self.candidate_block_size = config.candidate_block_size
        if not self.has_candidate_pool:
            self.inner_indexer = InnerIndexer.Config(
                ratio=config.compress_ratio, topk=config.index_topk
            ).build()

    @property
    def has_candidate_pool(self) -> bool:
        return self.candidate_topk_blocks > 0

    @staticmethod
    def select_candidate_blocks(
        scores_TN: torch.Tensor,
        newest_T1: torch.Tensor,
        newest_valid_T1: torch.Tensor,
        topk_blocks: int,
        block_size: int,
    ) -> torch.Tensor:
        """The candidate source's blockwise selection: keep the best-scoring
        blocks, always pinning the block that holds the newest position.
        """
        width = scores_TN.size(-1)
        if width % block_size != 0:
            scores_TN = F.pad(scores_TN, (0, -width % block_size), value=-torch.inf)
        block_scores_TB = scores_TN.unflatten(-1, (-1, block_size)).amax(dim=-1)
        num_blocks = block_scores_TB.size(-1)

        last = newest_T1 // block_size
        pin_TB = torch.arange(num_blocks, device=scores_TN.device).unsqueeze(0) == last
        block_scores_TB = block_scores_TB.masked_fill(
            pin_TB & newest_valid_T1, torch.inf
        )

        top = block_scores_TB.topk(min(topk_blocks, num_blocks), dim=-1)
        keep_TB = torch.zeros_like(block_scores_TB, dtype=torch.bool).scatter_(
            -1, top.indices, top.values > -torch.inf
        )
        return keep_TB.repeat_interleave(block_size, dim=-1)[..., :width]

    def _select_candidate_blocks_by_document(
        self,
        scores_TN: torch.Tensor,
        newest_T1: torch.Tensor,
        newest_valid_T1: torch.Tensor,
        cu_seqlens: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
    ) -> torch.Tensor:
        candidates = torch.zeros_like(scores_TN, dtype=torch.bool)
        # One host sync for the document bounds instead of four per document;
        # the loop only needs python ints to slice the packed axes.
        q_bounds = cu_seqlens.tolist()
        k_bounds = cu_seqlens_k.tolist()
        for doc in range(len(q_bounds) - 1):
            q_begin, q_end = q_bounds[doc], q_bounds[doc + 1]
            k_begin, k_end = k_bounds[doc], k_bounds[doc + 1]
            if q_begin == q_end or k_begin == k_end:
                continue
            candidates[q_begin:q_end, k_begin:k_end] = self.select_candidate_blocks(
                scores_TN[q_begin:q_end, k_begin:k_end],
                newest_T1[q_begin:q_end] - k_begin,
                newest_valid_T1[q_begin:q_end],
                self.candidate_topk_blocks,
                self.candidate_block_size,
            )
        return candidates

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
        """Select one CP document segment using the packed selector path."""
        ratio = self.compress_ratio
        seg_len = seg.q_hi - seg.q_lo
        rows = seg.q_hi // ratio
        q_seg = idx_q[cursor : cursor + seg_len]
        w_seg = weights[cursor : cursor + seg_len]
        q_pad = q_seg.new_zeros((seg.q_hi, *q_seg.shape[1:]))
        w_pad = w_seg.new_zeros((seg.q_hi, w_seg.size(-1)))
        q_pad[seg.q_lo : seg.q_hi] = q_seg
        w_pad[seg.q_lo : seg.q_hi] = w_seg
        cand_pad = None
        if candidates is not None:
            cand_seg = candidates[cursor : cursor + seg_len, :rows]
            cand_pad = torch.zeros(
                (seg.q_hi, rows), dtype=torch.bool, device=idx_q.device
            )
            if cand_seg.size(1):
                cand_pad[seg.q_lo : seg.q_hi, : cand_seg.size(1)] = cand_seg
        metadata = SimpleNamespace(
            cu_seq_q=torch.tensor(
                [0, seg.q_hi], dtype=torch.int32, device=idx_q.device
            ),
            max_k=seg.q_hi,
        )
        indices, scores, cand_out = cast(Any, self)(
            q_pad, bank, w_pad, metadata, candidates=cand_pad
        )
        if cand_out is not None:
            cand_out = cand_out[seg.q_lo : seg.q_hi, :rows]
        return (
            indices[seg.q_lo : seg.q_hi],
            scores[seg.q_lo : seg.q_hi],
            cand_out,
        )

    def _forward_cross_doc(
        self,
        idx_q: torch.Tensor,
        idx_k: dict[int, torch.Tensor],
        weights: torch.Tensor,
        meta,
        candidates: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Run the per-document selection loop over a selector implementation."""
        ratio = self.compress_ratio
        topk = self.index_topk
        out_indices: list[torch.Tensor] = []
        out_scores: list[torch.Tensor] = []
        out_candidates: list[torch.Tensor] = []
        cursor = 0
        for seg in meta.segments:
            seg_len = seg.q_hi - seg.q_lo
            rows = seg.q_hi // ratio
            bank = idx_k[seg.doc_id][:rows]
            indices, scores, cand_out = self._select_cross_doc_segment(
                idx_q, weights, bank, meta, seg, candidates, cursor
            )
            if indices.size(1) < topk:
                indices = F.pad(indices, (0, topk - indices.size(1)), value=-1)
                scores = F.pad(scores, (0, topk - scores.size(1)), value=-torch.inf)
            out_indices.append(indices)
            out_scores.append(scores)
            if cand_out is not None:
                out_candidates.append(cand_out)
            cursor += seg_len
        indices_out = (
            torch.cat(out_indices, dim=0)
            if out_indices
            else torch.empty((0, topk), dtype=torch.int32, device=idx_q.device)
        )
        scores_out = (
            torch.cat(out_scores, dim=0) if out_scores else weights.new_empty((0, topk))
        )
        if out_candidates:
            width = max(mask.size(1) for mask in out_candidates)
            candidates_out = torch.cat(
                [
                    F.pad(mask, (0, width - mask.size(1)))
                    if mask.size(1) < width
                    else mask
                    for mask in out_candidates
                ],
                dim=0,
            )
        else:
            candidates_out = candidates
        return indices_out, scores_out, candidates_out

    def forward(
        self,
        idx_q: torch.Tensor,
        idx_k: torch.Tensor | dict[int, torch.Tensor],
        weights: torch.Tensor,
        attention_metadata: "VarlenAttentionMetadata | None",
        *,
        candidates: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Score the visible compressed entries and select the top-k.

        Returns ``(topk_indices, topk_scores, candidates)``: document-local
        indices ``[T, K]`` with -1 in unusable slots, the live indexer logits
        for those entries, and the candidate pool this layer built (FULL mode
        with a candidate pool only).
        """
        if isinstance(idx_k, dict):
            return self._forward_cross_doc(
                idx_q, idx_k, weights, attention_metadata, candidates
            )
        num_cmp = idx_k.size(0)
        max_seqlen = (
            idx_q.size(0) if attention_metadata is None else attention_metadata.max_k
        )
        cu_seqlens = (
            torch.tensor([0, idx_q.size(0)], dtype=torch.int32, device=idx_q.device)
            if attention_metadata is None
            else attention_metadata.cu_seq_q
        )
        if not self.has_candidate_pool:
            topk = min(self.index_topk, max_seqlen // self.compress_ratio, num_cmp)
            with torch.no_grad():
                indices, _ = self.inner_indexer(
                    idx_q,
                    idx_k,
                    weights,
                    attention_metadata=_index_metadata(
                        cu_seqlens, max_seqlen, self.compress_ratio
                    ),
                    return_scores=False,
                )
            scores = _student_logits(
                idx_q, idx_k, weights, indices, cu_seqlens, self.compress_ratio
            )
            return indices[:, :topk], scores[:, :topk], candidates
        cu_seqlens_k = compressed_cu_seqlens(cu_seqlens, self.compress_ratio)
        visible_TN, newest_T1, newest_valid_T1, pool_start_T1 = _selection_mask(
            cu_seqlens,
            cu_seqlens_k,
            num_tokens=idx_q.size(0),
            num_cmp=num_cmp,
            compress_ratio=self.compress_ratio,
        )

        with torch.no_grad():
            scores_THN = torch.einsum(
                "thd,nd->thn",  # codespell:ignore thn
                idx_q,
                idx_k,
            )
            scores_TN = (scores_THN.relu() * weights.unsqueeze(-1)).sum(dim=1)
            scores_TN = scores_TN.masked_fill(~visible_TN, -torch.inf)

            if self.mode is FULL and self.has_candidate_pool:
                candidates = self._select_candidate_blocks_by_document(
                    scores_TN,
                    newest_T1,
                    newest_valid_T1,
                    cu_seqlens,
                    cu_seqlens_k,
                )
            elif self.mode is REINDEX and self.has_candidate_pool:
                assert candidates is not None, (
                    "A Reindex Mode indexer with candidate_topk_blocks set "
                    "searches the pool the candidate source built."
                )
                scores_TN = scores_TN.masked_fill(~candidates, -torch.inf)

            topk = min(self.index_topk, max_seqlen // self.compress_ratio, num_cmp)
            selected_TK = scores_TN.topk(topk, dim=-1, sorted=False).indices.to(
                torch.int32
            )
            selected_valid_TK = torch.isfinite(scores_TN.gather(-1, selected_TK))
            local_TK = torch.where(selected_valid_TK, selected_TK - pool_start_T1, -1)
            topk_indices_TK = local_TK.sort(dim=-1, descending=True).values

        topk_scores_TK = _student_logits(
            idx_q,
            idx_k,
            weights,
            topk_indices_TK,
            cu_seqlens,
            self.compress_ratio,
        )
        return topk_indices_TK, topk_scores_TK, candidates


class HierarchicalIndexer(Indexer):
    """The Hierarchical Sparse Indexer across CSA2's layer modes.

    Inherits V4's indexer projections (``wq_b``/``weights_proj``/RoPE); the
    per-layer self-contained compressor is dropped (V4.1's index keys come
    from the shared compressor latent or the shared chain), and forward is
    overridden for the three modes plus eager selection.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Indexer.Config):
        # Redeclared so Configurable wires build() to this subclass.
        inner_indexer: InnerIndexer.Config
        mode: IndexerMode = REUSE
        compress_ratio: int = 0
        index_topk: int = 0
        selector: Selector.Config | None = None
        wk: Linear.Config | None = None
        k_norm: RMSNorm.Config | None = None
        # V4.1 indexers never own a compressor: FULL projects the shared
        # latent, REINDEX/REUSE read the shared chain.
        compressor: None = None
        rope: RoPE.Config | None = None
        wq_b: Linear.Config | None = None
        weights_proj: Linear.Config | None = None

        if TYPE_CHECKING:
            # Inherited from TorchTitan; keep runtime dataclass fields unchanged.
            param_init: dict | None = None
            sharding_config: ShardingConfig | None = None
            num_index_heads: int = 64
            index_head_dim: int = 128
            rope_head_dim: int = 64

    def __init__(self, config: Config):
        # Bypass V4's __init__, which always builds the per-layer compressor.
        Module.__init__(self)
        self.mode = config.mode
        self.compress_ratio = config.compress_ratio
        self.num_index_heads = config.num_index_heads
        self.index_head_dim = config.index_head_dim
        self.rope_head_dim = config.rope_head_dim
        self.index_topk = config.index_topk
        if config.selector is None:
            raise ValueError("A HierarchicalIndexer requires a selector config.")
        self.selector = config.selector.build()
        if self.mode is REUSE:
            return
        if config.rope is None or config.wq_b is None or config.weights_proj is None:
            raise ValueError(
                "A Full or Reindex Mode indexer requires rope, wq_b and "
                "weights_proj configs."
            )
        self.rope = config.rope.build()
        self.wq_b = config.wq_b.build()
        self.weights_proj = config.weights_proj.build()
        if self.mode is FULL:
            if config.wk is None or config.k_norm is None:
                raise ValueError(
                    "A Full Mode indexer requires wk and k_norm configs to "
                    "project its own index keys."
                )
            self.wk = config.wk.build()
            self.k_norm = config.k_norm.build()

    def _rope_partial(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """Rotate the trailing ``rope_head_dim`` channels of an indexer tensor."""
        rd = self.rope_head_dim
        x_nope, x_rope = torch.split(x, [self.index_head_dim - rd, rd], dim=-1)
        x_rope = self.rope(x_rope, positions=positions)
        return torch.cat([x_nope, x_rope], dim=-1)

    def _build_index_keys(
        self,
        latent: IndexerKey,
        positions: torch.Tensor,
        attention_metadata: "VarlenAttentionMetadata | None",
    ) -> IndexerKey:
        """Project and RoPE the shared index keys for a FULL layer."""
        if not isinstance(latent, torch.Tensor):
            raise ValueError("Packed FULL indexer requires a latent tensor.")
        key = self.wk(latent)
        remat.recompute_needs_tensor(key)
        idx_k = self.k_norm(key)
        # Entry j stands for the group starting at token j * ratio; index
        # keys rotate at the same per-slot group starts as the compressed
        # KV (per-document full groups; fixed-capacity padding slots carry
        # position 0 and are unselectable via cu_seqlens_k).
        if attention_metadata is not None:
            from torchtitan_ascend.models.compression import compression_group_layout

            num_slots = latent.size(0)
            slots = torch.arange(num_slots, dtype=torch.int32, device=idx_k.device)
            cmp_cu, _, start_tokens = compression_group_layout(
                attention_metadata.cu_seq_q, self.compress_ratio, slots
            )
            start_tokens = torch.where(slots < cmp_cu[-1], start_tokens, 0)
            group_positions = positions[start_tokens]
        else:
            group_positions = positions[:: self.compress_ratio]
        return self._rope_partial(idx_k.unsqueeze(1), group_positions).squeeze(1)

    def forward(
        self,
        x: torch.Tensor,
        qr: torch.Tensor,
        positions: torch.Tensor,
        attention_metadata: "VarlenAttentionMetadata | None",
        *,
        latent: IndexerKey | None = None,
        idx_k: IndexerKey | None = None,
        topk_indices: torch.Tensor | None = None,
        topk_scores: torch.Tensor | None = None,
        candidates: torch.Tensor | None = None,
        indexer_features: IndexerFeatures | None = None,
    ) -> tuple[
        IndexerKey | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        IndexerFeatures | None,
    ]:
        """The mode adapter: emit or reuse the shared index keys, top-k, and features."""
        if self.mode is REUSE:
            if self.compress_ratio > 0:
                assert topk_indices is not None, (
                    "A Reuse Mode indexer must be handed the shared top-k: no "
                    f"index source precedes this one (compress_ratio="
                    f"{self.compress_ratio})."
                )
            return idx_k, topk_indices, topk_scores, candidates, indexer_features

        if self.mode is FULL:
            assert (
                latent is not None
            ), "A Full Mode indexer projects its keys from the compressor latent."
            idx_k = self._build_index_keys(latent, positions, attention_metadata)
        else:
            assert idx_k is not None, (
                "A Reindex Mode indexer rescores the shared index keys, which "
                "no preceding Full Mode layer produced."
            )

        idx_q = self.wq_b(qr).unflatten(-1, (self.num_index_heads, self.index_head_dim))
        idx_q_nope, idx_q_rope = torch.split(
            idx_q,
            [self.index_head_dim - self.rope_head_dim, self.rope_head_dim],
            dim=-1,
        )
        remat.recompute_needs_tensor(idx_q_nope, idx_q_rope)
        idx_q_rope = self.rope(idx_q_rope, positions=positions)
        idx_q = torch.cat([idx_q_nope, idx_q_rope], dim=-1)
        weights = self.weights_proj(x)
        remat.recompute_needs_tensor(weights)
        weights = weights * (self.index_head_dim**-0.5 * self.num_index_heads**-0.5)

        topk_indices, topk_scores, candidates = self.selector(
            idx_q,
            idx_k,
            weights,
            attention_metadata,
            candidates=candidates,
        )
        features = IndexerFeatures(query=idx_q, key=idx_k, weights=weights)
        return idx_k, topk_indices, topk_scores, candidates, features

    if TYPE_CHECKING:
        __call__ = forward
