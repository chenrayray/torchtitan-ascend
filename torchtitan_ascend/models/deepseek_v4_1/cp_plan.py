# SPDX-License-Identifier: BSD-3-Clause
"""CP split metadata, segment geometry and exchange plans for DeepSeek V4.1.

The packed stream is cut on a compression-LCM grid so a pooling block never
straddles a cut or a document boundary.  This module owns only layout
metadata, alignment validation, send/receive intervals and reusable integer
lengths; tensor exchange, RoPE and per-document attention live in
``cp_attention``.

Shape suffixes: ``T`` local tokens, ``G`` pooled rows of one document, ``D``
head dim, ``R`` compression ratio, ``S`` segments.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import NamedTuple

import torch
import torch.distributed as dist

from .attention import VarlenAttentionMetadata

__all__ = [
    "DeepSeekV41CPMetadata",
    "DocumentSegment",
    "CPExchangePlan",
    "SegmentLengths",
    "document_segments",
    "make_segment_lengths",
]


# --- Per-document segmentation on the compression grid ---


@dataclass(frozen=True, slots=True)
class DocumentSegment:
    """One rank's query segment of one document, in document-local rows."""

    doc_id: int
    q_lo: int
    q_hi: int


def document_segments(
    boundaries: tuple[int, ...], cuts: list[int]
) -> list[list[tuple[int, int, int]]]:
    """``doc_id -> [(rank, q_lo, q_hi), ...]`` in rank order (doc-local rows)."""
    segments = []
    for doc_start, doc_end in zip(boundaries[:-1], boundaries[1:]):
        per_doc = []
        for rank, (cut_lo, cut_hi) in enumerate(zip(cuts[:-1], cuts[1:])):
            lo, hi = max(doc_start, cut_lo), min(doc_end, cut_hi)
            if lo < hi:
                per_doc.append((rank, lo - doc_start, hi - doc_start))
        segments.append(per_doc)
    return segments


def _variable_cuts(total_tokens: int, size: int, lcm: int) -> list[int]:
    """``size + 1`` LCM-aligned cut points, as even in units as possible.

    Unlike ``_cuts``, each rank does not need the same token count. This
    matches Turbo's ``variable_cuts``: a 1002-token stream with cp=2 and
    lcm=2 is cut into 500/502 instead of rejecting the odd 501/501 split.
    """
    if lcm <= 0:
        raise ValueError(f"compression LCM must be positive, got {lcm}.")
    if total_tokens <= 0 or total_tokens % lcm:
        raise ValueError(
            f"Packed token count ({total_tokens}) must be positive and "
            f"divisible by the compression LCM ({lcm})."
        )
    units = total_tokens // lcm
    if units < size:
        raise ValueError(
            f"Packed token count ({total_tokens}) has {units} compression "
            f"LCM units, fewer than CP size ({size})."
        )
    cuts = [lcm * (rank * units // size) for rank in range(size + 1)]
    cuts[-1] = total_tokens
    return cuts


def _segment_slice(meta: "DeepSeekV41CPMetadata", seg: DocumentSegment) -> slice:
    """Local stream slice of one document segment."""
    doc_start = meta.boundaries[seg.doc_id]
    lo = doc_start + seg.q_lo - meta.query_start
    return slice(lo, lo + (seg.q_hi - seg.q_lo))


# --- Metadata and per-ratio plan ---


class SegmentLengths(NamedTuple):
    """Cached int32 length tensors for one CP segment and compression ratio."""

    cu_q: torch.Tensor
    used_q: torch.Tensor
    used_k: torch.Tensor
    cu_k: torch.Tensor | None
    residual: torch.Tensor | None


def make_segment_lengths(
    length: int,
    rows: int,
    residual_k: int | None,
    device: torch.device,
    *,
    with_cu_k: bool = True,
) -> SegmentLengths:
    """Build the layout-only length tensors shared by selector and teacher."""
    cu_q = torch.tensor([0, length], dtype=torch.int32, device=device)
    used_q = torch.tensor([length], dtype=torch.int32, device=device)
    used_k = torch.tensor([rows], dtype=torch.int32, device=device)
    cu_k = (
        torch.tensor([0, rows], dtype=torch.int32, device=device) if with_cu_k else None
    )
    residual = (
        None
        if residual_k is None
        else torch.tensor([residual_k], dtype=torch.int32, device=device)
    )
    return SegmentLengths(
        cu_q=cu_q, used_q=used_q, used_k=used_k, cu_k=cu_k, residual=residual
    )


@dataclass(kw_only=True)
class DeepSeekV41CPMetadata:
    """Global packed layout retained after the decoder shards the batch.

    Built from *unsharded* ``VarlenAttentionMetadata`` for every CP rank's
    compressor/indexer/attention.  Boundaries are Python ints; per-``(ratio,
    window)`` plans are cached and validate the compression-grid contract.
    """

    cu_seq_q: torch.Tensor
    boundaries: tuple[int, ...]
    cut_points: tuple[int, ...]
    rank: int
    size: int
    segments: tuple[DocumentSegment, ...]
    _plans: dict = field(default_factory=dict, repr=False)
    _segment_lengths: dict = field(default_factory=dict, repr=False)

    @classmethod
    def prepare(
        cls, metadata: VarlenAttentionMetadata, cp_group, *, lcm: int = 1
    ) -> "DeepSeekV41CPMetadata":
        if cp_group is None:
            raise RuntimeError("Cross-document CP requires an active CP mesh axis.")
        size = cp_group.size()
        rank = dist.get_rank(cp_group)
        cu_seq_q = metadata.cu_seq_q
        boundaries = tuple(torch.unique_consecutive(cu_seq_q).cpu().tolist())
        if len(boundaries) < 2 or boundaries[0] != 0:
            raise ValueError(
                "CP document offsets must cover the complete packed input, got "
                f"{boundaries[:4]} ... {boundaries[-4:]}."
            )
        if any(a >= b for a, b in zip(boundaries, boundaries[1:])):
            raise ValueError("CP document offsets must be strictly increasing.")
        cut_points = tuple(_variable_cuts(boundaries[-1], size, lcm))
        cuts = list(cut_points)
        segments = []
        for doc_id, per_doc in enumerate(document_segments(boundaries, cuts)):
            for seg_rank, q_lo, q_hi in per_doc:
                if seg_rank == rank:
                    segments.append(DocumentSegment(doc_id, q_lo, q_hi))
        return cls(
            cu_seq_q=cu_seq_q,
            boundaries=boundaries,
            cut_points=cut_points,
            rank=rank,
            size=size,
            segments=tuple(segments),
        )

    @property
    def query_start(self) -> int:
        """First local query's index in the original packed stream."""
        return self.cut_points[self.rank]

    @property
    def query_length(self) -> int:
        """Number of query tokens owned by this rank."""
        return self.cut_points[self.rank + 1] - self.cut_points[self.rank]

    def cuts(self) -> list[int]:
        return list(self.cut_points)

    def query_coordinates(
        self, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return document ids, document-local positions and global positions."""
        raw = torch.arange(
            self.query_start, self.query_start + self.query_length, device=device
        )
        offsets = self.cu_seq_q.to(device=device)
        document = torch.searchsorted(offsets[1:], raw, right=True)
        return document, raw - offsets[document], raw

    def validate_ratio(self, ratio: int) -> None:
        """Enforce the compression-grid contract for one compression ratio."""
        if ratio <= 0:
            raise ValueError(f"compress ratio must be positive, got {ratio}.")
        if any(cut % ratio for cut in self.cut_points):
            raise ValueError(
                f"CP cut points {self.cut_points} must all be multiples of "
                f"compress ratio {ratio}: the packed stream must be cut on "
                "the compression grid."
            )
        for doc_id, (doc_start, doc_end) in enumerate(
            zip(self.boundaries[:-1], self.boundaries[1:])
        ):
            if (doc_end - doc_start) % ratio:
                raise ValueError(
                    f"document {doc_id} spans {doc_end - doc_start} tokens, not "
                    f"a multiple of compress ratio {ratio}: a compression block "
                    "would straddle a document boundary.  The data pipeline must "
                    "emit LCM-aligned documents (cf. compression_alignment)."
                )

    def segment_lengths(
        self, seg: DocumentSegment, ratio: int, device: torch.device
    ) -> SegmentLengths:
        """Return lazily cached single-segment length tensors on ``device``."""
        if ratio <= 0:
            raise ValueError(f"compress ratio must be positive, got {ratio}.")
        key = (seg.doc_id, seg.q_lo, seg.q_hi, ratio, device)
        cached = self._segment_lengths.get(key)
        if cached is None:
            length = seg.q_hi - seg.q_lo
            rows = seg.q_hi // ratio
            residual_k = None if ratio == 1 else seg.q_hi % ratio
            cached = make_segment_lengths(length, rows, residual_k, device)
            self._segment_lengths[key] = cached
        return cached

    def plan(self, ratio: int, window: int) -> "CPExchangePlan":
        """Build (and cache) the exchange plan for ``(ratio, window)``."""
        key = (ratio, window)
        plan = self._plans.get(key)
        if plan is None:
            self.validate_ratio(ratio)
            plan = CPExchangePlan(
                ratio=ratio,
                window=window,
                segments=self.segments,
                per_doc=tuple(
                    tuple(per_doc)
                    for per_doc in document_segments(self.boundaries, self.cuts())
                ),
                world_size=self.size,
                rank=self.rank,
                doc_ids=tuple(sorted({seg.doc_id for seg in self.segments})),
            )
            self._plans[key] = plan
        return plan


@dataclass(slots=True)
class CPExchangePlan:
    """Per-batch plan for the per-document exchange.

    Token-row ranges are document-local; compressed rows are ``token // ratio``.
    ``send_*`` lists rows this rank publishes (only when a later segment of the
    same document reads them), ``receive_*`` the buffer it assembles.
    """

    ratio: int
    window: int
    segments: tuple[DocumentSegment, ...]
    per_doc: tuple[tuple[tuple[int, int, int], ...], ...]
    world_size: int
    rank: int
    doc_ids: tuple[int, ...]
    _cu: dict = field(default_factory=dict, repr=False, compare=False)
    _exchange_layouts: dict = field(default_factory=dict, repr=False, compare=False)
    max_q: int = field(init=False)
    max_k_ori: int = field(init=False)
    max_k_cmp: int = field(init=False)

    def __post_init__(self) -> None:
        self.max_q = max((seg.q_hi - seg.q_lo for seg in self.segments), default=0)
        self.max_k_ori = max(
            (
                seg.q_hi - max(0, self._own(seg.doc_id)[1] - (self.window - 1))
                for seg in self.segments
            ),
            default=0,
        )
        self.max_k_cmp = max(
            (seg.q_hi // self.ratio for seg in self.segments), default=0
        )

    def max_seqlens(self, *, has_cmp_kv: bool) -> tuple[int, int, int]:
        """Return ``(max_q, max_k_ori, max_k_cmp)`` as pure Python ints."""
        return self.max_q, self.max_k_ori, self.max_k_cmp if has_cmp_kv else 0

    def _own(self, doc_id: int) -> tuple[int, int, int]:
        mine = next((seg for seg in self.per_doc[doc_id] if seg[0] == self.rank), None)
        if mine is None:
            raise ValueError(f"rank {self.rank} has no segment of document {doc_id}")
        return mine

    def buffer_start(self, doc_id: int) -> int:
        """First document-local token row this rank's queries may read."""
        mine = self._own(doc_id)
        return max(0, mine[1] - (self.window - 1))

    def own_tokens(self, doc_id: int) -> tuple[int, int]:
        mine = self._own(doc_id)
        return mine[1], mine[2]

    def own_rows(self, doc_id: int) -> tuple[int, int]:
        mine = self._own(doc_id)
        return mine[1] // self.ratio, mine[2] // self.ratio

    def receive_tokens(self, doc_id: int) -> tuple[int, int]:
        mine = self._own(doc_id)
        return self.buffer_start(doc_id), mine[2]

    def receive_rows(self, doc_id: int) -> tuple[int, int]:
        mine = self._own(doc_id)
        return 0, mine[2] // self.ratio

    def send_tokens(self, rank: int, doc_id: int) -> tuple[int, int] | None:
        mine = next((seg for seg in self.per_doc[doc_id] if seg[0] == rank), None)
        successors = [seg for seg in self.per_doc[doc_id] if seg[0] > rank]
        if mine is None or not successors:
            return None
        send_lo = max(
            mine[1],
            min(max(0, seg[1] - (self.window - 1)) for seg in successors),
        )
        return (send_lo, mine[2]) if send_lo < mine[2] else None

    def send_rows(self, rank: int, doc_id: int) -> tuple[int, int] | None:
        mine = next((seg for seg in self.per_doc[doc_id] if seg[0] == rank), None)
        successors = [seg for seg in self.per_doc[doc_id] if seg[0] > rank]
        if mine is None or not successors:
            return None
        lo, hi = mine[1] // self.ratio, mine[2] // self.ratio
        return (lo, hi) if lo < hi else None

    def send_ranges(self, rank: int, *, compressed: bool) -> list[tuple[int, int, int]]:
        """``[(doc_id, lo, hi), ...]`` that ``rank`` publishes, in doc order."""
        layout = []
        for doc_id in range(len(self.per_doc)):
            rng = (
                self.send_rows(rank, doc_id)
                if compressed
                else self.send_tokens(rank, doc_id)
            )
            if rng is not None:
                layout.append((doc_id, rng[0], rng[1]))
        return layout

    def exchange_layout(
        self, *, compressed: bool
    ) -> tuple[list[list[tuple[int, int, int]]], int, dict[int, tuple[int, int]],]:
        """Cache Python exchange layouts for one channel of this plan."""
        key = compressed
        cached = self._exchange_layouts.get(key)
        if cached is None:
            layouts = [
                self.send_ranges(rank, compressed=compressed)
                for rank in range(self.world_size)
            ]
            width = max(
                (sum(hi - lo for _, lo, hi in layout) for layout in layouts),
                default=0,
            )
            own = {
                doc_id: (
                    self.own_rows(doc_id) if compressed else self.own_tokens(doc_id)
                )
                for doc_id in self.doc_ids
            }
            cached = (layouts, width, own)
            self._exchange_layouts[key] = cached
        return cached

    def cu_seqlens(
        self, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Operator metadata: cumulative query, raw KV and compressed rows."""
        cached = self._cu.get(device)
        if cached is None:
            cu_q, cu_kv, cu_cmp = [0], [0], [0]
            for seg in self.segments:
                length = seg.q_hi - seg.q_lo
                cu_q.append(cu_q[-1] + length)
                cu_kv.append(cu_kv[-1] + seg.q_hi - self.buffer_start(seg.doc_id))
                cu_cmp.append(cu_cmp[-1] + seg.q_hi // self.ratio)
            cached = tuple(
                torch.tensor(values, dtype=torch.int32, device=device)
                for values in (cu_q, cu_kv, cu_cmp)
            )
            self._cu[device] = cached
        return cached
