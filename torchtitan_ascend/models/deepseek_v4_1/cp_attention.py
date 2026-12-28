# SPDX-License-Identifier: BSD-3-Clause
"""Cross-document context parallelism for DeepSeek V4.1.

The model owns CP layout and communication.
Backend-specific implementations are selected through Config overrides.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import spmd_types as spmd

import torch
from torchtitan.config.transform import ModelConfigTransform
from torchtitan.distributed.context_parallel import cp_all_gather_tensors
from torchtitan.distributed.parallelism_context import MeshAxisName
from torchtitan.distributed.spmd_types import spmd_mesh_group
from torchtitan.models.common.attention.cp_attention import CPInnerAttention
from torchtitan.models.deepseek_v4.attention import SlidingWindowAttention
from torchtitan.models.deepseek_v4.compressor import SparseIndexerLoss

from .attention import Attention, CompressedSparseAttention2, VarlenAttentionMetadata
from .cp_plan import _segment_slice, CPExchangePlan, DeepSeekV41CPMetadata
from .indexer import HierarchicalIndexer, IndexerFeatures, IndexerKey

__all__ = [
    "CPAttention",
    "CPCompressedSparseAttention2",
    "CPHierarchicalIndexer",
    "CPSparseIndexerLoss",
    "CPSlidingWindowAttention",
    "DeepSeekV41CPTransform",
    "gather_document_rows",
    "prepare_cp_metadata",
]


# --- Compressor: pool local blocks, exchange the pre-RoPE bank ---


def cp_compressor(
    compressor,
    x: torch.Tensor,
    meta: DeepSeekV41CPMetadata,
    plan: CPExchangePlan,
    cmp_k: dict[int, torch.Tensor] | None,
) -> tuple[dict[int, torch.Tensor] | None, dict[int, torch.Tensor] | None]:
    """Pool this rank's blocks and exchange the document latent banks.

    Returns ``(rotated_bank, latent_bank)``: the RoPE-rotated bank threaded to
    later layers, and the pre-RoPE bank a Full indexer projects its keys from.
    A layer that does not own the compressed KV passes the shared state through.
    """
    if not compressor.is_source:
        return cmp_k, None

    ratio = compressor.compress_ratio
    # plan() validates both document boundaries and cuts on the ratio grid.
    if x.size(0) != meta.query_length:
        raise ValueError("CP compressor token count does not match the local shard.")
    latent = compressor.pool_latent(x.contiguous())
    sizes = [(seg.q_hi - seg.q_lo) // ratio for seg in meta.segments]
    own_latent = dict(zip(plan.doc_ids, latent.split(sizes), strict=True))

    latent_bank = gather_document_rows(own_latent, plan, compressed=True)
    rotated: dict[int, torch.Tensor] = {}
    for doc_id, latent in latent_bank.items():
        positions = _stride_positions(latent.size(0), ratio, latent.device)
        rotated[doc_id] = compressor.rotate_latent(latent, positions)
    return rotated, latent_bank


# --- CP collectives: variable-length per-document all-gather ---


def _all_gather_padded(
    local: torch.Tensor, block_width: int, *, grad_anchor: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable all-gather of per-rank buffers padded to ``block_width``.

    ``local`` is ``[rows, D]``; the output is ``[size * block_width, D]`` with
    rank ``r``'s contribution at ``r * block_width`` (padding rows are zero and
    sliced away).  The backward is a reduce-scatter, so a rank that publishes
    nothing borrows gradient from ``grad_anchor`` and every caller links the
    returned ``keep_alive`` into its output, keeping all ranks in the graph.
    """
    rows, dim = local.shape
    if rows < block_width:
        local = torch.cat((local, local.new_zeros(block_width - rows, dim)), dim=0)
    if (
        torch.is_grad_enabled()
        and not local.requires_grad
        and grad_anchor.requires_grad
    ):
        local = local + grad_anchor.reshape(-1)[:1].sum() * 0.0
    (gathered,) = cp_all_gather_tensors((local,), reduce_dtype=local.dtype)
    return gathered, gathered.reshape(-1)[:1].sum() * 0.0


def gather_document_rows(
    local_by_doc: dict[int, torch.Tensor],
    plan: CPExchangePlan,
    *,
    compressed: bool,
) -> dict[int, torch.Tensor]:
    """Exchange one channel per document and assemble the receiver buffers.

    ``compressed=False`` moves raw token rows and each receiver takes
    ``[buffer_start, q_hi)`` (halo plus own segment); ``compressed=True`` moves
    ``ratio``-token rows and takes the causal prefix ``[0, q_hi // ratio)``.
    Outputs keep a zero-weight link to the gather so idle ranks still join backward.
    """
    sample = next(iter(local_by_doc.values()))
    layouts, width, own = plan.exchange_layout(compressed=compressed)
    if width == 0:
        return local_by_doc

    dim = sample.shape[-1]
    pieces = [
        local_by_doc[doc_id][lo - own[doc_id][0] : hi - own[doc_id][0]]
        for doc_id, lo, hi in layouts[plan.rank]
    ]
    local_buffer = torch.cat(pieces, dim=0) if pieces else sample.new_zeros(0, dim)
    gathered, keep_alive = _all_gather_padded(local_buffer, width, grad_anchor=sample)

    outputs: dict[int, torch.Tensor] = {}
    for doc_id in plan.doc_ids:
        lo, hi = (
            plan.receive_rows(doc_id) if compressed else plan.receive_tokens(doc_id)
        )
        buffer = sample.new_zeros(hi - lo, dim)
        own_lo, own_hi = own[doc_id]
        buffer[own_lo - lo : own_hi - lo] = local_by_doc[doc_id]
        for rank in range(plan.rank):
            offset = 0
            for other_doc, send_lo, send_hi in layouts[rank]:
                if other_doc == doc_id:
                    take_lo = max(send_lo, lo)
                    take_hi = min(send_hi, hi)
                    if take_hi > take_lo:
                        base = rank * width + offset
                        buffer[take_lo - lo : take_hi - lo] = gathered[
                            base + (take_lo - send_lo) : base + (take_hi - send_lo)
                        ]
                    break
                offset += send_hi - send_lo
        outputs[doc_id] = buffer + keep_alive
    return outputs


# --- RoPE on exchanged rows ---


def _rope_rows(
    rope,
    rows_GD: torch.Tensor,
    positions_G: torch.Tensor,
    rope_head_dim: int,
) -> torch.Tensor:
    """Rotate the trailing ``rope_head_dim`` channels at document-local positions."""
    if rows_GD.size(0) == 0:
        return rows_GD
    nope, tail = torch.split(
        rows_GD, (rows_GD.size(-1) - rope_head_dim, rope_head_dim), dim=-1
    )
    tail = rope(tail.unsqueeze(1), positions=positions_G.unsqueeze(1)).squeeze(1)
    return torch.cat((nope, tail), dim=-1)


def _stride_positions(rows: int, stride: int, device: torch.device) -> torch.Tensor:
    return torch.arange(0, rows * stride, stride, dtype=torch.int32, device=device)


# --- Local-query attention, per document segment ---


def _prepare_local_sparse_attention(
    local_key: torch.Tensor,
    meta: DeepSeekV41CPMetadata,
    *,
    ratio: int,
    window: int,
    rope,
    rope_head_dim: int,
) -> tuple[CPExchangePlan, dict[int, torch.Tensor]]:
    """Exchange raw KV halo rows and rotate them at document-local positions."""
    plan = meta.plan(ratio if ratio else 1, window)
    local_by_doc = {
        seg.doc_id: local_key[_segment_slice(meta, seg)] for seg in meta.segments
    }
    raw_by_doc = gather_document_rows(local_by_doc, plan, compressed=False)

    rotated: dict[int, torch.Tensor] = {}
    for seg in meta.segments:
        buffer = raw_by_doc[seg.doc_id]
        start = plan.buffer_start(seg.doc_id)
        positions = torch.arange(
            start, seg.q_hi, dtype=torch.int32, device=buffer.device
        )
        rotated[seg.doc_id] = _rope_rows(rope, buffer, positions, rope_head_dim)
    return plan, rotated


# --- Indexer distillation loss, per document segment ---


class CPSparseIndexerLoss(SparseIndexerLoss):
    """The indexer distillation loss on per-document bank coordinates."""

    # An own ``Config`` rebinds the build owner to this class: without it
    # ``CPSparseIndexerLoss.Config`` resolves to the parent's config and
    # ``DeepSeekV41CPTransform`` would rebuild a plain ``SparseIndexerLoss``.
    @dataclass(kw_only=True, slots=True)
    class Config(SparseIndexerLoss.Config):
        pass

    def _teacher(
        self,
        q_THD: torch.Tensor,
        cmp_k_SD: dict[int, torch.Tensor],
        topk_indices_TK: torch.Tensor,
        attn_lse_TH: torch.Tensor,
        cu_seqlens,
        padding_mask_T: torch.Tensor | None = None,
    ) -> torch.Tensor:
        raise NotImplementedError(
            "Cross-document CP indexer teacher requires the fused Ascend "
            "override; call apply_cp_transform and apply the config overrides."
        )


class CPHierarchicalIndexer(HierarchicalIndexer):
    """Cross-document CP indexer: only key-bank layout differs from packed."""

    @dataclass(kw_only=True, slots=True)
    class Config(HierarchicalIndexer.Config):
        pass

    def _build_index_keys(
        self,
        latent: IndexerKey,
        positions: torch.Tensor,
        attention_metadata,
    ) -> dict[int, torch.Tensor]:
        if not isinstance(latent, dict):
            raise ValueError(
                "CP Full Mode indexer needs per-document compressor latent banks."
            )
        ratio = self.compress_ratio
        doc_ids = list(latent)
        sizes = [latent[doc_id].size(0) for doc_id in doc_ids]
        if not doc_ids:
            return {}
        flat_latent = torch.cat([latent[doc_id] for doc_id in doc_ids], dim=0)
        keys_flat = self.k_norm(self.wk(flat_latent))
        key_positions = torch.cat(
            [_stride_positions(size, ratio, keys_flat.device) for size in sizes]
        )
        rotated = self._rope_partial(keys_flat.unsqueeze(1), key_positions).squeeze(1)
        return dict(zip(doc_ids, torch.split(rotated, sizes, dim=0), strict=True))


# --- CP inner attention ---


def prepare_cp_metadata(
    attention_metadata, *, permutation: torch.Tensor | None, lcm: int = 1
) -> DeepSeekV41CPMetadata:
    if permutation is not None:
        raise NotImplementedError(
            "Cross-document CP only supports contiguous token ownership "
            "(context_parallel_load_balancer=None)."
        )
    if not isinstance(attention_metadata, VarlenAttentionMetadata):
        raise TypeError(
            "Cross-document CP requires packed VarlenAttentionMetadata, got "
            f"{type(attention_metadata).__name__}."
        )
    return DeepSeekV41CPMetadata.prepare(attention_metadata, _cp_group(), lcm=lcm)


def _cp_group():
    return spmd_mesh_group(MeshAxisName.CP)


class _DeepSeekV41CPInnerAttention(CPInnerAttention):
    """Shared cross-document metadata preparation for CP inner attentions."""

    @staticmethod
    def prepare_cp_metadata(attention_metadata, *, permutation: torch.Tensor | None):
        raise RuntimeError(
            "Cross-document CP metadata must be prepared by the model with its "
            "compression alignment; use DeepSeekV41Model._cp_shard."
        )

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
        raise NotImplementedError(
            "DeepSeek V4.1 CP attention requires the fused Ascend override; "
            "call apply_cp_transform (which registers "
            "npu_csa_with_indexer_kl/npu_sliding_window_attention) and apply "
            "the config overrides."
        )

    @staticmethod
    def _require_inputs(meta, rope, rope_head_dim) -> tuple[DeepSeekV41CPMetadata, int]:
        if not isinstance(meta, DeepSeekV41CPMetadata):
            raise ValueError(
                "DeepSeek V4.1 CP attention requires DeepSeekV41CPMetadata prepared "
                "by the model before tensor sharding."
            )
        if rope is None or rope_head_dim is None:
            raise ValueError(
                "DeepSeek V4.1 CP attention requires the outer layer's RoPE module."
            )
        return meta, int(rope_head_dim)


class CPCompressedSparseAttention2(
    _DeepSeekV41CPInnerAttention, CompressedSparseAttention2
):
    """CSA2 with local queries over the windowed raw prefix and per-doc banks."""

    @dataclass(kw_only=True, slots=True)
    class Config(CompressedSparseAttention2.Config, CPInnerAttention.Config):
        if TYPE_CHECKING:
            aux_loss: "CPSparseIndexerLoss.Config | None" = None

    def forward(
        self,
        q_THD,
        swa_k_TD,
        cmp_k_SD: dict[int, torch.Tensor],
        topk_indices_TK,
        topk_scores_TK,
        attn_sink,
        *,
        attention_metadata=None,
        aux_loss_denominator=None,
        padding_mask_T=None,
        indexer_features: IndexerFeatures | None = None,
        rope=None,
        rope_head_dim=None,
    ) -> torch.Tensor:
        meta, rope_head_dim = self._require_inputs(
            attention_metadata, rope, rope_head_dim
        )
        with spmd.no_typecheck():
            out_THD, lse_TH = self._run_local_sparse_attention(
                q_THD,
                swa_k_TD,
                cmp_k_SD,
                topk_indices_TK,
                attn_sink,
                meta,
                ratio=self.compress_ratio,
                window=self.window_size,
                scale=self.softmax_scale,
                rope=rope,
                rope_head_dim=rope_head_dim,
            )
            aux_loss = self.aux_loss if self.training else None
            if aux_loss is not None:
                if aux_loss_denominator is None:
                    raise RuntimeError(
                        "SparseIndexerLoss requires aux_loss_denominator."
                    )
                if not isinstance(aux_loss, CPSparseIndexerLoss):
                    raise TypeError(
                        "Cross-document CP requires CPSparseIndexerLoss; "
                        "apply DeepSeekV41CPTransform to the model config."
                    )
                out_THD = self._apply_aux_loss(
                    aux_loss,
                    q_THD.detach(),
                    cmp_k_SD,
                    topk_indices_TK,
                    topk_scores_TK,
                    lse_TH.detach(),
                    meta,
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

    if TYPE_CHECKING:
        __call__ = forward


class CPSlidingWindowAttention(_DeepSeekV41CPInnerAttention, SlidingWindowAttention):
    """The uncompressed layers: local queries over local KV plus the halo."""

    window_size: int
    softmax_scale: float

    @dataclass(kw_only=True, slots=True)
    class Config(SlidingWindowAttention.Config, CPInnerAttention.Config):
        pass

    def forward(
        self,
        q,
        swa_k,
        attn_sink,
        *,
        attention_metadata=None,
        rope=None,
        rope_head_dim=None,
    ) -> torch.Tensor:
        meta, rope_head_dim = self._require_inputs(
            attention_metadata, rope, rope_head_dim
        )
        with spmd.no_typecheck():
            out, _ = self._run_local_sparse_attention(
                q,
                swa_k,
                None,
                None,
                attn_sink,
                meta,
                ratio=0,
                window=self.window_size,
                scale=self.softmax_scale,
                rope=rope,
                rope_head_dim=rope_head_dim,
            )
        if spmd.is_type_checking():
            spmd.assert_type(out, spmd.get_local_type(q), spmd.get_partition_spec(q))
        return out

    if TYPE_CHECKING:
        __call__ = forward


# --- Outer attention ---


class CPAttention(Attention):
    """The V4.1 attention layer on per-document bank coordinates.

    ``Attention`` keeps its projections and cross-layer state threading; only
    the compressor / indexer / inner attention see per-document coordinates.
    The type is rewritten by ``DeepSeekV41CPTransform`` so the stock forward
    never runs the compressor/indexer on rank-local tensors. Cross-layer
    ``cmp_k`` / ``idx_k`` are keyed by document id because each document has
    its own exchanged bank; a single packed tensor would require slicing and
    per-document offsets on every layer.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Attention.Config):
        pass

    @staticmethod
    def _check_metadata(attention_metadata):
        if not isinstance(attention_metadata, DeepSeekV41CPMetadata):
            raise ValueError(
                "CPAttention requires DeepSeekV41CPMetadata prepared by "
                "DeepSeekV41CPTransform."
            )

    def _default_positions(self, x, attention_metadata):
        self._check_metadata(attention_metadata)
        return attention_metadata.query_coordinates(x.device)[1].to(torch.int32)

    def _apply_qkv_rope(self, q_nope, q_rope, kv_nope, kv_rope, positions):
        q_rope = self.rope(q_rope, positions=positions)
        q = torch.cat((q_nope, q_rope), dim=-1)
        # Keep the exchanged KV stream pre-RoPE: the inner attention rotates
        # each document's rows at document-local positions.
        kv = torch.cat((kv_nope, kv_rope), dim=-1)
        return q, kv

    def _run_compressor(self, x, positions, attention_metadata, cmp_k):
        self._check_metadata(attention_metadata)
        if self.compressor is None:
            return None, None
        plan = attention_metadata.plan(
            self.compress_ratio if self.compress_ratio else 1,
            self.inner_attention.window_size,
        )
        return cp_compressor(self.compressor, x, attention_metadata, plan, cmp_k)

    def _inner_attention_kwargs(self):
        return {"rope": self.rope, "rope_head_dim": self.rope_head_dim}


# --- Config rewrite ---


@dataclass(kw_only=True, slots=True)
class DeepSeekV41CPTransform(ModelConfigTransform):
    """Rewrite outer attention, inner attention, indexer and aux loss in one pass."""

    def transform(self, model):
        from torchtitan.config.transform import ContextParallelTransform
        from torchtitan.config.transform.base import convert_config_type

        layers = getattr(model, "layers", None)
        if not isinstance(layers, list):
            raise ValueError("DeepSeek V4.1 CP requires decoder layers.")

        for layer in layers:
            for _, attention, parent, field_name in layer.traverse(Attention.Config):
                if parent is None or field_name is None:
                    raise ValueError(
                        "DeepSeek V4.1 CP expects Attention.Config nested in a "
                        "decoder block."
                    )
                if isinstance(attention, CPAttention.Config):
                    continue
                setattr(
                    parent,
                    field_name,
                    convert_config_type(attention, CPAttention),
                )
            for _, indexer, parent, field_name in layer.traverse(
                HierarchicalIndexer.Config
            ):
                if parent is None or field_name is None:
                    raise ValueError(
                        "DeepSeek V4.1 CP expects HierarchicalIndexer.Config "
                        "nested in a decoder block."
                    )
                if isinstance(indexer, CPHierarchicalIndexer.Config):
                    continue
                setattr(
                    parent,
                    field_name,
                    convert_config_type(indexer, CPHierarchicalIndexer),
                )

        ContextParallelTransform(
            inner_attention_map={
                CompressedSparseAttention2: CPCompressedSparseAttention2,
                SlidingWindowAttention: CPSlidingWindowAttention,
            }
        ).transform(model)

        for layer in layers:
            inner = layer.attention.inner_attention
            aux_loss = getattr(inner, "aux_loss", None)
            if aux_loss is None:
                continue
            inner.aux_loss = convert_config_type(aux_loss, CPSparseIndexerLoss)
        return model
