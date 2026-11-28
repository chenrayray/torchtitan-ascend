# SPDX-License-Identifier: Apache-2.0
"""DSA context parallelism with local Q and document-causal compact K/V.

T = local query tokens, S = key tokens, H = heads, E = query channels,
L = latent channels, R = shared tail channels, C = L + R.
"""

from bisect import bisect_right
from dataclasses import dataclass
from itertools import accumulate, pairwise

import spmd_types as spmd
import torch
import torch.distributed as dist
import torch.nn.functional as F
import torch_remat as remat
from torchtitan.config import derive, override
from torchtitan.distributed.context_parallel import cp_all_gather_tensors
from torchtitan.distributed.parallelism_context import MeshAxisName
from torchtitan.distributed.spmd_types import spmd_mesh_group
from torchtitan.models.base.module import Module
from torchtitan.models.common.attention import (
    create_varlen_metadata_for_document,
    VarlenAttentionMetadata,
)
from torchtitan.models.common.attention.cp_attention import CPInnerAttention

from torchtitan_ascend.models.kimi_k3_1.dsa import (
    _hadamard,
    Indexer,
    IndexerFeatures,
    KimiDSALatentAttention,
    select_topk,
)

from .dsa import AscendDSALatentAttention, AscendLightningIndexer
from .lig_kl import AscendLIGAttention


def _cp_remat_region(module: Module, function, name: str):
    return remat.region(
        function,
        module.remat_region_name(name),
        recompute=module.remat_should_recompute("inner_attention"),
    )


class _DispatchKVPrefix(torch.autograd.Function):
    """Send suffixes of the local shard to later ranks in the same document."""

    @staticmethod
    def forward(ctx, kv_TC, send_splits, recv_splits, group):
        ctx.send_splits = send_splits
        ctx.recv_splits = recv_splits
        ctx.group = group
        ctx.local_tokens = kv_TC.size(0)
        parts = [kv_TC[-count:] for count in send_splits if count]
        send = torch.cat(parts) if parts else kv_TC[:0]
        prefix = kv_TC.new_empty((sum(recv_splits), kv_TC.size(1)))
        dist.all_to_all_single(
            prefix, send, list(recv_splits), list(send_splits), group
        )
        # Source ranks are in sequence order. The entire local shard follows them.
        return torch.cat((prefix, kv_TC))

    @staticmethod
    def backward(ctx, grad_SC):
        local_tokens = ctx.local_tokens
        remote = grad_SC.new_empty((sum(ctx.send_splits), grad_SC.size(1)))
        dist.all_to_all_single(
            remote,
            grad_SC[:-local_tokens].contiguous(),
            list(ctx.send_splits),
            list(ctx.recv_splits),
            ctx.group,
        )
        # Several consumers may use the same suffix. Accumulate in rank order
        # at the owner with the same reduction precision as the indexer gather.
        local = grad_SC[-local_tokens:].to(
            torch.promote_types(grad_SC.dtype, torch.float32), copy=True
        )
        offset = 0
        for count in ctx.send_splits:
            if count:
                local[-count:].add_(remote.narrow(0, offset, count))
                offset += count
        return local.to(grad_SC.dtype), None, None, None


@dataclass(frozen=True, slots=True)
class DSACPMetadata:
    varlen: VarlenAttentionMetadata
    key_start: int
    key_end: int
    send_splits: tuple[int, ...]
    recv_splits: tuple[int, ...]

    @staticmethod
    def require(metadata: object) -> "DSACPMetadata":
        if not isinstance(metadata, DSACPMetadata):
            raise ValueError("DSA CP requires prepared packed CP metadata.")
        return metadata

    def dispatch_main_kv(
        self, kv_latent_TL: torch.Tensor, k_shared_TR: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.send_splits:
            return kv_latent_TL, k_shared_TR
        group = spmd_mesh_group(MeshAxisName.CP)
        if group is None:
            raise RuntimeError("DSA CP prefix dispatch requires an active CP group.")
        with spmd.no_typecheck():
            kv_TC = torch.cat((kv_latent_TL, k_shared_TR), dim=-1)
            kv_SC = _DispatchKVPrefix.apply(
                kv_TC, self.send_splits, self.recv_splits, group
            )
            latent, tail = kv_SC.split(
                (kv_latent_TL.size(1), k_shared_TR.size(1)), dim=-1
            )
            return latent.to(kv_latent_TL.dtype), tail.to(k_shared_TR.dtype)


def prepare_dsa_cp_metadata(
    metadata: VarlenAttentionMetadata, *, rank: int, world_size: int
) -> DSACPMetadata:
    """Keep intersecting documents, with each key segment ending at its last Q."""
    boundaries = metadata.cu_seq_q.tolist()
    if metadata.cu_seq_k is not metadata.cu_seq_q and (
        boundaries != metadata.cu_seq_k.tolist()
    ):
        raise ValueError("DSA CP requires matching global self-attention offsets.")
    if (
        len(boundaries) < 2
        or boundaries[0] != 0
        or boundaries[-1] <= 0
        or boundaries[-1] % world_size
        or any(end < begin for begin, end in pairwise(boundaries))
    ):
        raise ValueError("DSA CP requires valid, evenly divisible packed tokens.")
    local_tokens = boundaries[-1] // world_size
    query_start, query_end = rank * local_tokens, (rank + 1) * local_tokens
    query_lengths, key_lengths = [], []
    for doc_start, doc_end in pairwise(boundaries):
        start, end = max(doc_start, query_start), min(doc_end, query_end)
        if start < end:
            query_lengths.append(end - start)
            key_lengths.append(end - doc_start)
    varlen = VarlenAttentionMetadata(
        cu_seq_q=metadata.cu_seq_q.new_tensor(
            list(accumulate(query_lengths, initial=0))
        ),
        cu_seq_k=metadata.cu_seq_k.new_tensor(list(accumulate(key_lengths, initial=0))),
        max_q=max(query_lengths),
        max_k=max(key_lengths),
    )
    # The first local query can reach back to the start of its document.
    # Later documents in this shard already have all their keys locally.
    shard_starts = range(0, boundaries[-1], local_tokens)
    doc_starts = [boundaries[bisect_right(boundaries, pos) - 1] for pos in shard_starts]

    def remote_rows(owner: int, consumer: int) -> int:
        if owner >= consumer:
            return 0
        start = max(shard_starts[owner], doc_starts[consumer])
        return max(0, shard_starts[owner] + local_tokens - start)

    # Skip the collective only when every rank starts on a document boundary.
    send_splits = recv_splits = ()
    if any(doc != shard for doc, shard in zip(doc_starts, shard_starts, strict=True)):
        send_splits = tuple(remote_rows(rank, peer) for peer in range(world_size))
        recv_splits = tuple(remote_rows(peer, rank) for peer in range(world_size))
    return DSACPMetadata(varlen, doc_starts[rank], query_end, send_splits, recv_splits)


class AllToAllVDSALatentAttention(
    KimiDSALatentAttention, CPInnerAttention[VarlenAttentionMetadata, DSACPMetadata]
):
    @dataclass(kw_only=True, slots=True)
    class Config(KimiDSALatentAttention.Config, CPInnerAttention.Config):
        @staticmethod
        def build_attention_metadata(  # pyrefly: ignore [bad-override]
            positions: torch.Tensor,
            *,
            padding_mask: torch.Tensor | None = None,
            max_num_documents: int | None = None,
            max_context_length: int | None = None,
        ) -> VarlenAttentionMetadata:
            # Validate the global mask before CP sharding. Masks may change only
            # where positions reset, including at a boundary between two ranks.
            if padding_mask is not None:
                torch._assert_async(
                    (
                        padding_mask[1:].eq(padding_mask[:-1]) | positions[1:].eq(0)
                    ).all(),
                    "DSA CP requires document-aligned padding.",
                )
            return create_varlen_metadata_for_document(
                positions,
                padding_mask=padding_mask,
                max_num_documents=max_num_documents,
                max_context_length=max_context_length,
            )

    @staticmethod
    def prepare_cp_metadata(
        attention_metadata: VarlenAttentionMetadata, *, permutation: torch.Tensor | None
    ) -> DSACPMetadata:
        if permutation is not None:
            raise ValueError(
                "DSA CP requires contiguous shards without a load balancer."
            )
        group = spmd_mesh_group(MeshAxisName.CP)
        if group is None:
            raise RuntimeError("DSA CP requires an active multi-rank CP group.")
        return prepare_dsa_cp_metadata(
            attention_metadata, rank=group.rank(), world_size=group.size()
        )

    def forward(
        self,
        q_THE: torch.Tensor,
        kv_latent_TL: torch.Tensor,
        k_shared_TR: torch.Tensor,
        *,
        attention_metadata: VarlenAttentionMetadata | DSACPMetadata | None = None,
        **kwargs,
    ) -> torch.Tensor:
        metadata = DSACPMetadata.require(attention_metadata)
        kv_latent_SL, k_shared_SR = _cp_remat_region(
            self, metadata.dispatch_main_kv, "cp_kv_all_to_all"
        )(kv_latent_TL, k_shared_TR)
        remat.recompute_needs_tensor(kv_latent_SL, k_shared_SR)
        return super().forward(
            q_THE,
            kv_latent_SL,
            k_shared_SR,
            attention_metadata=metadata.varlen,
            **kwargs,
        )


class AllGatherDSAIndexer(Indexer):
    """Select keys from the gathered prefix and retain their KL gradient path."""

    @dataclass(kw_only=True, slots=True)
    class Config(Indexer.Config):
        pass

    def _select(
        self,
        q_THDi,
        k_TDi,
        weights_TH,
        *,
        attention_metadata,
        padding_mask_T,
        return_scores,
    ):
        # Local queries are the suffix of the visible packed key range.
        return select_topk(
            q_THDi,
            k_TDi,
            weights_TH,
            top_k=self.index_topk,
            attention_metadata=attention_metadata,
            padding_mask_T=padding_mask_T,
            return_scores=return_scores,
            query_offset=k_TDi.size(0) - q_THDi.size(0),
        )

    def forward(
        self,
        x_TD: torch.Tensor,
        q_latent_TA: torch.Tensor,
        *,
        attention_metadata: VarlenAttentionMetadata | DSACPMetadata | None,
        padding_mask_T: torch.Tensor | None,
        return_scores: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None, IndexerFeatures]:
        metadata = DSACPMetadata.require(attention_metadata)
        q_THDi = self.wq_b(q_latent_TA).unflatten(
            -1, (self.num_index_heads, self.index_head_dim)
        )
        k_TDi = self.wk(x_TD)
        remat.recompute_needs_tensor(q_THDi, k_TDi)
        k_TDi = self.k_norm(k_TDi)
        weights_TH = F.linear(x_TD.float(), self.weights_proj.weight.float()) * (
            self.num_index_heads**-0.5 * self.index_head_dim**-0.5
        )
        if self.apply_hadamard:
            q_THDi = _hadamard(q_THDi)
            k_TDi = _hadamard(k_TDi)
        remat.recompute_needs_tensor(q_THDi, k_TDi)
        (all_keys,) = _cp_remat_region(
            self, cp_all_gather_tensors, "cp_indexer_all_gather"
        )((k_TDi,), reduce_dtype=torch.float32)
        remat.recompute_needs_tensor(all_keys)
        with spmd.no_typecheck():
            k_SDi = all_keys[metadata.key_start : metadata.key_end]
        remat.recompute_needs_tensor(k_SDi)
        varlen = metadata.varlen
        # A live query can only select live keys from its own document.
        # The CP1 indexer's padding check assumes identical Q and K offsets.
        indices_TK, scores_TK = self._select(
            q_THDi,
            k_SDi,
            weights_TH,
            attention_metadata=varlen,
            padding_mask_T=None,
            return_scores=return_scores,
        )
        if padding_mask_T is not None:
            indices_TK = indices_TK.masked_fill(padding_mask_T[:, None], -1)
            if scores_TK is not None:
                scores_TK = scores_TK.masked_fill(padding_mask_T[:, None], -torch.inf)
        # The fused backward expects the configured Top-K even on short prefixes.
        missing = self.index_topk - indices_TK.size(1)
        if missing:
            indices_TK = F.pad(indices_TK, (0, missing), value=-1)
            if scores_TK is not None:
                scores_TK = F.pad(scores_TK, (0, missing), value=-torch.inf)
        return indices_TK, scores_TK, IndexerFeatures(q_THDi, k_SDi, weights_TH)


class AscendCPSparseAttention(AllToAllVDSALatentAttention, AscendDSALatentAttention):
    @dataclass(kw_only=True, slots=True)
    class Config(AllToAllVDSALatentAttention.Config, AscendDSALatentAttention.Config):
        pass


@override(target=AllToAllVDSALatentAttention.Config, exact=True)
def npu_cp_sfa(
    config: AllToAllVDSALatentAttention.Config,
) -> AscendCPSparseAttention.Config:
    return derive(config, AscendCPSparseAttention.Config)


class AscendCPIndexer(AscendLightningIndexer, AllGatherDSAIndexer):
    @dataclass(kw_only=True, slots=True)
    class Config(AscendLightningIndexer.Config, AllGatherDSAIndexer.Config):
        pass


@override(target=AllGatherDSAIndexer.Config, exact=True)
def npu_cp_lightning_indexer(
    config: AllGatherDSAIndexer.Config,
) -> AscendCPIndexer.Config:
    return derive(config, AscendCPIndexer.Config)


class AscendCPLIGAttention(AllToAllVDSALatentAttention, AscendLIGAttention):
    @dataclass(kw_only=True, slots=True)
    class Config(AllToAllVDSALatentAttention.Config, AscendLIGAttention.Config):
        pass


@override(target=AllToAllVDSALatentAttention.Config, exact=True)
def npu_cp_lig_kl(
    config: AllToAllVDSALatentAttention.Config,
) -> AscendCPLIGAttention.Config:
    return derive(config, AscendCPLIGAttention.Config)
