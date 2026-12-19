# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Qwen Sparse Attention with complete-block selection and indexer distillation."""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, cast, NamedTuple, TYPE_CHECKING

import spmd_types as spmd

import torch
import torch.nn.functional as F
import torch_remat as remat
from torch.distributed._functional_collectives import all_reduce, wait_tensor
from torch.utils.checkpoint import checkpoint

from torchtitan.config import Function
from torchtitan.distributed.local_compile import local_compile
from torchtitan.distributed.spmd_types import spmd_mesh_group, spmd_mesh_size
from torchtitan.models.base.module import Module
from torchtitan.models.common import Linear
from torchtitan.models.common.attention import (
    AttentionMetadata,
    InnerAttention,
    local_head_split,
)
from torchtitan.models.common.attn_gym import lightning_indexer
from torchtitan.models.common.aux_loss import AuxLoss

from torchtitan.models.common.linear import maybe_gather_tp_input
from torchtitan.models.qwen3_5.model import OffsetRMSNorm, Qwen35Attention
from torchtitan.models.qwen3_5.rope import MRoPE as Qwen35MRoPE

from torchtitan_ascend.models.qwen3_8_flash_next.embedding import document_starts
from torchtitan_ascend.models.qwen3_8_flash_next.sparse_v import (
    _reference_gather_attn_sparse_v,
)

# T = packed tokens, U = valid tokens, G = complete blocks, R = block size,
# B = selected blocks, J = selected tokens including the incomplete tail,
# H = query or KV heads, K = head dimension, V = value dimension,
# D = model dimension, Q = query chunk, C = projection channels.


class SplitLinear(Linear):
    """Keep projection and gate parameters separate, with grouped output order."""

    @dataclass(kw_only=True, slots=True)
    class Config(Linear.Config):
        projection: Linear.Config
        gates: Linear.Config
        num_groups: int
        param_init: dict[str, Callable] | None = field(default_factory=dict)
        if TYPE_CHECKING:
            bias: bool
            num_linears: int
            in_features: int
            out_features: int

        def __post_init__(self) -> None:
            if any(
                linear.bias or linear.num_linears != 1
                for linear in (self, self.projection, self.gates)
            ):
                raise ValueError("SplitLinear requires one bias-free projection")
            if self.num_groups < 1 or any(
                linear.out_features % self.num_groups
                for linear in (self.projection, self.gates)
            ):
                raise ValueError("SplitLinear projections must contain whole groups")
            if any(
                linear.in_features != self.in_features
                for linear in (self.projection, self.gates)
            ) or self.out_features != (
                self.projection.out_features + self.gates.out_features
            ):
                raise ValueError("SplitLinear dimensions must match its projections")

    if TYPE_CHECKING:
        weight: Any

    def __init__(self, config: Config):
        super().__init__(config)
        del self.weight
        self.projection = config.projection.build()
        self.gates = config.gates.build()
        self.projection_channels_per_group = (
            config.projection.out_features // config.num_groups
        )
        # Split gates by their fixed per-group width, not by the projection's
        # local group count: under TP the SPMD checker reads a passed size as
        # global, and the local count differs from the global one.
        self.gate_channels_per_group = config.gates.out_features // config.num_groups

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        projection_THC = self.projection(input).unflatten(
            -1, (-1, self.projection_channels_per_group)
        )
        gates_THC = self.gates(input).unflatten(-1, (-1, self.gate_channels_per_group))
        remat.recompute_needs_tensor(projection_THC, gates_THC)
        return torch.cat((projection_THC, gates_THC), -1).flatten(-2)


class MRoPE(Qwen35MRoPE):
    """Reuse Qwen3.5's position selection with activation-dtype rotation."""

    @dataclass(kw_only=True, slots=True)
    class Config(Qwen35MRoPE.Config):
        pass

    def _reshape_cache(self, query, positions=None):
        if positions is not None and positions.ndim == 3:
            if (
                positions.shape != (query.size(0), 1, 2 * query.size(-1))
                or not positions.is_floating_point()
            ):
                raise ValueError("invalid prepared QSA cos/sin tensor")
            return positions
        return super()._reshape_cache(query, positions)

    @staticmethod
    def apply_rotary_emb(
        query: torch.Tensor,
        key: torch.Tensor | None,
        rope_cache: torch.Tensor,
        *,
        inverse: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if inverse:
            raise NotImplementedError("MRoPE does not support inverse rotation")
        rotary_dim = query.shape[-1]
        # NOTE: Preserve HF Flash-Next numerics by casting cos/sin to the
        # activation dtype before rotation. FP32 rotation followed by a final
        # cast changes BF16 rounding.
        cos_T1F = rope_cache[..., :rotary_dim].to(query.dtype)
        sin_T1F = rope_cache[..., rotary_dim:].to(query.dtype)

        def rotate(x_THF: torch.Tensor) -> torch.Tensor:
            first_THF, second_THF = x_THF.chunk(2, -1)
            return x_THF * cos_T1F + torch.cat((-second_THF, first_THF), -1) * sin_T1F

        query_THF = rotate(query)
        return query_THF if key is None else (query_THF, rotate(key))


@local_compile("indexer_scores", batch_invariant=True)
def _selected_block_scores(query_QHK, key_GK, blocks_QB, *, scale):
    """Indexer logits of the selected blocks; -inf marks unused slots.

    One dense Q x G GEMM, then a gather. Gathering Q x B keys instead turns the
    backward into a scatter-add into key_GK, about 30x slower at T=4096.
    Compiled, the fp32 Q x H x G scores are not written back for the ReLU,
    head sum and gather.
    """
    scores_QHG = torch.einsum("qhk,gk->qhg", query_QHK, key_GK)
    scores_QG = scores_QHG.relu().sum(1) * scale
    return scores_QG.gather(-1, blocks_QB.clamp_min(0)).masked_fill(
        blocks_QB < 0, -torch.inf
    )


def selected_block_scores(query_THK, key_GK, blocks_TB, *, chunk_size):
    """Compute differentiable scores for selected blocks in query chunks."""
    selected_scores = []
    query_THK, key_GK = query_THK.float(), key_GK.float()
    for start in range(0, query_THK.size(0), chunk_size):
        stop = start + chunk_size
        # Checkpoint per chunk: saving dense Q x G scores is quadratic storage.
        selected_scores.append(
            checkpoint(
                _selected_block_scores,
                query_THK[start:stop],
                key_GK,
                blocks_TB[start:stop],
                scale=query_THK.size(-1) ** -0.5,
                use_reentrant=False,
                preserve_rng_state=False,
            )
        )
    return torch.cat(selected_scores)


class QSAIndexMetadata(NamedTuple):
    """Document-local complete blocks and tails shared by all QSA layers.

    Built once per microbatch, so the data-dependent shapes below cost one set
    of host syncs instead of one per QSA layer and pass.
    """

    valid_indices_U: torch.Tensor  # noqa: N815
    document_U: torch.Tensor  # noqa: N815
    cu_seqlens: torch.Tensor
    cu_seqlens_k: torch.Tensor
    block_indices_GR: torch.Tensor  # noqa: N815
    tail_indices_TR: torch.Tensor  # noqa: N815

    @classmethod
    def from_inputs(cls, document_positions_T, *, padding_mask_T, compress_ratio):
        num_tokens = document_positions_T.numel()
        indices_T = torch.arange(num_tokens, device=document_positions_T.device)
        starts_T = document_starts(document_positions_T)
        valid_T = (
            torch.ones_like(indices_T, dtype=torch.bool)
            if padding_mask_T is None
            else ~padding_mask_T
        )
        counts_T = valid_T.long().cumsum(0)
        start_counts_T = F.pad(counts_T[:-1], (1, 0))[starts_T]
        local_counts_T = counts_T - start_counts_T
        valid_indices_U = valid_T.nonzero().flatten()
        block_ends_G = (
            (valid_T & (local_counts_T.remainder(compress_ratio) == 0))
            .nonzero()
            .flatten()
        )
        block_indices_GR = valid_indices_U[
            counts_T[block_ends_G, None]
            - compress_ratio
            + torch.arange(compress_ratio, device=document_positions_T.device)
        ]
        tail_count_T = local_counts_T.remainder(compress_ratio)
        tail_offsets_TR = torch.arange(
            compress_ratio - 1, device=document_positions_T.device
        ).expand(num_tokens, -1)
        tail_slots_TR = counts_T[:, None] - tail_count_T[:, None] + tail_offsets_TR
        # The extra entry makes all-padding documents a well-defined empty selection.
        tail_indices_TR = F.pad(valid_indices_U, (0, 1))[
            tail_slots_TR.clamp_max(valid_indices_U.numel())
        ]
        tail_indices_TR = tail_indices_TR.masked_fill(
            ~(valid_T[:, None] & (tail_offsets_TR < tail_count_T[:, None])), -1
        )
        # lightning_indexer's varlen layout over valid tokens.
        starts_U = starts_T[valid_indices_U]
        new_document_U = F.pad(starts_U[1:] != starts_U[:-1], (1, 0), value=True)
        document_U = new_document_U.cumsum(0) - 1
        tokens_N = torch.bincount(document_U)
        cu_seqlens = F.pad(tokens_N.cumsum(0), (1, 0)).int()
        cu_seqlens_k = F.pad((tokens_N // compress_ratio).cumsum(0), (1, 0)).int()
        return cls(
            valid_indices_U,
            document_U,
            cu_seqlens,
            cu_seqlens_k,
            block_indices_GR,
            tail_indices_TR,
        )

    def annotate_spmd_types(self) -> None:
        # Valid tokens and documents are rank-local and data-dependent.
        types_local = {"dp": spmd.V, "cp": spmd.V, "tp": spmd.R}
        types_TR = spmd.SpmdType(
            {"dp": spmd.V, "cp": spmd.V, "tp": spmd.R},
            spmd.PartitionSpec(("dp", "cp"), None),
        )
        for tensor in (
            self.valid_indices_U,
            self.document_U,
            self.cu_seqlens,
            self.cu_seqlens_k,
        ):
            spmd.assert_type(tensor, types_local)
        spmd.assert_type(self.block_indices_GR, types_TR)
        spmd.assert_type(self.tail_indices_TR, types_TR)


class QSAIndexer(Module):
    """Score average-pooled complete blocks; always keep the incomplete tail."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        num_heads: int
        head_dim: int
        rotary_dim: int
        token_budget: int
        compress_ratio: int
        index_qk_proj: Linear.Config
        q_layernorm: OffsetRMSNorm.Config
        k_layernorm: OffsetRMSNorm.Config
        rope: MRoPE.Config
        # Dense fp32 Q x H x G scores per chunk: 16 MiB at T=4096, 128 MiB at 32K.
        chunk_size: int = 1024
        # An index kernel returns packed token IDs and differentiable block scores.
        index_kernel: Function.Config | None = None

        def __post_init__(self):
            if (
                min(self.num_heads, self.head_dim, self.compress_ratio, self.chunk_size)
                <= 0
            ):
                raise ValueError(
                    "Indexer head counts, dimensions and chunk sizes must be positive"
                )
            if (
                self.token_budget < self.compress_ratio
                or self.token_budget % self.compress_ratio
            ):
                raise ValueError(
                    "token_budget must be a positive multiple of compress_ratio"
                )
            if not 0 < self.rotary_dim <= self.head_dim or self.rotary_dim % 2:
                raise ValueError("rotary_dim must be positive, even and <= head_dim")

    def __init__(self, config: Config):
        super().__init__()
        self.num_heads = config.num_heads
        self.head_dim = config.head_dim
        self.rotary_dim = config.rotary_dim
        self.compress_ratio = config.compress_ratio
        self.block_topk = config.token_budget // config.compress_ratio
        self.chunk_size = config.chunk_size
        self.index_kernel = (
            config.index_kernel.build() if config.index_kernel is not None else None
        )
        self.index_qk_proj = config.index_qk_proj.build()
        self.q_layernorm = config.q_layernorm.build()
        self.k_layernorm = config.k_layernorm.build()
        self.rope = config.rope.build()

    def _rotate(self, x_THK: torch.Tensor, positions_T: torch.Tensor) -> torch.Tensor:
        rotary_THR = x_THK[..., : self.rotary_dim]
        rotary_THR, _ = self.rope(rotary_THR, rotary_THR, positions_T)
        return torch.cat((rotary_THR, x_THK[..., self.rotary_dim :]), -1)

    def forward(
        self,
        x_TD: torch.Tensor,
        *,
        positions: torch.Tensor,
        document_positions_T: torch.Tensor,
        padding_mask_T: torch.Tensor | None = None,
        metadata: QSAIndexMetadata | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        num_tokens = x_TD.shape[0]
        qk_TC = self.index_qk_proj(x_TD)
        remat.recompute_needs_tensor(qk_TC)
        query_TC, raw_key_TK = qk_TC.split(
            (self.num_heads * self.head_dim, self.head_dim), -1
        )
        query_THK = self._rotate(
            self.q_layernorm(query_TC.unflatten(-1, (self.num_heads, self.head_dim))),
            positions,
        )
        if metadata is None:
            metadata = QSAIndexMetadata.from_inputs(
                document_positions_T,
                padding_mask_T=padding_mask_T,
                compress_ratio=self.compress_ratio,
            )
        block_indices_GR, tail_indices_TR = (
            metadata.block_indices_GR,
            metadata.tail_indices_TR,
        )
        num_blocks = block_indices_GR.shape[0]
        pooled_GK = raw_key_TK[block_indices_GR].float().mean(1).to(raw_key_TK.dtype)
        key_GK = self._rotate(
            self.k_layernorm(pooled_GK).unsqueeze(1), positions[block_indices_GR[:, 0]]
        ).squeeze(1)
        if self.index_kernel is not None:
            return self.index_kernel(
                query_THK,
                key_GK,
                metadata,
                padding_mask_T=padding_mask_T,
                topk=self.block_topk,
                ratio=self.compress_ratio,
                chunk_size=self.chunk_size,
            )
        num_selected = min(self.block_topk, num_blocks)
        blocks_TB: Any = torch.full(
            (num_tokens, num_selected), -1, dtype=torch.long, device=x_TD.device
        )
        if num_selected:
            with torch.no_grad():
                blocks_UB = self._select_blocks(
                    query_THK, key_GK, metadata, num_selected=num_selected
                )
            blocks_TB[metadata.valid_indices_U] = blocks_UB
        tokens_TBR = block_indices_GR[blocks_TB.clamp_min(0)].masked_fill(
            (blocks_TB < 0).unsqueeze(-1), -1
        )
        selected_indices_TJ = torch.cat(
            (tokens_TBR.flatten(-2), tail_indices_TR), -1
        ).int()
        return selected_indices_TJ, selected_block_scores(
            query_THK, key_GK, blocks_TB, chunk_size=self.chunk_size
        )

    def _select_blocks(self, query_THK, key_GK, metadata, *, num_selected):
        """Top-k complete blocks per valid query with Attention Gym's lightning_indexer.

        lightning_indexer groups each document's tokens into compress_ratio-token
        candidates. Run it over valid tokens only, so padding never forms or splits
        a block and the candidates are exactly ``QSAIndexMetadata``'s blocks.
        Scores rank as sum_h relu(q_h . k); the positive scale is irrelevant.

        Returns:
            ``blocks_UB``: each valid token's selected global block ids in
            ascending order, -1 after the valid ones.
        """
        query_UHK = query_THK[metadata.valid_indices_U]
        local_UB = lightning_indexer(
            query_UHK.unsqueeze(0),
            key_GK.unsqueeze(0),
            query_UHK.new_ones(1, *query_UHK.shape[:2]),
            num_selected,
            causal=True,
            compress_ratio=self.compress_ratio,
            cu_seqlens=metadata.cu_seqlens,
            cu_seqlens_k=metadata.cu_seqlens_k,
            impl="reference",
        ).squeeze(0)
        num_blocks = key_GK.shape[0]
        # Document-local -> global block ids; sort for a backend-independent order.
        blocks_UB = (
            torch.where(
                local_UB >= 0,
                local_UB + metadata.cu_seqlens_k[metadata.document_U, None],
                num_blocks,
            )
            .sort(-1)
            .values
        )
        return blocks_UB.masked_fill(blocks_UB == num_blocks, -1).long()


class QSAIndexerLoss(AuxLoss):
    """KL loss on selected complete blocks from the report's sparse training stage."""

    @dataclass(kw_only=True, slots=True)
    class Config(AuxLoss.Config):
        pass

    @staticmethod
    def block_kl(scores_QB: torch.Tensor, teacher_QB: torch.Tensor) -> torch.Tensor:
        valid_QB = scores_QB.isfinite()
        log_probs_QB = F.log_softmax(
            scores_QB.masked_fill(~valid_QB, torch.finfo(torch.float32).min), -1
        )
        teacher_QB = teacher_QB.detach() * valid_QB
        teacher_QB = teacher_QB / teacher_QB.sum(-1, keepdim=True).clamp_min(1e-30)
        return (torch.xlogy(teacher_QB, teacher_QB) - teacher_QB * log_probs_QB).sum()


class QSAInnerAttention(InnerAttention):
    """Reference attention over the indexer's selected tokens.

    The selected blocks and the incomplete tail are sparse KV indices into the
    packed sequence; there is no sliding window. The indexer teacher is
    computed per query chunk of ``chunk_size`` to bound its Q x H x J logits.
    """

    if TYPE_CHECKING:
        training: bool

    @dataclass(kw_only=True, slots=True)
    class Config(InnerAttention.Config):
        compress_ratio: int
        indexer_loss: QSAIndexerLoss.Config | None = None
        # Limit the temporary gathered keys and logits to one query chunk.
        chunk_size: int = 512
        # Upper bound for one reference gather call; keeps the [T, J] slots small.
        attention_chunk_size: int = 512
        # "reference" runs the selected-token gather; "fusion" runs the full-KV
        # npu_fusion_attention with a block mask. A configured kernel replaces
        # only the attention computation and shares the same indexer loss.
        attention_impl: str | Function.Config = "reference"
        # Fusion materializes a [T, T] bool mask over the packed tokens: 64 MiB
        # at T=8K, 256 MiB at T=16K. Cap at 16K so the 8192 tokens/rank
        # baseline keeps fusion, while longer packing falls back to the
        # chunked reference gather. (The reference implementation's own 4K
        # boundary is per sample, this limit is per packed call.)
        fusion_max_tokens: int = 16384

        @property
        def is_full_attention(self) -> bool:
            return True

        def build_attention_metadata(
            self, positions, *, padding_mask=None, **kwargs
        ) -> AttentionMetadata:
            # Decoder dispatches this metadata only to QSA by inner-attention type.
            return cast(
                AttentionMetadata,
                QSAIndexMetadata.from_inputs(
                    positions,
                    padding_mask_T=padding_mask,
                    compress_ratio=self.compress_ratio,
                ),
            )

    def __init__(self, config: Config):
        super().__init__()
        self.compress_ratio = config.compress_ratio
        self.chunk_size = config.chunk_size
        self.attention_chunk_size = config.attention_chunk_size
        if self.attention_chunk_size <= 0:
            raise ValueError("attention_chunk_size must be positive")
        if isinstance(config.attention_impl, Function.Config):
            self.attention_impl = config.attention_impl.build()
        elif config.attention_impl in ("reference", "fusion"):
            self.attention_impl = config.attention_impl
        else:
            raise ValueError(
                "Expected reference, fusion or a configured QSA attention kernel"
            )
        self.fusion_max_tokens = config.fusion_max_tokens
        if self.fusion_max_tokens <= 0:
            raise ValueError("fusion_max_tokens must be positive")
        self.indexer_loss = (
            config.indexer_loss.build() if config.indexer_loss is not None else None
        )

    @torch.no_grad()
    def _teacher(self, query_THK, key_THK, selected_indices_TJ, num_blocks, *, scale):
        """Head-mean softmax over the selected tokens, max-pooled per complete block.

        Query head h reads KV head h // R. Per chunk, one gather of the selected
        keys feeds one batched GEMM per KV head over strided views. The logits
        use at least FP32 precision and include the scale and padding mask.
        """
        # Pad J to a multiple of 8 with masked slots.
        selected_indices_TJ = F.pad(
            selected_indices_TJ, (0, -selected_indices_TJ.shape[1] % 8), value=-1
        )
        num_tokens, num_heads = query_THK.shape[:2]
        num_kv_heads, num_selected = key_THK.shape[1], selected_indices_TJ.shape[1]
        group_size = num_heads // num_kv_heads
        logits_dtype = torch.promote_types(query_THK.dtype, torch.float32)
        query_THK, key_THK = query_THK.to(logits_dtype), key_THK.to(logits_dtype)
        query_TGRK = query_THK.unflatten(1, (num_kv_heads, group_size))
        valid_TJ: Any = selected_indices_TJ >= 0
        mask_T1J = (
            torch.zeros_like(valid_TJ, dtype=logits_dtype)
            .masked_fill_(~valid_TJ, torch.finfo(logits_dtype).min)
            .unsqueeze(1)
        )
        key_indices_TJ = selected_indices_TJ.clamp_min(0)
        num_global_heads = num_heads * spmd_mesh_size("tp")
        tp_group = spmd_mesh_group("tp")
        teacher_blocks = []
        for start in range(0, num_tokens, self.chunk_size):
            stop = min(start + self.chunk_size, num_tokens)
            keys_QJGK = key_THK[key_indices_TJ[start:stop]]
            logits_GQRJ = mask_T1J.new_empty(
                num_kv_heads, stop - start, group_size, num_selected
            )
            for g in range(num_kv_heads):
                torch.baddbmm(
                    mask_T1J[start:stop],
                    query_TGRK[start:stop, g],
                    keys_QJGK[:, :, g].transpose(1, 2),
                    alpha=scale,
                    out=logits_GQRJ[g],
                )
            teacher_QJ = (
                logits_GQRJ.softmax(-1).sum((0, 2))
                / num_global_heads
                * valid_TJ[start:stop]
            )
            teacher_QJ = teacher_QJ[:, : num_blocks * self.compress_ratio]
            if tp_group is not None:
                # Each TP rank holds a slice of the query heads; reduce the
                # probability sums before max-pooling so the KL target matches
                # the global-head target.
                teacher_QJ = wait_tensor(all_reduce(teacher_QJ, "sum", tp_group))
            teacher_blocks.append(
                teacher_QJ.unflatten(-1, (num_blocks, self.compress_ratio)).amax(-1)
            )
        return torch.cat(teacher_blocks)

    def _fusion_attention(
        self,
        query_THK: torch.Tensor,
        key_THK: torch.Tensor,
        value_THV: torch.Tensor,
        selected_indices_TJ: torch.Tensor,
        *,
        scale: float,
    ) -> torch.Tensor:
        """Attend over the full KV with a block mask on npu_fusion_attention."""
        if query_THK.device.type != "npu":
            raise RuntimeError("QSA fusion attention is implemented for Ascend NPUs")
        import torch_npu

        num_tokens, num_heads = query_THK.shape[:2]
        allowed = torch.zeros(
            (num_tokens, num_tokens), dtype=torch.bool, device=query_THK.device
        )
        valid = selected_indices_TJ >= 0
        rows = torch.arange(num_tokens, device=query_THK.device)[:, None].expand_as(
            selected_indices_TJ
        )
        allowed[rows[valid], selected_indices_TJ[valid]] = True
        # Selection is causal by construction; the tril keeps padding rows safe.
        allowed.tril_()
        empty = ~allowed.any(dim=1)
        if bool(empty.any()):
            # Keep one unmasked slot so the softmax is well defined; the
            # output of these rows is zeroed below, matching the reference.
            allowed[empty, 0] = True
        # Reuse the same buffer for the mask: the kernel wants True = masked.
        allowed.logical_not_()
        blocked = allowed
        output = torch_npu.npu_fusion_attention(
            query_THK.transpose(0, 1).unsqueeze(0).contiguous(),
            key_THK.transpose(0, 1).unsqueeze(0).contiguous(),
            value_THV.transpose(0, 1).unsqueeze(0).contiguous(),
            num_heads,
            "BNSD",
            atten_mask=blocked.contiguous(),
            scale=scale,
            keep_prob=1.0,
            sparse_mode=0,
            inner_precise=2,
        )[0]
        output = output.squeeze(0).transpose(0, 1)
        if bool(empty.any()):
            output = output.masked_fill(empty[:, None, None], 0)
        return output

    def forward(
        self,
        query_THK: torch.Tensor,
        key_THK: torch.Tensor,
        value_THV: torch.Tensor,
        *,
        selected_indices_TJ: torch.Tensor,
        scores_TB: torch.Tensor,
        padding_mask_T: torch.Tensor | None = None,
        scale: float,
        aux_loss_denominator: torch.Tensor | None = None,
    ) -> torch.Tensor:
        train_indexer = self.training and self.indexer_loss is not None
        if train_indexer and aux_loss_denominator is None:
            raise ValueError(
                "QSA training requires the step-global auxiliary-loss denominator"
            )
        with spmd.no_typecheck():
            if callable(self.attention_impl):
                output_THV = self.attention_impl(
                    query_THK,
                    key_THK,
                    value_THV,
                    selected_indices_TJ,
                    scale=scale,
                    padding_mask_T=padding_mask_T,
                )
            elif (
                self.attention_impl == "fusion"
                and query_THK.shape[0] <= self.fusion_max_tokens
            ):
                output_THV = self._fusion_attention(
                    query_THK, key_THK, value_THV, selected_indices_TJ, scale=scale
                )
            else:
                # gather_attn takes [B, H, T, K]; query head h reads KV head
                # h // (H / H_kv). Padded query rows have no selections and return 0.
                query_1HTK = query_THK.transpose(0, 1).unsqueeze(0)
                key_1HTK = key_THK.transpose(0, 1).unsqueeze(0)
                value_1HTV = value_THV.transpose(0, 1).unsqueeze(0)
                # Chunk queries so the reference gather's [T, J] slots stay small.
                # Each query's softmax is independent, so the math is unchanged.
                output_chunks = []
                for start in range(0, query_THK.shape[0], self.attention_chunk_size):
                    stop = min(start + self.attention_chunk_size, query_THK.shape[0])
                    output_chunks.append(
                        _reference_gather_attn_sparse_v(
                            query_1HTK[:, :, start:stop],
                            key_1HTK,
                            selected_indices_TJ[start:stop].unsqueeze(0),
                            scale=scale,
                            sparse_v=value_1HTV,
                        )
                    )
                output_1HTV = (
                    output_chunks[0]
                    if len(output_chunks) == 1
                    else torch.cat(output_chunks, dim=2)
                )
                output_THV = output_1HTV.squeeze(0).transpose(0, 1)
        # Kernel output is opaque to SPMD typechecking; it keeps the query layout.
        if spmd.is_type_checking():
            spmd.assert_type(
                output_THV,
                spmd.get_local_type(query_THK),
                spmd.get_partition_spec(query_THK),
            )
        if not train_indexer:
            return output_THV
        assert self.indexer_loss is not None
        num_blocks = scores_TB.shape[-1]
        if num_blocks:
            # The no-grad KL target is small ([T, B] fp32), so keep it instead of
            # rerunning the key gather, GEMMs and softmax during recompute.
            teacher_TB = remat.region(
                self._teacher, "indexer_teacher", recompute=False
            )(query_THK, key_THK, selected_indices_TJ, num_blocks, scale=scale)
            remat.recompute_needs_tensor(teacher_TB)
            raw_sum = self.indexer_loss.block_kl(scores_TB, teacher_TB)
        else:
            # Empty ranks must participate in the indexer's FSDP gradient
            # reduction; an empty sum is finite and keeps the graph edge.
            raw_sum = scores_TB.sum()
        tp_degree = spmd_mesh_size("tp")
        if tp_degree > 1:
            # Indexer parameters and scores are TP-replicated and their
            # gradients are summed over TP ranks, so each rank contributes
            # 1/TP of the global KL gradient.
            raw_sum = raw_sum.detach() + (raw_sum - raw_sum.detach()) / tp_degree
        return self.indexer_loss.inject(
            raw_sum, carrier=output_THV, denominator=aux_loss_denominator
        )


class QSAAttention(Qwen35Attention):
    """Qwen3.5's gated QK-normalized attention with the Flash-Next indexer."""

    if TYPE_CHECKING:
        training: bool
        wq: Any
        wk: Any
        wv: Any
        wo: Any
        q_norm: Any
        k_norm: Any
        head_dim: int
        scaling: float
        inner_attention: QSAInnerAttention

        def _partial_rope(
            self, query: Any, key: Any, positions: Any
        ) -> tuple[Any, Any]:
            ...

        def remat_region_name(self, name: str) -> str:
            ...

        def remat_should_recompute(self, name: str) -> bool:
            ...

    @dataclass(kw_only=True, slots=True)
    class Config(Qwen35Attention.Config):
        inner_attention: QSAInnerAttention.Config
        indexer: QSAIndexer.Config

        if TYPE_CHECKING:
            n_heads: int
            head_dim: int

        def __post_init__(self):
            Qwen35Attention.Config.__post_init__(self)
            if (
                self.indexer.compress_ratio != 4
                or self.inner_attention.compress_ratio != 4
            ):
                raise ValueError("Flash-Next QSA requires compress_ratio=4")

        def flops_per_token(self, seq_len: int) -> int:
            from torchtitan.models.common.flops import (
                quadratic_attention_flops_per_token,
            )

            attended_tokens = min(
                seq_len, self.indexer.token_budget + self.indexer.compress_ratio - 1
            )
            return quadratic_attention_flops_per_token(
                num_heads=self.n_heads,
                qk_head_dim=self.head_dim,
                v_head_dim=self.head_dim,
                seq_len=attended_tokens,
            ) + 6 * self.indexer.num_heads * self.indexer.head_dim * (
                seq_len // self.indexer.compress_ratio
            )

    def __init__(self, config: Config):
        super().__init__(config)
        self.indexer = config.indexer.build()
        if config.inner_attention.indexer_loss is None:
            self.indexer.requires_grad_(False)

    def forward(
        self,
        x_TD: torch.Tensor,
        attention_metadata: QSAIndexMetadata | None,
        positions: torch.Tensor | None = None,
        *,
        document_positions_T: torch.Tensor,
        padding_mask_T: torch.Tensor | None = None,
        aux_loss_denominator: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if positions is None:
            raise ValueError("QSA requires explicit rotary positions")
        x_TD = maybe_gather_tp_input(self, x_TD)
        with torch.set_grad_enabled(
            torch.is_grad_enabled()
            and self.training
            and self.inner_attention.indexer_loss is not None
        ):
            selected_indices_TJ, scores_TB = self.indexer(
                x_TD.detach(),
                positions=positions,
                document_positions_T=document_positions_T,
                padding_mask_T=padding_mask_T,
                metadata=attention_metadata,
            )
        query_gate_THC = local_head_split(
            self.wq(x_TD), self.head_dim * 2, cp_shard_dim=0
        )
        query_THK, gate_THV = query_gate_THC.chunk(2, -1)
        key_THK = local_head_split(self.wk(x_TD), self.head_dim, cp_shard_dim=0)
        value_THV = local_head_split(self.wv(x_TD), self.head_dim, cp_shard_dim=0)
        remat.recompute_needs_tensor(query_THK, key_THK)
        query_THK, key_THK = self._partial_rope(
            self.q_norm(query_THK), self.k_norm(key_THK), positions
        )
        output_THV = remat.region(
            self.inner_attention,
            self.remat_region_name("inner_attention"),
            recompute=self.remat_should_recompute("inner_attention"),
        )(
            query_THK,
            key_THK,
            value_THV,
            selected_indices_TJ=selected_indices_TJ,
            scores_TB=scores_TB,
            padding_mask_T=padding_mask_T,
            scale=self.scaling,
            aux_loss_denominator=aux_loss_denominator,
        )
        remat.recompute_needs_tensor(output_THV, gate_THV)
        output_TD = (output_THV * gate_THV.sigmoid()).flatten(-2)
        return self.wo(output_TD)
