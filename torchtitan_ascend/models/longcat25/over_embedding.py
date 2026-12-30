# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""LongCat-2.5 causal hashed n-gram over-embedding with vocab parallelism.

Shape suffix legend:
  B = batch size, L = sequence length, D = model hidden size,
  N = number of n-gram tables, F = per-table embedding feature size,
  R = total n-gram table rows.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import partial
from itertools import accumulate
from typing import Any, cast

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Replicate, Shard
from torchtitan.models.base.module import Module
from torchtitan.models.common.linear import Linear
from torchtitan.models.common.nn_modules import Embedding


class _AllToAllV(torch.autograd.Function):
    """Variable-size all-to-all across a vocab-parallel process group."""

    @staticmethod
    def forward(
        ctx,
        tensor: torch.Tensor,
        group: dist.ProcessGroup,
        send_counts: list[int],
        recv_counts: list[int],
    ) -> torch.Tensor:
        ctx.group = group
        ctx.send_counts = send_counts
        ctx.recv_counts = recv_counts
        output = tensor.new_empty((sum(recv_counts), *tensor.shape[1:]))
        dist.all_to_all_single(
            output,
            tensor.contiguous(),
            output_split_sizes=recv_counts,
            input_split_sizes=send_counts,
            group=group,
        )
        return output

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        grad_input = grad_output.new_empty(
            (sum(ctx.send_counts), *grad_output.shape[1:])
        )
        dist.all_to_all_single(
            grad_input,
            grad_output.contiguous(),
            output_split_sizes=ctx.send_counts,
            input_split_sizes=ctx.recv_counts,
            group=ctx.group,
        )
        return grad_input, None, None, None


class _ExpandRows(torch.autograd.Function):
    """Gather deduplicated embedding rows and accumulate gradients in FP32."""

    @staticmethod
    def forward(ctx, rows_UF: torch.Tensor, inverse_N: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(inverse_N)
        ctx.shape = rows_UF.shape
        return rows_UF.index_select(0, inverse_N)

    @staticmethod
    def backward(ctx, grad_output_NF: torch.Tensor):
        (inverse_N,) = ctx.saved_tensors
        merged_UF = grad_output_NF.new_zeros(ctx.shape, dtype=torch.float32)
        merged_UF.index_add_(0, inverse_N, grad_output_NF.float())
        return merged_UF.to(grad_output_NF.dtype), None


def _vp_embedding_lookup(
    local_weight_RF: torch.Tensor,
    indices: torch.Tensor,
    *,
    vp_group: dist.ProcessGroup,
    chunk_rows: int,
    output_dtype: torch.dtype,
    num_embeddings: int,
) -> torch.Tensor:
    """Deduplicate IDs, route to row-shard owners via all-to-all, and restore."""
    vp_size = dist.get_world_size(vp_group)
    shape = indices.shape
    keys = indices.reshape(-1)
    if num_embeddings <= torch.iinfo(torch.int32).max:
        keys = keys.int()
    # Sorted unique IDs are already ordered by owning VP rank, avoiding argsort.
    unique_ids, inverse = torch.unique(keys, sorted=True, return_inverse=True)
    flat_ids = unique_ids.long()
    owners = torch.div(flat_ids, chunk_rows, rounding_mode="floor")
    local_ids = flat_ids - owners * chunk_rows

    # Compute owner histogram with eq+sum so it executes on AI cores.
    owner_ids = torch.arange(vp_size, device=owners.device)
    send_counts_t = (owners.unsqueeze(-1) == owner_ids).sum(dim=0).to(torch.int64)
    recv_counts_t = torch.empty_like(send_counts_t)
    dist.all_to_all_single(recv_counts_t, send_counts_t.contiguous(), group=vp_group)
    send_counts, recv_counts = torch.stack((send_counts_t, recv_counts_t)).tolist()

    received_ids = local_ids.new_empty((sum(recv_counts),))
    dist.all_to_all_single(
        received_ids,
        local_ids.contiguous(),
        output_split_sizes=recv_counts,
        input_split_sizes=send_counts,
        group=vp_group,
    )
    local_embeddings = F.embedding(received_ids, local_weight_RF)
    if local_embeddings.dtype != output_dtype:
        local_embeddings = local_embeddings.to(dtype=output_dtype)
    unique_embeddings = _AllToAllV.apply(
        local_embeddings, vp_group, recv_counts, send_counts
    )
    expanded = _ExpandRows.apply(unique_embeddings, inverse)
    return expanded.view(*shape, local_weight_RF.size(1))


class VocabParallelEmbedding(Embedding):
    """Flat n-gram embedding table supporting row-wise vocab parallelism."""

    num_embeddings: int
    embedding_dim: int
    weight: nn.Parameter
    __call__: Callable[..., torch.Tensor]

    @dataclass(kw_only=True, slots=True)
    class Config(Embedding.Config):
        num_embeddings: int
        embedding_dim: int
        param_init: dict[str, Callable[..., Any]] | None = None

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self.vp_mesh: DeviceMesh | None = None
        self.vp_chunk_rows: int = config.num_embeddings

    def shard_vocab(
        self, storage_mesh: DeviceMesh, *, shard_axis: str = "dp_shard"
    ) -> None:
        """Convert this embedding table into a Shard(0) DTensor on ``shard_axis``."""
        axis_names = storage_mesh.mesh_dim_names or ()
        if shard_axis not in axis_names:
            raise ValueError(f"storage_mesh must contain axis '{shard_axis}'.")
        vp_mesh = storage_mesh[shard_axis]
        vp_size = vp_mesh.size()
        if vp_size <= 1:
            self.vp_mesh = None
            self.vp_chunk_rows = self.num_embeddings
            return
        for dim_idx, axis in enumerate(axis_names):
            if axis != shard_axis and storage_mesh.size(dim_idx) > 1:
                raise ValueError(
                    "VocabParallelEmbedding only supports single-replica meshes; "
                    f"non-shard axis '{axis}' has size {storage_mesh.size(dim_idx)}."
                )
        if self.num_embeddings % vp_size != 0:
            raise ValueError(
                f"Vocab-parallel embedding rows ({self.num_embeddings}) must be "
                f"divisible by vocab_parallel_size ({vp_size})."
            )
        chunk_rows = self.num_embeddings // vp_size
        global_shape = torch.Size((self.num_embeddings, self.embedding_dim))
        global_stride = self.weight.stride()
        local_rank = vp_mesh.get_local_rank()
        start = local_rank * chunk_rows
        local_slice = self.weight.detach()[start : start + chunk_rows].contiguous()
        placements = tuple(
            Shard(0) if axis == shard_axis else Replicate() for axis in axis_names
        )
        self.weight = nn.Parameter(
            DTensor.from_local(
                local_slice,
                storage_mesh,
                placements,
                shape=global_shape,
                stride=global_stride,
                run_check=False,
            ),
            requires_grad=self.weight.requires_grad,
        )
        self.vp_mesh = vp_mesh
        self.vp_chunk_rows = chunk_rows

    def forward(
        self, input_ids: torch.Tensor, *, output_dtype: torch.dtype | None = None
    ) -> torch.Tensor:
        if self.vp_mesh is None or self.vp_mesh.size() <= 1:
            out = F.embedding(input_ids, self.weight)
            return out if output_dtype is None else out.to(output_dtype)
        weight_dt = cast(DTensor, self.weight)
        local_weight = weight_dt.to_local(grad_placements=weight_dt.placements)
        target_dtype = output_dtype or local_weight.dtype
        return _vp_embedding_lookup(
            local_weight,
            input_ids,
            vp_group=self.vp_mesh.get_group(),
            chunk_rows=self.vp_chunk_rows,
            output_dtype=target_dtype,
            num_embeddings=self.num_embeddings,
        )


def _ngram_hash(
    tokens_BL: torch.Tensor,
    segments_BL: torch.Tensor,
    vocab_size: int,
    eos_token_id: int,
    moduli: tuple[int, ...],
    split_count: int,
    neighbor_count: int,
) -> Iterator[torch.Tensor]:
    """Yield one table's causal document-local n-gram hash IDs at a time."""
    tokens_BL = tokens_BL.to(torch.int64)
    history = [tokens_BL]
    active_BL = segments_BL >= 0
    for distance in range(1, min(neighbor_count, tokens_BL.shape[1])):
        previous_BL = F.pad(tokens_BL[:, :-distance], (distance, 0), value=0)
        document_BL = F.pad(segments_BL[:, :-distance], (distance, 0), value=-1)
        active_BL = (
            active_BL & (segments_BL == document_BL) & (previous_BL != eos_token_id)
        )
        history.append(previous_BL.masked_fill(~active_BL, 0))
    history.extend(
        torch.zeros_like(tokens_BL) for _ in range(neighbor_count - len(history))
    )
    for table_idx, modulus in enumerate(moduli):
        order = 2 + table_idx // split_count
        acc = history[0]
        for distance, ids in enumerate(history[1:order], start=1):
            acc = acc + ids * pow(vocab_size, distance, modulus)
        yield acc.remainder(modulus)


class LongCatOverEmbedding(Module):
    """Add causal hashed n-gram features to the base token embeddings."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        """Vocabulary and causal n-gram over-embedding geometry."""

        vocab_size: int = 163840
        hidden_size: int = 8192
        oe_vocab_size_ratio: float = 100.567
        oe_neighbor_num: int = 5
        oe_split_num: int = 4
        oe_ignore_tokens: str = "199:224"
        eos_token_id: int = 2
        row_alignment: int = 1

        def __post_init__(self) -> None:
            if self.oe_neighbor_num < 2 or self.oe_split_num < 1:
                raise ValueError("OE requires at least two neighbors and one split.")
            if (self.oe_neighbor_num - 1) * self.oe_split_num > self.hidden_size:
                raise ValueError(
                    "Each over-embedding table needs at least one feature."
                )
            if self.row_alignment < 1:
                raise ValueError("row_alignment must be positive.")

    __call__: Callable[..., torch.Tensor]

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.vocab_size = config.vocab_size
        self.eos_token_id = config.eos_token_id
        self.neighbor_count = config.oe_neighbor_num
        self.split_count = config.oe_split_num
        self.table_count = (self.neighbor_count - 1) * self.split_count
        self.ignore_start, self.ignore_end = map(
            int, config.oe_ignore_tokens.split(":")
        )
        base_size = int(config.vocab_size * config.oe_vocab_size_ratio)
        self.table_sizes = tuple(
            base_size + 2 * index + 1 for index in range(self.table_count)
        )
        self.table_offsets = tuple(accumulate(self.table_sizes, initial=0))[:-1]
        feature_size = config.hidden_size // self.table_count
        total_rows = sum(self.table_sizes)
        align = config.row_alignment
        padded_rows = ((total_rows + align - 1) // align) * align
        self.logical_rows = total_rows
        weight_init = {"weight": partial(nn.init.normal_, std=0.02)}
        self.ngram_embedding = VocabParallelEmbedding.Config(
            num_embeddings=padded_rows,
            embedding_dim=feature_size,
            param_init=dict(weight_init),
        ).build()
        self.projections = nn.ModuleList(
            Linear.Config(
                in_features=feature_size,
                out_features=config.hidden_size,
                bias=False,
                param_init=dict(weight_init),
            ).build()
            for _ in self.table_sizes
        )

    def forward(
        self,
        input_ids_BL: torch.Tensor,
        embeddings_BLD: torch.Tensor,
        segment_ids_BL: torch.Tensor,
    ) -> torch.Tensor:
        """Average the base embedding with projected n-grams from the same document."""
        ignore_BL = (input_ids_BL >= self.ignore_start) & (
            input_ids_BL < self.ignore_end
        )
        history_ids_BL = input_ids_BL.masked_fill(ignore_BL, self.eos_token_id)
        hashes = _ngram_hash(
            history_ids_BL,
            segment_ids_BL,
            self.vocab_size,
            self.eos_token_id,
            self.table_sizes,
            self.split_count,
            self.neighbor_count,
        )
        indices_NBL = torch.stack(
            [
                ids.long() + offset
                for ids, offset in zip(hashes, self.table_offsets, strict=True)
            ]
        )
        features_NTF = self.ngram_embedding(
            indices_NBL, output_dtype=embeddings_BLD.dtype
        ).flatten(1, 2)
        scale = self.table_count + 1
        # SGLang rounds the scaled projection weights before the matrix product.
        weights_NFD = (
            torch.stack([projection.weight.T for projection in self.projections])
            / scale
        )
        projected = [
            torch.bmm(chunk, weights_NFD).sum(0)
            for chunk in features_NTF.chunk(4, dim=1)
        ]
        result_BLD = embeddings_BLD / scale + torch.cat(projected, dim=0).view_as(
            embeddings_BLD
        )
        return torch.where(ignore_BL.unsqueeze(-1), embeddings_BLD, result_BLD)


__all__ = [
    "LongCatOverEmbedding",
    "VocabParallelEmbedding",
]
