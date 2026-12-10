# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Route embedding requests to persistent row owners using PyTorch collectives."""

# L = local requests, P = ranks in the row mesh, S = per-peer slots plus its
# validity flag, Q = slots across all peers, R = table rows, D = features.

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from torch.distributed._functional_collectives import all_to_all_single, wait_tensor
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor


@dataclass(kw_only=True, frozen=True, slots=True)
class RowShardedEmbeddingMetadata:
    """Prepared request routing for one fixed set of input IDs."""

    row_mesh: DeviceMesh
    num_local_rows: int
    input_ids: torch.Tensor
    local_row_ids: torch.Tensor
    inverse_indices: torch.Tensor


def _fixed_slot_requests(
    ids_L: torch.Tensor,
    *,
    num_embeddings: int,
    rows_per_owner: int,
    max_ids_per_owner: int,
    row_mesh: DeviceMesh,
    validate_ids: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    num_owners = row_mesh.size()
    sorted_ids_L, order_L = ids_L.sort(stable=True)
    first_L = torch.ones_like(sorted_ids_L, dtype=torch.bool)
    first_L[1:] = sorted_ids_L[1:] != sorted_ids_L[:-1]
    owners_L = sorted_ids_L.div(rows_per_owner, rounding_mode="floor").clamp(
        0, num_owners - 1
    )
    counts_P = ids_L.new_zeros(num_owners)
    counts_P.scatter_add_(0, owners_L, first_L.long())
    slots_L = first_L.long().cumsum(0) - 1 - (counts_P.cumsum(0) - counts_P)[owners_L]
    # Checked callers include one validity flag in each owner's slot. Give
    # duplicate and overflowing IDs distinct scratch slots to avoid scatter
    # collisions even when deterministic algorithms are enabled.
    slot_width = max_ids_per_owner + int(validate_ids)
    wire_size = num_owners * slot_width
    buffer = ids_L.new_full((wire_size + ids_L.numel(),), -1)
    positions_L = torch.arange(ids_L.numel(), device=ids_L.device)
    indices_L = torch.where(
        first_L & (slots_L < max_ids_per_owner),
        owners_L * slot_width + slots_L,
        wire_size + positions_L,
    )
    buffer.scatter_(0, indices_L, sorted_ids_L)
    requests_PS = buffer[:wire_size].view(num_owners, slot_width)
    if validate_ids:
        valid_ids = torch.logical_and(
            torch.ge(ids_L, 0), torch.lt(ids_L, num_embeddings)
        )
        valid = torch.logical_and(
            valid_ids.all(), torch.le(counts_P, max_ids_per_owner).all()
        )
        requests_PS[:, max_ids_per_owner] = valid.long()
    received_PS = wait_tensor(
        all_to_all_single(requests_PS.flatten(), None, None, row_mesh)
    ).view(num_owners, slot_width)
    if validate_ids:
        torch._assert_async(
            received_PS[:, max_ids_per_owner].bool().all(),
            "input_ids must be in [0, num_embeddings) with at most max_ids_per_owner "
            "distinct IDs per owner on every requester",
        )
    row_start = row_mesh.get_local_rank() * rows_per_owner
    # Unused slots read row zero. The inverse mapping never selects them, so
    # they carry zero gradient in the vector exchange.
    local_rows = (received_PS[:, :max_ids_per_owner].flatten() - row_start).clamp(
        0, rows_per_owner - 1
    )
    inverse = torch.empty_like(ids_L).scatter_(
        0,
        order_L,
        owners_L * max_ids_per_owner + slots_L.clamp(0, max_ids_per_owner - 1),
    )
    return local_rows, inverse


@torch.no_grad()
def prepare_row_sharded_embedding(
    input_ids: torch.Tensor,
    *,
    num_embeddings: int,
    row_mesh: DeviceMesh,
    max_ids_per_owner: int,
    _validate_ids: bool = True,
) -> RowShardedEmbeddingMetadata:
    """Route IDs outside the model forward and reuse routing during recomputation.

    The named one-dimensional mesh owns equal contiguous row shards, so
    ``num_embeddings`` must be divisible by the mesh size.
    ``max_ids_per_owner`` must be the same positive bound on every rank and
    cover the distinct IDs from any requester to any owner. Ranks can have
    different numbers of input IDs. The exchange uses equal-sized slots
    without sending routing counts to the host.
    Every rank in the row mesh must participate, including ranks with no IDs.
    Only generated hashes with a separately validated layout may skip validation.
    """
    if row_mesh.ndim != 1 or row_mesh.mesh_dim_names is None:
        raise ValueError("row_mesh must have one named axis")
    if num_embeddings < 1:
        raise ValueError("num_embeddings must be positive")
    if max_ids_per_owner < 1:
        raise ValueError("max_ids_per_owner must be positive")
    if input_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("input_ids must have dtype int32 or int64")
    if input_ids.device.type != row_mesh.device_type:
        raise ValueError("input_ids and row_mesh must use the same device type")

    num_owners = row_mesh.size()
    if num_embeddings % num_owners:
        raise ValueError("num_embeddings must be divisible by the row mesh size")

    rows_per_owner = num_embeddings // num_owners
    # Use the same wire dtype when requesters supply different integer dtypes.
    ids_L: Any = input_ids.reshape(-1).to(torch.int64)
    # Single-owner tables need no collectives. This covers the debug model on
    # one rank and the EP debug recipe whose PLE row mesh is size one.
    if num_owners == 1:
        if _validate_ids:
            valid_ids = torch.logical_and(
                torch.ge(ids_L, 0), torch.lt(ids_L, num_embeddings)
            )
            torch._assert_async(
                valid_ids.all(), "input_ids must be in [0, num_embeddings)"
            )
        return RowShardedEmbeddingMetadata(
            row_mesh=row_mesh,
            num_local_rows=rows_per_owner,
            input_ids=input_ids,
            local_row_ids=ids_L,
            inverse_indices=torch.arange(ids_L.numel(), device=ids_L.device),
        )

    local_rows, inverse = _fixed_slot_requests(
        ids_L,
        num_embeddings=num_embeddings,
        rows_per_owner=rows_per_owner,
        max_ids_per_owner=min(max_ids_per_owner, rows_per_owner),
        row_mesh=row_mesh,
        validate_ids=_validate_ids,
    )
    return RowShardedEmbeddingMetadata(
        row_mesh=row_mesh,
        num_local_rows=rows_per_owner,
        input_ids=input_ids,
        local_row_ids=local_rows,
        inverse_indices=inverse,
    )


def row_sharded_embedding(
    weight_RD: DTensor,
    metadata: RowShardedEmbeddingMetadata,
    *,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Look up owned rows and return vectors to the original requesters.

    ``weight_RD`` is a ``Shard(0)`` DTensor over ``metadata.row_mesh``. The
    output has shape ``[*metadata.input_ids.shape, D]`` and uses ``dtype``
    (the weight's dtype by default). Duplicate IDs are expanded on the requester
    with ``F.embedding`` so their gradients accumulate in the compute dtype,
    as in an ordinary mixed-precision embedding. Owners then sum the requester
    contributions in the master weight's dtype, without mesh-size division.

    The caller owns parameter sharding and FSDP exclusion. The gradient keeps
    the weight's placements. Weights remain fixed until the ordinary optimizer
    step.
    """
    local_weight_RD = weight_RD.to_local(grad_placements=weight_RD.placements)
    if metadata.row_mesh.size() == 1:
        return F.embedding(metadata.input_ids, local_weight_RD).to(
            dtype or local_weight_RD.dtype
        )
    if local_weight_RD.ndim != 2 or local_weight_RD.shape[0] != metadata.num_local_rows:
        raise ValueError("weight_RD must contain exactly this owner's row shard")
    if local_weight_RD.device != metadata.local_row_ids.device:
        raise ValueError("weight_RD and routed IDs must be on the same device")
    local_vectors_QD = F.embedding(metadata.local_row_ids, local_weight_RD).to(
        dtype=dtype or local_weight_RD.dtype
    )
    returned_vectors_QD = wait_tensor(
        all_to_all_single(local_vectors_QD, None, None, metadata.row_mesh)
    )
    return F.embedding(metadata.inverse_indices, returned_vectors_QD).reshape(
        *metadata.input_ids.shape, local_weight_RD.shape[1]
    )
