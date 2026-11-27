# Copyright (c) Meta Platforms, Inc. and affiliates.
# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
# Adapted from TorchTitan #5468 for v0.4.0. See LICENSE-BSD-3-Clause.

"""Balance DistMuon compute placement across the participants of each bucket."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any, cast, TYPE_CHECKING

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Replicate, Shard

from torchtitan_ascend.patches import patch

if TYPE_CHECKING:
    from torchtitan.distributed.flex_shard._optimizer_reshard_schedule import (
        _BucketPlanningContext,
        _DTensorStorageDomain,
        _ParticipantPartition,
        _RedistributionPlan,
        _StorageRegionMapping,
        _TensorRegion,
    )
    from torchtitan.distributed.flex_shard.dist_muon import (
        _MatrixBatchView,
        _ParameterComputeLayout,
        _ResolvedComputeSharding,
    )

    _ComputeRegionMapping = tuple[int, _TensorRegion]


@dataclass(frozen=True, slots=True)
class _RedistributionGroup:
    process_group: dist.ProcessGroup
    participants: tuple[int, ...]
    local_participant: int


@patch(
    target="torchtitan.distributed.flex_shard._optimizer_reshard_schedule:_RedistributionGroup",
    kind="replace",
    deferred=True,
)
def _patch_redistribution_group_type(_original):
    return _RedistributionGroup


@patch(
    target="torchtitan.distributed.flex_shard._optimizer_reshard_schedule:_redistribution_group",
    kind="replace",
    deferred=True,
)
def _patch_redistribution_group(_original):
    from torchtitan.distributed.flex_shard._optimizer_reshard_schedule import (
        _device_mesh_ranks,
    )

    def _redistribution_group(mesh: DeviceMesh) -> _RedistributionGroup:
        process_group = mesh.get_group()
        participants = tuple(dist.get_process_group_ranks(process_group))
        if set(_device_mesh_ranks(mesh)) != set(participants):
            raise ValueError("bucket mesh and process group participants do not match")
        return _RedistributionGroup(
            process_group=process_group,
            participants=participants,
            local_participant=participants[dist.get_rank(process_group)],
        )

    return _redistribution_group


def _device_mesh_coordinate(
    mesh: DeviceMesh,
    participant: int,
) -> list[int]:
    from torchtitan.distributed.flex_shard._optimizer_reshard_schedule import (
        _device_mesh_ranks,
    )

    mesh_shape = tuple(mesh.shape)
    flat_mesh_index = _device_mesh_ranks(mesh).index(participant)
    mesh_coordinate = [0] * len(mesh_shape)
    for mesh_axis in range(len(mesh_shape) - 1, -1, -1):
        flat_mesh_index, mesh_coordinate[mesh_axis] = divmod(
            flat_mesh_index, mesh_shape[mesh_axis]
        )
    return mesh_coordinate


@patch(
    target="torchtitan.distributed.flex_shard._optimizer_reshard_schedule:_dtensor_storage_region_for_participant",
    kind="replace",
    deferred=True,
)
def _patch_dtensor_storage_region_for_participant(_original):
    from torchtitan.distributed.flex_shard._optimizer_reshard_schedule import (
        _require_valid_plan,
        _TensorRegion,
    )

    def _dtensor_storage_region_for_participant(
        tensor: DTensor,
        participant: int,
    ) -> _TensorRegion:
        mesh_shape = tuple(tensor.device_mesh.shape)
        mesh_coordinate = _device_mesh_coordinate(tensor.device_mesh, participant)

        local_shape = list(tensor.shape)
        global_offsets = [0] * tensor.ndim
        for mesh_axis, placement in enumerate(tensor.placements):
            if mesh_shape[mesh_axis] == 1 or type(placement) is Replicate:
                continue
            _require_valid_plan(
                type(placement) is Shard,
                "storage placement must be exact Shard or Replicate",
            )
            placement = cast(Shard, placement)
            tensor_dim = placement.dim % tensor.ndim
            local_size, global_offset = Shard.local_shard_size_and_offset(
                tensor.shape[tensor_dim],
                mesh_shape[mesh_axis],
                mesh_coordinate[mesh_axis],
            )
            local_shape[tensor_dim] = local_size
            global_offsets[tensor_dim] = global_offset
        return _TensorRegion(
            offsets=tuple(global_offsets),
            shape=tuple(local_shape),
        )

    return _dtensor_storage_region_for_participant


def _build_region_redistribution_plan(
    storage_regions: Sequence[_StorageRegionMapping],
    compute_regions: Sequence[_ComputeRegionMapping],
    *,
    participants: tuple[int, ...],
    logical_shape: tuple[int, ...],
) -> _RedistributionPlan:
    """Pack assigned regions along dim 0 in their supplied order.

    Each compute region spans every trailing tensor dimension. Multiple regions
    can share a participant without merging their logical region boundaries.
    """
    from torchtitan.distributed.flex_shard._optimizer_reshard_schedule import (
        _ParticipantPartition,
        _RedistributionPlan,
        _require_valid_plan,
        _RouteEndpoint,
        _tensor_region_intersection,
        _TensorRegion,
        _TensorRegionRoute,
        _validate_tensor_region_partition,
    )

    participant_set = set(participants)
    _require_valid_plan(
        bool(logical_shape), "region packing requires a leading tensor dimension"
    )
    storage_by_participant = {}
    for holders, logical_region in storage_regions:
        _require_valid_plan(
            bool(holders)
            and len(set(holders)) == len(holders)
            and set(holders) <= participant_set,
            "storage region holders must be unique redistribution participants",
        )
        for holder in holders:
            _require_valid_plan(
                holder not in storage_by_participant,
                "multiple storage regions per participant are not supported",
            )
            storage_by_participant[holder] = logical_region
    _require_valid_plan(
        set(storage_by_participant) == participant_set,
        "storage regions must cover every redistribution participant",
    )
    _validate_tensor_region_partition(
        tuple(region for _holders, region in storage_regions),
        logical_shape,
        direction="storage",
    )
    storage_partitions = tuple(
        _ParticipantPartition(
            participant=participant,
            tensor_shape=storage_by_participant[participant].shape,
            logical_regions=(storage_by_participant[participant],),
        )
        for participant in participants
    )

    regions_by_participant: dict[int, list[_TensorRegion]] = {
        participant: [] for participant in participants
    }
    packed_sizes = dict.fromkeys(participants, 0)
    compute_endpoints = []
    for participant, region in compute_regions:
        _require_valid_plan(
            participant in participant_set,
            "compute region owners must be redistribution participants",
        )
        _require_valid_plan(
            len(region.shape) == len(logical_shape)
            and len(region.offsets) == len(logical_shape)
            and region.shape[1:] == logical_shape[1:]
            and region.offsets[1:] == (0,) * (len(logical_shape) - 1),
            "compute regions must span every trailing tensor dimension",
        )
        if not region.numel:
            continue
        packed_offsets = (packed_sizes[participant],) + (0,) * (len(logical_shape) - 1)
        compute_endpoints.append((participant, region, packed_offsets))
        packed_sizes[participant] += region.shape[0]
        regions_by_participant[participant].append(region)
    _validate_tensor_region_partition(
        tuple(region for _participant, region in compute_regions),
        logical_shape,
        direction="compute",
    )
    compute_partitions = tuple(
        _ParticipantPartition(
            participant=participant,
            tensor_shape=(packed_sizes[participant], *logical_shape[1:]),
            logical_regions=tuple(regions_by_participant[participant]),
        )
        for participant in participants
    )

    storage_to_compute_routes = []
    for source_holders, storage_region in storage_regions:
        for destination, compute_region, packed_offsets in compute_endpoints:
            logical_region = _tensor_region_intersection(
                storage_region,
                compute_region,
            )
            if logical_region is None:
                continue
            storage_tensor_region = _TensorRegion(
                offsets=tuple(
                    logical_offset - storage_offset
                    for logical_offset, storage_offset in zip(
                        logical_region.offsets,
                        storage_region.offsets,
                        strict=True,
                    )
                ),
                shape=logical_region.shape,
            )
            compute_tensor_region = _TensorRegion(
                offsets=tuple(
                    packed_offset + logical_offset - compute_offset
                    for packed_offset, logical_offset, compute_offset in zip(
                        packed_offsets,
                        logical_region.offsets,
                        compute_region.offsets,
                        strict=True,
                    )
                ),
                shape=logical_region.shape,
            )
            storage_to_compute_routes.append(
                _TensorRegionRoute(
                    logical_region=logical_region,
                    source=_RouteEndpoint(storage_tensor_region, source_holders),
                    destination=_RouteEndpoint(
                        compute_tensor_region,
                        (destination,),
                    ),
                )
            )

    return _RedistributionPlan(
        participants=participants,
        logical_shape=logical_shape,
        storage_partitions=storage_partitions,
        compute_partitions=compute_partitions,
        storage_to_compute_routes=tuple(storage_to_compute_routes),
    )


@patch(
    target="torchtitan.distributed.flex_shard.dist_muon:_build_region_redistribution_plan",
    kind="polyfill",
    deferred=True,
)
def _patch_build_region_redistribution_plan(_original):
    return _build_region_redistribution_plan


@patch(
    target="torchtitan.distributed.flex_shard.dist_muon:_build_parameter_redistribution_plan",
    kind="replace",
    deferred=True,
)
def _patch_build_parameter_redistribution_plan(_original):
    from torchtitan.distributed.flex_shard import dist_muon

    def _build_parameter_redistribution_plan(
        domain: _DTensorStorageDomain,
        regions: Sequence[_ComputeRegionMapping],
        *,
        participants: tuple[int, ...],
    ) -> _RedistributionPlan:
        logical_shape, storage_regions = domain
        return dist_muon._build_region_redistribution_plan(
            storage_regions,
            regions,
            participants=participants,
            logical_shape=logical_shape,
        )

    return _build_parameter_redistribution_plan


def _matrix_batch_views_for_regions(
    compute_sharding: _ResolvedComputeSharding,
    regions: Sequence[_TensorRegion],
) -> tuple[_MatrixBatchView, ...]:
    """Preserve each chunk's NS batches when packing several chunks on a rank."""
    from torchtitan.distributed.flex_shard.dist_muon import (
        _matrix_batch_views_from_shape,
        _MatrixBatchView,
    )
    from torchtitan.distributed.flex_shard.optimizer_reshard import BlockShard

    views = []
    packed_offset = 0
    for region in regions:
        if not region.numel:
            continue
        shape = torch.Size(region.shape)
        if type(compute_sharding) is BlockShard:
            chunk_views = _matrix_batch_views_from_shape(
                shape,
                matrix_row_sizes=compute_sharding.block_sizes,
                logical_row_start=region.offsets[0],
            )
        else:
            chunk_views = (
                _MatrixBatchView(
                    shape=shape,
                    strides=tuple(
                        math.prod(shape[dim + 1 :]) for dim in range(len(shape))
                    ),
                    offset=0,
                ),
            )
        views.extend(
            _MatrixBatchView(
                shape=view.shape,
                strides=view.strides,
                offset=packed_offset + view.offset,
            )
            for view in chunk_views
        )
        packed_offset += region.numel
    return tuple(views)


@dataclass(frozen=True, slots=True)
class _ComputeJob:
    """An unchanged compute chunk whose execution rank can be selected."""

    cost: int
    num_bytes: int
    item_index: int
    region: _TensorRegion
    stored_numel_by_position: tuple[int, ...]
    stable_key: tuple[str, int]


def _compute_chunk_regions(
    compute_sharding: _ResolvedComputeSharding,
    logical_shape: tuple[int, ...],
    *,
    num_participants: int,
) -> tuple[_TensorRegion, ...]:
    """Keep the original contiguous chunks, independently of their owners."""
    from torchtitan.distributed.flex_shard._optimizer_reshard_schedule import (
        _TensorRegion,
    )
    from torchtitan.distributed.flex_shard.dist_muon import (
        _row_intervals_by_mesh_axis_coordinate,
    )
    from torchtitan.distributed.flex_shard.optimizer_reshard import BlockShard, Owned

    if type(compute_sharding) is Owned:
        intervals = ((0, logical_shape[0]),)
    else:
        assert isinstance(compute_sharding, (Shard, BlockShard))
        intervals = _row_intervals_by_mesh_axis_coordinate(
            logical_shape[0],
            compute_sharding,
            mesh_axis_size=num_participants,
        )
    return tuple(
        _TensorRegion(
            offsets=(start,) + (0,) * (len(logical_shape) - 1),
            shape=(end - start, *logical_shape[1:]),
        )
        for start, end in intervals
        if end > start
    )


def _compute_ready_costs(
    compute_layout: _ParameterComputeLayout,
    participants: tuple[int, ...],
    ns_steps: int,
) -> dict[int, int]:
    """Cost fixed work using DTensor's complete local storage geometry."""
    from torch.distributed.tensor._utils import _compute_local_shape_and_global_offset
    from torchtitan.distributed.flex_shard._optimizer_reshard_schedule import (
        _TensorRegion,
    )
    from torchtitan.distributed.flex_shard.dist_muon import _estimate_muon_compute_cost

    param = compute_layout.param
    costs = {}
    for participant in participants:
        # DTensor resolves repeated and strided storage shardings, unlike the
        # contiguous-region transport domain used for redistributed parameters.
        local_shape, global_offsets = _compute_local_shape_and_global_offset(
            param.shape,
            param.device_mesh.shape,
            _device_mesh_coordinate(param.device_mesh, participant),
            param.placements,
        )
        views = _matrix_batch_views_for_regions(
            compute_layout.compute_sharding,
            (_TensorRegion(offsets=global_offsets, shape=local_shape),),
        )
        costs[participant] = sum(
            _estimate_muon_compute_cost(view.shape, ns_steps) for view in views
        )
    return costs


def _assign_balanced_compute_regions(
    compute_layouts: Sequence[_ParameterComputeLayout],
    domains: Sequence[_DTensorStorageDomain | None],
    *,
    group: _RedistributionGroup,
    cumulative_loads: Sequence[int],
    ns_steps_by_group: Sequence[int],
) -> tuple[tuple[tuple[_ComputeRegionMapping, ...], ...], tuple[int, ...]]:
    """Balance complete compute chunks against fixed work in one bucket.

    Any number of a parameter's chunks can share a participant. Each chunk
    retains its original matrix batches; packing does not merge NS calls.
    Current-bucket cost takes priority, then elements the rank already
    stores, then bytes, then earlier bucket cost. Entirely local buckets
    bypass redistribution planning.
    """
    from torchtitan.distributed.flex_shard._optimizer_reshard_schedule import (
        _tensor_region_intersection,
    )
    from torchtitan.distributed.flex_shard.dist_muon import _estimate_muon_compute_cost

    participants = group.participants
    num_participants = len(participants)
    position_of = {
        participant: position for position, participant in enumerate(participants)
    }
    bucket_loads = [0] * num_participants
    jobs = []
    for index, (layout, domain) in enumerate(
        zip(compute_layouts, domains, strict=True)
    ):
        ns_steps = ns_steps_by_group[layout.group_index]
        if layout.storage_is_compute_ready:
            for participant, cost in _compute_ready_costs(
                layout, participants, ns_steps
            ).items():
                bucket_loads[position_of[participant]] += cost
            continue
        assert domain is not None
        logical_shape, storage_regions = domain
        for chunk_index, region in enumerate(
            _compute_chunk_regions(
                layout.compute_sharding,
                logical_shape,
                num_participants=num_participants,
            )
        ):
            if not region.numel:
                continue
            views = _matrix_batch_views_for_regions(layout.compute_sharding, (region,))
            stored_numel = [0] * num_participants
            for holders, storage_region in storage_regions:
                intersection = _tensor_region_intersection(storage_region, region)
                if intersection is not None:
                    for holder in holders:
                        stored_numel[position_of[holder]] += intersection.numel
            jobs.append(
                _ComputeJob(
                    cost=sum(
                        _estimate_muon_compute_cost(view.shape, ns_steps)
                        for view in views
                    ),
                    num_bytes=region.numel * layout.param.element_size(),
                    item_index=index,
                    region=region,
                    stored_numel_by_position=tuple(stored_numel),
                    stable_key=(layout.fqn, chunk_index),
                )
            )

    loads = [
        (load, 0, cumulative_loads[position] + load)
        for position, load in enumerate(bucket_loads)
    ]
    assignments: list[list[_ComputeRegionMapping]] = [[] for _layout in compute_layouts]
    for job in sorted(
        jobs, key=lambda entry: (-entry.cost, -entry.num_bytes, entry.stable_key)
    ):
        *_key, position = min(
            (load, -stored_numel, num_bytes, cumulative, position)
            for position, ((load, num_bytes, cumulative), stored_numel) in enumerate(
                zip(loads, job.stored_numel_by_position, strict=True)
            )
        )
        assignments[job.item_index].append((participants[position], job.region))
        load, num_bytes, cumulative = loads[position]
        loads[position] = (
            load + job.cost,
            num_bytes + job.num_bytes,
            cumulative + job.cost,
        )

    updated_cumulative_loads = [cumulative for _load, _num_bytes, cumulative in loads]
    return (
        tuple(
            tuple(sorted(regions, key=lambda entry: entry[1].offsets))
            for regions in assignments
        ),
        tuple(updated_cumulative_loads),
    )


@patch(
    target="torchtitan.distributed.flex_shard.dist_muon:_resolve_muon_redistribution_plans",
    kind="replace",
    deferred=True,
)
def _patch_resolve_muon_redistribution_plans(_original):
    from torchtitan.distributed.flex_shard import dist_muon

    from torchtitan.distributed.flex_shard._optimizer_reshard_schedule import (
        _dtensor_storage_regions,
    )

    def _resolve_muon_redistribution_plans(
        contexts: tuple[_BucketPlanningContext[_ParameterComputeLayout], ...],
        *,
        ns_steps_by_group: Sequence[int],
    ) -> tuple[tuple[_RedistributionPlan | None, ...], ...]:
        """Compile fixed compute geometry into rank assignments and exact routes."""
        cumulative_loads_by_participants: dict[tuple[int, ...], tuple[int, ...]] = {}
        plans_by_spec: dict[tuple[Any, ...], _RedistributionPlan] = {}
        bucket_plans = []
        for context in contexts:
            participants = context.group.participants
            initial_loads = cumulative_loads_by_participants.setdefault(
                participants, (0,) * len(participants)
            )
            domains = tuple(
                None
                if layout.storage_is_compute_ready
                else _dtensor_storage_regions(
                    layout.param,
                    participants,
                    required_storage_mesh_axis=layout.redistribution_storage_mesh_axis,
                )
                for layout in context.items
            )
            compute_regions, cumulative_loads = _assign_balanced_compute_regions(
                context.items,
                domains,
                group=context.group,
                cumulative_loads=initial_loads,
                ns_steps_by_group=ns_steps_by_group,
            )
            cumulative_loads_by_participants[participants] = cumulative_loads
            plans = []
            for domain, regions in zip(domains, compute_regions, strict=True):
                if domain is None:
                    plans.append(None)
                    continue
                spec = (participants, domain, regions)
                if spec not in plans_by_spec:
                    plans_by_spec[
                        spec
                    ] = dist_muon._build_parameter_redistribution_plan(
                        domain, regions, participants=participants
                    )
                plans.append(plans_by_spec[spec])
            bucket_plans.append(tuple(plans))
        return tuple(bucket_plans)

    return _resolve_muon_redistribution_plans


@patch(
    target="torchtitan.distributed.flex_shard.dist_muon:DistMuon._initialize_plan",
    kind="replace",
    deferred=True,
)
def _patch_initialize_plan(_original):
    from torchtitan.distributed.flex_shard._optimizer_reshard_schedule import (
        _build_bucket_plans,
        _dtensor_storage_region_for_participant,
        _LocalBucketPlan,
        _TensorRegion,
    )
    from torchtitan.distributed.flex_shard.dist_muon import (
        _direction_row_scale,
        _resolve_muon_redistribution_plans,
    )
    from torchtitan.distributed.flex_shard.optimizer_reshard import BlockShard

    def _initialize_plan(
        self,
        compute_layouts: Sequence[_ParameterComputeLayout],
    ) -> None:
        ns_steps_by_group = tuple(group["ns_steps"] for group in self.param_groups)
        result = _build_bucket_plans(
            compute_layouts,
            self._specs,
            get_fqn=lambda item: item.fqn,
            get_storage_dtensor=lambda item: item.param,
            requires_redistribution=lambda item: (not item.storage_is_compute_ready),
            resolve_redistribution_plans=partial(
                _resolve_muon_redistribution_plans,
                ns_steps_by_group=ns_steps_by_group,
            ),
            get_compute_dtype=lambda item: item.compute_dtype,
        )

        def build_views(
            layout: _ParameterComputeLayout,
            compute_partition: _ParticipantPartition | None,
        ) -> tuple[_MatrixBatchView, ...]:
            if compute_partition is not None:
                regions = compute_partition.logical_regions
            elif type(layout.compute_sharding) is BlockShard:
                regions = (
                    _dtensor_storage_region_for_participant(
                        layout.param, layout.param.device_mesh.get_rank()
                    ),
                )
            else:
                local_shape = tuple(layout.param.to_local().shape)
                regions = (
                    _TensorRegion(
                        offsets=(0,) * len(local_shape),
                        shape=local_shape,
                    ),
                )
            return _matrix_batch_views_for_regions(layout.compute_sharding, regions)

        matrix_views_by_fqn = {}
        direction_row_scale_by_fqn = {}
        for bucket in result.plans:
            if isinstance(bucket, _LocalBucketPlan):
                for item in bucket.items:
                    matrix_views_by_fqn[item.fqn] = build_views(item, None)
            else:
                for item in bucket.unredistributed_items:
                    matrix_views_by_fqn[item.fqn] = build_views(item, None)
                for item, plan in zip(
                    bucket.redistributed_items,
                    bucket.redistribution_plans,
                    strict=True,
                ):
                    matrix_views_by_fqn[item.fqn] = build_views(
                        item, plan.compute_partition(bucket.group.local_participant)
                    )
                    row_scale = _direction_row_scale(
                        item, adjust_lr_fn=self._group(item)["adjust_lr_fn"]
                    )
                    if row_scale is not None:
                        direction_row_scale_by_fqn[item.fqn] = row_scale
        self._bucket_plans = result.plans
        self._parameter_compute_layouts = result.ordered_items
        self._matrix_views_by_fqn = matrix_views_by_fqn
        self._direction_row_scale_by_fqn = direction_row_scale_by_fqn

    return _initialize_plan
