# SPDX-License-Identifier: BSD-3-Clause
"""Translate native DTensor layouts into HyperParallel communication metadata."""

from dataclasses import replace
from typing import Any

from hyper_parallel.core.optimizer.dtensor_compat import is_dtensor
from hyper_parallel.core.optimizer.sharding_category import (
    build_comm_domain_key,
    extract_param_shard_spec,
    HSDPCommGroup,
    HSDPGroupKey,
    ParamLayoutSpec,
    ParamShardSpec,
)
from torch import Tensor
from torch.distributed.tensor import DTensor, Replicate, Shard
from torch.distributed.tensor._dtensor_spec import DTensorSpec, TensorMeta
from torch.distributed.tensor.placement_types import _StridedShard


def _native_shard_spec(param: DTensor) -> ParamShardSpec:
    """Describe reconstruction order without changing parameter storage/layout."""
    mesh = param.device_mesh
    for placement in param.placements:
        if not isinstance(placement, (Replicate, Shard, _StridedShard)):
            raise ValueError(
                "HyperParallel Muon requires Shard, _StridedShard, or Replicate "
                f"parameter placements; got {param.placements!r} for "
                f"{getattr(param, 'model_name', '<unnamed>')!r}"
            )

    spec = param._spec
    if spec.use_strided_shard_as_shard_order:
        _, shard_order = DTensorSpec._normalize_placements_into_shard_order(
            param.placements, mesh
        )
    else:
        shard_order = spec.shard_order

    shard_axes = tuple(
        (axis, entry.tensor_dim % param.ndim)
        for entry in shard_order
        for axis in reversed(entry.mesh_dims)
    )
    shard_mesh_dims = tuple(axis for axis, _ in shard_axes)
    replicate_mesh_dims = tuple(
        axis
        for axis, placement in enumerate(param.placements)
        if placement.is_replicate()
    )
    return ParamShardSpec(
        device_mesh=mesh,
        shard_mesh_dims=shard_mesh_dims,
        replicate_mesh_dims=replicate_mesh_dims,
        replicate_pgs=tuple(mesh.get_group(axis) for axis in replicate_mesh_dims),
        shard_pgs=tuple(mesh.get_group(axis) for axis in shard_mesh_dims),
        axis_spec=ParamLayoutSpec(
            tensor_ndim=param.ndim,
            shard_axes=shard_axes,
            replicate_mesh_dims=replicate_mesh_dims,
        ),
    )


def group_parameters_for_hsdp(params: list[Any]) -> tuple[list[Any], list[Any]]:
    """Reuse HyperParallel scheduling with native shard order and mesh identity."""
    no_comm = []
    groups = {}
    for index, param in enumerate(params):
        if not is_dtensor(param):
            no_comm.append(param)
            continue
        # Native DTensors may reconstruct shards in a different order from mesh axes.
        shard_spec = (
            _native_shard_spec(param)
            if isinstance(param, DTensor)
            else extract_param_shard_spec(param)
        )
        comm_key = build_comm_domain_key(shard_spec)
        if isinstance(param, DTensor):
            # Native meshes have no HyperParallel rank_list attribute. Equal
            # shapes alone must not merge different process-group domains.
            comm_key = replace(
                comm_key,
                mesh_rank_list=tuple(param.device_mesh.mesh.reshape(-1).tolist()),
            )
        if not comm_key.has_replicate_redundancy and not comm_key.has_shard_group:
            no_comm.append(param)
            continue
        key = HSDPGroupKey(comm_key=comm_key, axis_spec=shard_spec.axis_spec)
        if key not in groups:
            groups[key] = HSDPCommGroup(
                comm_key=comm_key,
                layout_spec=shard_spec.axis_spec,
                replicate_pgs=shard_spec.replicate_pgs,
                shard_pgs=shard_spec.shard_pgs,
            )
        groups[key].add_param(index, param)
    return no_comm, list(groups.values())


def restore_checkpoint_layout(optimizer: Any, state_dict: dict[str, Any]) -> None:
    """Restore DTensor metadata on swap's local host checkpoint receivers."""
    state_names = ("momentum_buffer", "exp_avg", "exp_avg_sq", "max_exp_avg_sq")
    for group in optimizer.param_groups:
        for param, fqn in zip(group["params"], group["param_names"]):
            if not isinstance(param, DTensor):
                continue
            for name in state_names:
                key = f"state.{fqn}.{name}"
                value = state_dict.get(key)
                if not isinstance(value, Tensor):
                    continue
                local = value.to_local() if isinstance(value, DTensor) else value
                if local.shape != param.to_local().shape:
                    raise ValueError(
                        f"Checkpoint state {key!r} does not match the local "
                        f"parameter shape: {local.shape} vs {param.to_local().shape}"
                    )
                spec = replace(
                    param._spec,
                    tensor_meta=TensorMeta(param.shape, param.stride(), value.dtype),
                )
                state_dict[key] = DTensor(local, spec, requires_grad=False)
