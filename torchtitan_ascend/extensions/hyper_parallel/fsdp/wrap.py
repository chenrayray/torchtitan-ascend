# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Translate Torch storage policies into a HyperParallel FSDP wrapper."""

from hyper_parallel.core.dtensor.placement_types import Shard as HPShardPlacement
from hyper_parallel.core.fully_shard.api import fully_shard
from hyper_parallel.core.fully_shard.hsdp_utils import get_managed_modules_parameters
from hyper_parallel.core.fully_shard.utils import CPUOffloadPolicy, MixedPrecisionPolicy
from torch import nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import (
    CPUOffloadPolicy as TorchCPUOffloadPolicy,
    DataParallelMeshDims,
    MixedPrecisionPolicy as TorchMixedPrecisionPolicy,
)
from torch.distributed.tensor import Shard
from torch.utils.weak import WeakTensorKeyDictionary

from torchtitan_ascend.patches.distributed._hyper_parallel_fsdp import (
    apply_hyper_fsdp_patch,
)

from .mp_policy import HPMixedPrecisionPolicy
from .param import TorchSourceShardMetaInfo
from .spmd_types_adapter import SpmdTypesAdapter


def wrap_fsdp(
    module: nn.Module | list[nn.Module],
    *,
    mesh: DeviceMesh,
    dp_mesh_dims: DataParallelMeshDims | None = None,
    mp_policy: MixedPrecisionPolicy
    | TorchMixedPrecisionPolicy = MixedPrecisionPolicy(),
    **kwargs,
) -> nn.Module | list[nn.Module]:
    """Wrap storage using HyperParallel and retain only source layout metadata."""
    if dp_mesh_dims is None:
        if mesh.ndim != 1:
            raise ValueError(
                "A multi-dimensional Titan storage mesh requires explicit dp_mesh_dims"
            )
        dp_names = mesh.mesh_dim_names
    else:
        if len(dp_mesh_dims.shard_names) != 1 or len(dp_mesh_dims.replicate_names) > 1:
            raise ValueError(
                "Torch storage currently requires one DP shard axis and at most one replica axis"
            )
        dp_names = dp_mesh_dims.replicate_names + dp_mesh_dims.shard_names
    if not set(dp_names) <= set(mesh.mesh_dim_names):
        raise ValueError("Data-parallel axes must belong to the supplied storage mesh")
    modules = (module,) if isinstance(module, nn.Module) else tuple(module)
    parameters = get_managed_modules_parameters(modules, kwargs.get("ignored_params"))
    source_infos = WeakTensorKeyDictionary()
    placements = WeakTensorKeyDictionary()
    placement_fn = kwargs.pop("shard_placement_fn", None)
    for parameter in parameters:
        spmd = SpmdTypesAdapter.capture(parameter, mesh, dp_names)
        source_infos[parameter] = TorchSourceShardMetaInfo(
            mesh=mesh, placements=spmd.placements, dp_names=dp_names, spmd=spmd
        )
        placement = placement_fn(parameter) if placement_fn is not None else None
        if placement is not None and not isinstance(
            placement, (Shard, HPShardPlacement)
        ):
            raise ValueError("Hyper FSDP requires a Shard placement")
        placements[parameter] = (
            HPShardPlacement(placement.dim) if placement is not None else None
        )
    if not isinstance(mp_policy, MixedPrecisionPolicy):
        mp_policy = HPMixedPrecisionPolicy(
            param_dtype=mp_policy.param_dtype,
            reduce_dtype=mp_policy.reduce_dtype,
            output_dtype=mp_policy.output_dtype,
            cast_forward_inputs=mp_policy.cast_forward_inputs,
            param_dtype_override_fn=mp_policy.param_dtype_override_fn,
        )
    if isinstance(kwargs.get("offload_policy"), TorchCPUOffloadPolicy):
        kwargs["offload_policy"] = CPUOffloadPolicy(
            pin_memory=kwargs["offload_policy"].pin_memory
        )
    apply_hyper_fsdp_patch()
    return fully_shard(
        module,
        mesh=mesh[dp_names],
        mp_policy=mp_policy,
        source_shard_infos=source_infos,
        shard_placement_fn=placements.get,
        **kwargs,
    )
