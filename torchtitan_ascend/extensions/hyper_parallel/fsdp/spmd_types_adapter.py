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
"""Compute annotations and non-DP gradient semantics for Torch storage."""

from dataclasses import dataclass
from typing import Any

import spmd_types as spmd
import torch
import torch.distributed as dist
from spmd_types.runtime import get_partition_spec
from spmd_types.types import partition_spec_to_shard_types
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import Replicate


@dataclass
class SpmdTypesAdapter:
    """Save compute metadata independently of the runtime checker setting.

    Gradient reductions execute before Hyper's DP reduce-scatter. Annotation
    restoration does not execute communication. No optimizer state lives here.
    """

    local_type: dict
    partition_spec: Any
    placements: tuple
    gradient_groups: tuple

    @classmethod
    def capture(
        cls,
        parameter: torch.Tensor,
        mesh: DeviceMesh,
        dp_names: tuple[str, ...],
    ) -> "SpmdTypesAdapter":
        """Validate storage axes and derive the non-DP SUM reduction plan."""
        local_type = dict(spmd.get_local_type(parameter) or {})
        partition_spec = get_partition_spec(parameter)
        axis_types = dict(local_type)
        if partition_spec is not None:
            axis_types.update(partition_spec_to_shard_types(partition_spec))
        dp_axes = tuple(spmd.MeshAxis.of(mesh.get_group(name)) for name in dp_names)
        placements = []
        gradient_groups = []
        for name in mesh.mesh_dim_names:
            group = mesh.get_group(name)
            axis = spmd.MeshAxis.of(group)
            axis_size = mesh.size(mesh.mesh_dim_names.index(name))
            if name in dp_names:
                placements.append(Replicate())
                continue
            if axis not in axis_types and axis_size > 1:
                raise ValueError(f"Missing compute annotation on storage axis {name}")
            axis_type = axis_types.get(axis, spmd.I)
            placements.append(spmd.spmd_type_to_dtensor_placement(axis_type))
            if axis_type.backward_type() is spmd.P and axis_size > 1:
                gradient_groups.append(group)
        for axis, axis_type in axis_types.items():
            if any(axis <= dp_axis for dp_axis in dp_axes) and axis_type is not spmd.R:
                raise ValueError(
                    f"Hyper owns DP reduction; parameter type on {axis} must be R"
                )
        return cls(
            local_type, partition_spec, tuple(placements), tuple(gradient_groups)
        )

    def restore(self, parameter: torch.Tensor) -> None:
        """Restore local compute annotations after storage management exits."""
        if self.local_type:
            spmd.assert_type(
                parameter, self.local_type, partition_spec=self.partition_spec
            )

    def reduce_gradient(self, gradient: torch.Tensor) -> None:
        """Sum Partial contributions on non-DP axes before DP communication."""
        for group in self.gradient_groups:
            dist.all_reduce(gradient, op=dist.ReduceOp.SUM, group=group)
