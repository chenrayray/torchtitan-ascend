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
"""Torch DTensor storage and compute metadata for HyperParallel parameters."""

from dataclasses import dataclass, replace

import torch

from hyper_parallel.core.dtensor.placement_types import (
    Replicate as HPReplicatePlacement,
    Shard as HPShardPlacement,
)
from hyper_parallel.core.fully_shard.hsdp_param import (
    HSDPParamV2,
    make_contiguous_strides_for,
)
from hyper_parallel.core.fully_shard.utils import SourceShardMetaInfo
from torch import nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Placement, Shard

from .dtensor import DTensorBuildAdapter
from .mp_policy import HPMixedPrecisionPolicy
from .spmd_types_adapter import SpmdTypesAdapter


@dataclass(frozen=True, kw_only=True)
class TorchSourceShardMetaInfo(SourceShardMetaInfo):
    """Carry the DP axes and SPMD metadata resolved before wrapping."""

    mesh: DeviceMesh
    placements: tuple[Placement, ...]
    dp_names: tuple[str, ...]
    spmd: SpmdTypesAdapter


class HSDPParamAdapter(HSDPParamV2):
    """Build Torch storage while retaining HyperParallel's parameter lifecycle."""

    def __init__(
        self,
        parameter,
        module_info,
        mesh_info,
        *,
        source_shard_info: TorchSourceShardMetaInfo,
        **kwargs,
    ):
        self.compute_mesh = source_shard_info.mesh
        self.dp_names = source_shard_info.dp_names
        self.spmd_types_adapter = source_shard_info.spmd
        policy = kwargs["mp_policy"]
        self.param_dtype_override = (
            policy.param_dtype_override_fn(parameter)
            if isinstance(policy, HPMixedPrecisionPolicy)
            and policy.param_dtype_override_fn is not None
            else None
        )
        super().__init__(
            parameter, module_info, mesh_info, source_shard_info=None, **kwargs
        )

    def _get_base_spmd_placements(self):
        self._spmd_mesh = self.compute_mesh
        if self.mesh_info.shard_mesh_dim is not None:
            name = self.mesh_info.mesh.mesh_dim_names[self.mesh_info.shard_mesh_dim]
            self._spmd_shard_mesh_dim = self.compute_mesh.mesh_dim_names.index(name)
        if self.mesh_info.replicate_mesh_dim is not None:
            name = self.mesh_info.mesh.mesh_dim_names[self.mesh_info.replicate_mesh_dim]
            self._spmd_replicate_mesh_dim = self.compute_mesh.mesh_dim_names.index(name)
        return tuple(
            HPShardPlacement(placement.dim)
            if placement.is_shard()
            else HPReplicatePlacement()
            for placement in self.spmd_types_adapter.placements
        )

    def _build_sharding_spec(self, source_param, source_local_tensor):
        mesh = self.compute_mesh
        source_indices = [
            i for i, name in enumerate(mesh.mesh_dim_names) if name not in self.dp_names
        ]
        dp_indices = [
            i for i, name in enumerate(mesh.mesh_dim_names) if name in self.dp_names
        ]
        shape = list(source_local_tensor.shape)
        for i in source_indices:
            placement = self.spmd_types_adapter.placements[i]
            if placement.is_shard():
                shape[placement.dim] *= mesh.size(i)
        order = source_indices + dp_indices
        placements = tuple(
            Shard(self._spmd_placements[i].dim)
            if self._spmd_placements[i].is_shard()
            else self.spmd_types_adapter.placements[i]
            for i in order
        )
        if order != list(range(mesh.ndim)):
            mesh = DeviceMesh.from_group(
                [mesh.get_group(i) for i in order],
                device_type=mesh.device_type,
                mesh=mesh.mesh.permute(order),
                mesh_dim_names=tuple(mesh.mesh_dim_names[i] for i in order),
            )
        shape = torch.Size(shape)
        return DTensorBuildAdapter(
            mesh, placements, shape, make_contiguous_strides_for(shape)
        )

    def to_sharded_dtensor(self, tensor):
        """Wrap a local storage shard in its Torch DTensor specification."""
        return self._sharding_spec.wrap(tensor)

    @torch.no_grad()
    def reset_sharded_param(self) -> None:
        """Rebind converted/materialized parameters and their shared references."""
        parameter = getattr(self._module_info.module, self._module_info.param_name)
        if not isinstance(parameter, DTensor):
            raise ValueError("Torch HSDP materialization must preserve DTensor storage")
        self.sharded_param = parameter
        # Hyper's lazy materialization checks this marker on the Parameter.
        self.sharded_param._hsdp_param_initialized = True
        local = parameter.to_local().detach()
        if local.is_meta:
            return
        if local.size() != self.sharded_size:
            raise ValueError(
                f"Converted local shard has shape {local.size()}, expected {self.sharded_size}"
            )
        if self.sharded_size == self.padded_sharded_param_size:
            self._sharded_param_data = local.view(-1)
        else:
            same_storage = (
                not self._sharded_param_data.is_meta
                and self._sharded_param_data.device == local.device
                and self._sharded_param_data.dtype == local.dtype
                and self._sharded_param_data.untyped_storage().data_ptr()
                == local.untyped_storage().data_ptr()
            )
            if not same_storage:
                padded = local.new_zeros(self.padded_sharded_param_size)
                view = padded.narrow(
                    self.hsdp_placement.dim,
                    0,
                    self.sharded_size[self.hsdp_placement.dim],
                )
                view.copy_(local)
                replacement = nn.Parameter(
                    self.to_sharded_dtensor(view), requires_grad=parameter.requires_grad
                )
                replacement.grad = parameter.grad
                # Hyper exposes hook migration through this internal helper;
                # preserve registered hooks before swapping the DTensor payload.
                self._parameter_hook_migrator._save_backward_hooks(parameter)
                # DTensor is a wrapper subclass: assigning .data does not move
                # its Python payload. Public swap_tensors preserves the only
                # optimizer Parameter's identity and moves that payload too.
                torch.utils.swap_tensors(parameter, replacement)
                self.sharded_param._hsdp_param_initialized = True
                self._sharded_param_data = padded.view(-1)
                if (
                    parameter.to_local().untyped_storage().data_ptr()
                    != padded.untyped_storage().data_ptr()
                ):
                    raise RuntimeError(
                        "Padded communication storage must alias the optimizer's local shard"
                    )
        self._setattr_on_modules(self.sharded_param)

    def init_dtype_attrs(self, mp_policy):
        """Apply the per-parameter compute override and reduction dtype."""
        if self.param_dtype_override is not None:
            mp_policy = replace(mp_policy, param_dtype=self.param_dtype_override)
        super().init_dtype_attrs(mp_policy)
        self.reduce_dtype = mp_policy.reduce_dtype or self.orig_dtype

    def reduce_scatter_grad(self, *args, **kwargs):
        """Reduce non-DP Partial contributions before Hyper's DP communication."""
        gradient = self.unsharded_accumulated_grad_data
        if gradient is None:
            gradient = self.unsharded_grad_data
        self.spmd_types_adapter.reduce_gradient(gradient)
        super().reduce_scatter_grad(*args, **kwargs)

    def init_unsharded_param(self):
        """Restore compute annotations and the leaf gradient accumulation dtype."""
        super().init_unsharded_param()
        # Tensor.grad_dtype (introduced in PyTorch 2.10) lets autograd receive
        # and accumulate wider gradients directly on the compute leaf.
        self.unsharded_param.grad_dtype = self.reduce_dtype or self.orig_dtype
        self.spmd_types_adapter.restore(self.unsharded_param)

    def to_accumulated_grad_if_needed(self) -> None:
        """Keep accumulation on the leaf now that grad_dtype controls its precision.

        The side buffer was needed when gradient dtype followed parameter dtype.
        Moving and clearing .grad here would hide the running gradient from
        Titan Linear's in-place WGRAD accumulation in later chunks. Reduction
        consumes and clears the leaf gradient through the original storage path.
        """

    def accumulate_unsharded_grad_if_needed(self) -> None:
        """Let autograd accumulate in grad_dtype without a second side-buffer add."""
