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
"""Kimi K3.1 model-owned HyperParallel wrapping and prefetch plan."""

from dataclasses import replace

import spmd_types as spmd

from hyper_parallel.core.fully_shard.api import HSDPModule
from hyper_parallel.core.fully_shard.hook_function import PostBackwardFunction
from hyper_parallel.core.fully_shard.utils import CPUOffloadPolicy
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import DataParallelMeshDims, MixedPrecisionPolicy
from torch.distributed.tensor import Shard
from torchtitan.config import TORCH_DTYPE_MAP, TrainingConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.fsdp import (
    get_fsdp_reshard_after_forward_policy,
    linear_param_shard_placements,
    resolve_fsdp_mesh,
    resolve_sparse_fsdp_mesh,
)
from torchtitan.distributed.parallelism_context import ParallelismContext
from torchtitan.models.common.moe import MoE

from torchtitan_ascend.extensions.hyper_parallel.fsdp.prefetch import PrefetchBuilder
from torchtitan_ascend.extensions.hyper_parallel.fsdp.wrap import wrap_fsdp

from .model import KimiK31Model


class KimiK31PrefetchBuilder(PrefetchBuilder):
    """Plan prefetch for the vision tower, decoder, and chunked head graphs."""

    def build(self) -> None:
        """Prefetch one unit ahead on the forward and backward graphs."""
        layers = list(self.model.layers.values())
        layer_targets = {
            layer: [layer, layer.feed_forward.routed_experts]
            for layer in layers
            if isinstance(layer.feed_forward, MoE)
            and isinstance(layer.feed_forward.routed_experts, HSDPModule)
        }
        # ``_prepare_multimodal_embeds`` embeds tokens before running the vision
        # tower, so the forward edge order follows that execution order.
        tied = self.model.enable_weight_tying
        forward_units = [
            self.model,
            None if tied else self.model.tok_embeddings,
            self.model.vision_encoder,
            *layers,
            None if tied else self.model.lm_head,
        ]
        forward_units = [module for module in forward_units if module is not None]
        for module, target in zip(forward_units, forward_units[1:]):
            module.set_modules_to_forward_prefetch(layer_targets.get(target, [target]))
        forward_units[-1].set_modules_to_forward_prefetch([])
        # Chunk loss backpropagates through the head before the decoder graph.
        # Embedding backward follows the vision tower.
        backward_units = [self.model, *reversed(layers), self.model.vision_encoder]
        if not tied:
            self.model.lm_head.set_modules_to_backward_prefetch([])
            if self.model.tok_embeddings is not None:
                backward_units.append(self.model.tok_embeddings)
        backward_units = [module for module in backward_units if module is not None]
        for module, target in zip(backward_units, backward_units[1:]):
            module.set_modules_to_backward_prefetch(layer_targets.get(target, [target]))
        backward_units[-1].set_modules_to_backward_prefetch([])


def _flatten_fsdp_shard_axes(
    mesh: DeviceMesh, mesh_dims: DataParallelMeshDims
) -> tuple[DeviceMesh, DataParallelMeshDims]:
    """Match Torch FSDP2's dense storage layout for DP sharding with CP."""
    shard_names = mesh_dims.shard_names
    shard_name = "_".join(shard_names)
    shard_mesh = mesh[shard_names]._flatten(shard_name)
    replicate_meshes = [mesh[name] for name in mesh_dims.replicate_names]
    other_meshes = [
        mesh[name]
        for name in mesh.mesh_dim_names
        if name not in shard_names and name not in mesh_dims.replicate_names
    ]
    return (
        DeviceMesh._concatenate([*replicate_meshes, shard_mesh, *other_meshes]),
        DataParallelMeshDims(shard=shard_name, replicate=mesh_dims.replicate),
    )


def apply_hyper_parallel_fsdp(
    model: KimiK31Model,
    *,
    parallelism_context: ParallelismContext,
    training: TrainingConfig,
    parallelism: ParallelismConfig,
) -> None:
    """Apply HyperParallel FSDP without changing model computation."""
    if parallelism_context.pp > 1:
        raise ValueError(
            "The independent Hyper wrap strategy currently requires pipeline_parallel_degree=1"
        )
    if parallelism.fsdp_symm_mem_scope is not None:
        raise ValueError("The Hyper backend does not support fsdp_symm_mem_scope")
    spmd.register_local_autograd_function(PostBackwardFunction)
    mesh, mesh_dims = resolve_fsdp_mesh(parallelism_context)
    if mesh_dims is not None and len(mesh_dims.shard_names) > 1:
        mesh, mesh_dims = _flatten_fsdp_shard_axes(mesh, mesh_dims)
    expert_mesh, expert_mesh_dims = resolve_sparse_fsdp_mesh(parallelism_context)
    mp_policy = MixedPrecisionPolicy(
        param_dtype=TORCH_DTYPE_MAP[training.mixed_precision_param],
        reduce_dtype=TORCH_DTYPE_MAP[training.mixed_precision_reduce],
        cast_forward_inputs=False,
    )
    options = {
        "mesh": mesh,
        "dp_mesh_dims": mesh_dims,
        "mp_policy": mp_policy,
        "reshard_after_forward": get_fsdp_reshard_after_forward_policy(
            parallelism.fsdp_reshard_after_forward, parallelism_context.pp_enabled
        ),
    }
    if training.enable_cpu_offload:
        options["offload_policy"] = CPUOffloadPolicy()
    if model.vision_encoder is not None:
        # Match native FSDP: cast pixels to the compute dtype at the encoder
        # boundary, since the caller can see the sharded weight's storage dtype.
        encoder_mesh, encoder_mesh_dims = resolve_fsdp_mesh(
            parallelism_context, shard_on_cp_axis=False
        )
        wrap_fsdp(
            model.vision_encoder,
            **{
                **options,
                "mesh": encoder_mesh,
                "dp_mesh_dims": encoder_mesh_dims,
                "mp_policy": replace(mp_policy, cast_forward_inputs=True),
            },
        )
    dense_shard_axis = "dp_shard" if mesh_dims is None else mesh_dims.shard_names[0]
    expert_shard_degree = (
        mesh[dense_shard_axis].size()
        if expert_mesh is None
        else expert_mesh["edp_shard"].size() * parallelism_context.ep
    )
    for layer in model.layers.values():
        placements = linear_param_shard_placements(layer)
        if isinstance(layer.feed_forward, MoE):
            experts = layer.feed_forward.routed_experts
            expert_placements = {
                parameter: Shard(0) for parameter in experts.parameters()
            }
            if expert_shard_degree > layer.feed_forward.num_experts:
                expert_placements.update(
                    linear_param_shard_placements(
                        experts, include_unstacked_grouped=True
                    )
                )
            if expert_mesh is None:
                placements.update(expert_placements)
            else:
                wrap_fsdp(
                    experts,
                    **{
                        **options,
                        "mesh": expert_mesh,
                        "dp_mesh_dims": expert_mesh_dims,
                        "shard_placement_fn": expert_placements.get,
                    },
                )
        wrap_fsdp(layer, **options, shard_placement_fn=placements.get)
    # Chunked loss reshards a separately wrapped head before decoder backward.
    # Keep a tied weight in the root unit until both uses have contributed.
    if not model.enable_weight_tying:
        wrap_fsdp(model.lm_head, **options)
        wrap_fsdp(model.tok_embeddings, **options)
    wrap_fsdp(model, **{**options, "reshard_after_forward": False})
    for module in model.modules():
        if isinstance(module, HSDPModule):
            module.set_reduce_op_type("sum", recurse=False)
            module.set_gradient_scaling_factor(None)
    KimiK31PrefetchBuilder(model).build()
