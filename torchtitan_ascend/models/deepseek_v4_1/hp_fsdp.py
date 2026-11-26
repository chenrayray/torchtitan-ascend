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
"""DeepSeek V4.1 model-owned HyperParallel wrapping and prefetch plan."""

import spmd_types as spmd

from hyper_parallel.core.fully_shard.api import HSDPModule
from hyper_parallel.core.fully_shard.hook_function import PostBackwardFunction
from hyper_parallel.core.fully_shard.utils import CPUOffloadPolicy
from torch.distributed.tensor import Shard
from torchtitan.config import TORCH_DTYPE_MAP, TrainingConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.fsdp import (
    get_fsdp_reshard_after_forward_policy,
    linear_param_shard_placements,
    resolve_fsdp_mesh,
)
from torchtitan.distributed.parallelism_context import ParallelismContext
from torchtitan.models.common.moe import MoE
from torchtitan.models.deepseek_v4.model import DeepSeekV4Model

from torchtitan_ascend.extensions.hyper_parallel.fsdp.mp_policy import (
    HPMixedPrecisionPolicy,
)
from torchtitan_ascend.extensions.hyper_parallel.fsdp.prefetch import PrefetchBuilder
from torchtitan_ascend.extensions.hyper_parallel.fsdp.wrap import wrap_fsdp


class DeepSeekV41PrefetchBuilder(PrefetchBuilder):
    """Plan prefetch for the decoder and detached chunked head graphs."""

    def build(self) -> None:
        """Prefetch one unit ahead on the decoder's two backward graphs."""
        layers = list(self.model.layers.values())
        forward_units = [
            self.model,
            self.model.tok_embeddings,
            *layers,
            self.model.lm_head,
        ]
        for index, module in enumerate(forward_units):
            module.set_modules_to_forward_prefetch(forward_units[index + 1 : index + 2])
        # Chunk loss backpropagates through detached head inputs first. The
        # decoder graph starts later at the root-owned final normalization.
        self.model.lm_head.set_modules_to_backward_prefetch([])
        backward_units = [self.model, *reversed(layers), self.model.tok_embeddings]
        for index, module in enumerate(backward_units):
            module.set_modules_to_backward_prefetch(
                backward_units[index + 1 : index + 2]
            )


def apply_hyper_parallel_fsdp(
    model: DeepSeekV4Model,
    *,
    parallelism_context: ParallelismContext,
    training: TrainingConfig,
    parallelism: ParallelismConfig,
) -> None:
    """Apply HyperParallel FSDP without changing model computation."""
    if parallelism_context.ep > 1:
        raise ValueError(
            "The independent Hyper wrap strategy currently requires expert_parallel_degree=1"
        )
    if model.enable_weight_tying:
        raise ValueError(
            "Independent embedding and lm_head wrapping requires untied weights"
        )
    if parallelism.fsdp_symm_mem_scope is not None:
        raise ValueError("The Hyper backend does not support fsdp_symm_mem_scope")
    spmd.register_local_autograd_function(PostBackwardFunction)
    mesh, mesh_dims = resolve_fsdp_mesh(parallelism_context)
    options = {
        "mesh": mesh,
        "dp_mesh_dims": mesh_dims,
        "mp_policy": HPMixedPrecisionPolicy(
            param_dtype=TORCH_DTYPE_MAP[training.mixed_precision_param],
            reduce_dtype=TORCH_DTYPE_MAP[training.mixed_precision_reduce],
            cast_forward_inputs=False,
        ),
        "reshard_after_forward": get_fsdp_reshard_after_forward_policy(
            parallelism.fsdp_reshard_after_forward, parallelism_context.pp_enabled
        ),
    }
    if training.enable_cpu_offload:
        options["offload_policy"] = CPUOffloadPolicy()
    for layer in model.layers.values():
        placements = linear_param_shard_placements(layer)
        if isinstance(layer.feed_forward, MoE):
            experts = layer.feed_forward.routed_experts
            placements.update(
                {parameter: Shard(0) for parameter in experts.parameters()}
            )
            if mesh["dp_shard"].size() > layer.feed_forward.num_experts:
                placements.update(
                    linear_param_shard_placements(
                        experts, include_unstacked_grouped=True
                    )
                )
        wrap_fsdp(layer, **options, shard_placement_fn=placements.get)
    wrap_fsdp(model.lm_head, **options)
    wrap_fsdp(model.tok_embeddings, **options)
    wrap_fsdp(model, **{**options, "reshard_after_forward": False})
    for module in model.modules():
        if isinstance(module, HSDPModule):
            module.set_reduce_op_type("sum", recurse=False)
            module.set_gradient_scaling_factor(None)
    DeepSeekV41PrefetchBuilder(model).build()
