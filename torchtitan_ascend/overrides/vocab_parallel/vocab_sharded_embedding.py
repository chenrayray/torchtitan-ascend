# SPDX-License-Identifier: BSD-3-Clause
"""Apply Turbo vocabulary sharding to a TorchTitan embedding."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING
from weakref import WeakValueDictionary

import spmd_types as spmd
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import FSDPModule, fully_shard, MixedPrecisionPolicy
from torch.distributed.tensor import DTensor
from torchtitan.config import derive, override
from torchtitan.models.base.module import Module
from torchtitan.models.common import Embedding

if TYPE_CHECKING:
    from fsdp_turbo.fsdp_turbo_config import FSDPPlanConfig, VPPlanConfig
    from torchtitan.distributed.parallelism_context import ParallelismContext


@dataclass(kw_only=True, slots=True)
class VocabParallelTarget(Embedding.Config):
    """Mark only the tables claimed by VP for Titan's override conflict checks."""

    vocab_parallel_size: int
    table_index: int
    seed: int | None
    vp_plan: VPPlanConfig
    fsdp_plan: FSDPPlanConfig


class _VocabGroup:
    """Share a mesh and a base seed within one parallelization context."""

    _groups: WeakValueDictionary = WeakValueDictionary()

    @classmethod
    def for_context(
        cls, context: ParallelismContext, config: VocabParallelTarget
    ) -> _VocabGroup:
        key = (id(context), config.vocab_parallel_size)
        group = cls._groups.get(key)
        if group is None:
            group = cls(context, config)
            cls._groups[key] = group
        return group

    def __init__(
        self, context: ParallelismContext, config: VocabParallelTarget
    ) -> None:
        self.context = context
        size = config.vocab_parallel_size
        device_type = context.world_mesh.device_type
        if device_type != "npu":
            raise RuntimeError("Vocabulary parallelism requires an Ascend NPU")
        if "npu:hccl" not in dist.get_backend_config().split(","):
            raise RuntimeError(
                "Vocabulary parallelism requires a real NPU process group"
            )
        if context.world_size % size:
            raise ValueError("vocab_parallel_size must divide the training world size")
        self.mesh = init_device_mesh(
            device_type,
            (context.world_size // size, 1, size),
            mesh_dim_names=("vdp", "vfsdp", "vp"),
        )
        seed = config.seed
        if seed is None:
            # Titan can offset the worker seed by mesh rank. VDP replicas must
            # always initialize the same rows from the same seed.
            seed_tensor = torch.tensor(
                torch.initial_seed() % (2**63), dtype=torch.int64, device=device_type
            )
            dist.broadcast(seed_tensor, src=0)
            seed = int(seed_tensor.item())
        self.seed = seed


class AscendVocabParallelEmbedding(Embedding):
    """Use Turbo for weight distribution and Titan for activation layouts."""

    weight: torch.nn.Parameter
    padding_idx: int | None
    _param_init: dict[str, Callable] | None = None
    _vp_vocab_start_index: int

    @dataclass(kw_only=True, slots=True)
    class Config(VocabParallelTarget):
        pass

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self._vocab_config = config

    def _parallelize(self, parallelism_context: ParallelismContext) -> None:
        config = self._vocab_config
        self._vocab_group = _VocabGroup.for_context(parallelism_context, config)
        mesh = self._vocab_group.mesh
        from fsdp_turbo.distributed.vocab_parallel import (
            vocab_fully_shard_modules,
            vocab_parallelize_modules,
        )

        vp_mesh = mesh["vp"]
        vocab_parallelize_modules(self, vp_mesh, config.vp_plan)
        vocab_fully_shard_modules(
            self,
            mesh["vdp", "vfsdp"],
            config.vp_plan,
            config.fsdp_plan,
        )
        # Keep Embedding's keyword contract for Titan's activation wrapper.
        self._turbo_vocab_lookup = self.forward
        self.forward = self._forward_vocab_lookup

        if not isinstance(self, FSDPModule):
            # An empty FSDP unit creates an ownership boundary. Its only weight
            # is ignored, so it performs no parameter movement or collectives.
            fully_shard(
                self,
                mesh=vp_mesh,
                ignored_params={self.weight},
                mp_policy=MixedPrecisionPolicy(cast_forward_inputs=False),
            )

        if self._sharding_config is not None:
            # The dispatcher handles local tensors; keep Titan's external
            # activation contract without distributing the weight a second time.
            self._sharding_config = replace(
                self._sharding_config, state_shardings={}, local_spmd=True
            )
        super()._parallelize(parallelism_context)

    def _forward_vocab_lookup(self, input: torch.Tensor) -> torch.Tensor:
        # Turbo owns the foreign VP collectives and autograd functions. Titan's
        # enclosing local_map still checks the declared activation boundary.
        with spmd.no_typecheck():
            return self._turbo_vocab_lookup(input)

    def _distribute_states(self, parallelism_context: ParallelismContext) -> None:
        """Turbo already distributed this module's only state, its weight."""
        del parallelism_context

    def _apply(self, fn, recurse=True):
        # Turbo materialized the CPU parameter before Titan's to_empty(NPU).
        # Keep both the parameter identity and its host storage.
        if self._vocab_config.vp_plan.host_by_cpu and isinstance(self.weight, DTensor):
            return self
        return super()._apply(fn, recurse=recurse)

    @torch.no_grad()
    def _init_self_parameters(self) -> None:
        assert isinstance(self.weight, DTensor)

        local_weight = self.weight.to_local()
        local_parameter = torch.nn.Parameter(
            local_weight, requires_grad=self.weight.requires_grad
        )
        mesh = self._vocab_group.mesh
        table_seed = (
            self._vocab_group.seed + self._vocab_config.table_index * mesh.size()
        ) % (2**63)
        seed = (table_seed + mesh.get_local_rank("vp")) % (2**64)
        on_host = local_weight.device.type == "cpu"
        with torch.random.fork_rng(
            devices=[] if on_host else [local_weight.device.index],
            device_type=mesh.device_type,
        ):
            if on_host:
                torch.default_generator.manual_seed(seed)
            else:
                torch.manual_seed(seed)
            if self._param_init is not None:
                Module._init_param(self, "weight", local_parameter)
            else:
                torch.nn.init.normal_(local_parameter)

        if self.padding_idx is not None:
            # Device VP can have a real padding token row, not added shard rows.
            local_index = self.padding_idx - self._vp_vocab_start_index
            if 0 <= local_index < local_weight.shape[0]:
                local_weight[local_index].zero_()


@override(target=VocabParallelTarget, exact=True)
def npu_vocab_parallel_embedding(
    config: VocabParallelTarget,
) -> AscendVocabParallelEmbedding.Config:
    """Scope Turbo's plan to the selected leaf, with Titan-normalized gradients."""
    return derive(
        config,
        AscendVocabParallelEmbedding.Config,
        vp_plan=replace(
            config.vp_plan,
            apply_modules=[""],
            apply_vfsdp_modules=[""],
            gradient_divide_factor=1.0,
        ),
    )
