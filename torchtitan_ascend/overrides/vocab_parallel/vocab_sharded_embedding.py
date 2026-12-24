# SPDX-License-Identifier: BSD-3-Clause
"""Apply Turbo vocabulary sharding to internal TorchTitan embeddings."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, is_dataclass, replace
from typing import Any, ClassVar, TYPE_CHECKING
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


def plan_kwargs(plan) -> dict[str, Any]:
    """Copy a user plan without importing Turbo (which probes the active device)."""
    if plan is None:
        return {}
    if isinstance(plan, Mapping):
        return dict(plan)
    if is_dataclass(plan) and not isinstance(plan, type):
        return asdict(plan)
    raise ValueError("Expected a Turbo plan dataclass or a mapping")


_VP_FLAGS = {
    "host_by_cpu",
    "dedup",
    "prefetch",
    "prefetch_split",
    "async_offload",
    "device_merge",
    "device_sort",
}


def validate_vp_options(
    *,
    vocab_parallel_size: int,
    vp_plan: Mapping[str, Any],
    vocab_fsdp_plan: Mapping[str, Any],
) -> None:
    """Check the plan before selecting Host components or building a leaf."""
    if type(vocab_parallel_size) is not int or vocab_parallel_size <= 1:
        raise ValueError("Vocabulary parallelism requires vocab_parallel_size > 1")
    for name, value in vp_plan.items():
        if name in ("apply_modules", "apply_vfsdp_modules", "gradient_divide_factor"):
            continue
        if name not in _VP_FLAGS:
            raise ValueError(f"Unknown vp_plan option: {name}")
        if not isinstance(value, bool):
            raise ValueError(f"vp_plan.{name} must be a boolean")
    if not vp_plan.get("host_by_cpu", False) and (
        vp_plan.get("prefetch") or vp_plan.get("prefetch_split")
    ):
        raise ValueError("VP prefetch and prefetch_split require host_by_cpu")
    implementation = vocab_fsdp_plan.get("fsdp_implementation", "native")
    if implementation != "native" or vocab_fsdp_plan.get("hook_modules"):
        raise ValueError(
            "Vocabulary parallelism requires native FSDP without hook_modules"
        )
    for name in ("cast_forward_inputs", "cpu_offload", "pin_memory"):
        if name in vocab_fsdp_plan and not isinstance(vocab_fsdp_plan[name], bool):
            raise ValueError(f"vocab_fsdp_plan.{name} must be a boolean")
    for name in ("param_dtype", "reduce_dtype", "output_dtype"):
        dtype = vocab_fsdp_plan.get(name)
        if dtype is not None:
            # Integer casts detach the lookup result from autograd.
            from fsdp_turbo.utils.dtype import get_dtype

            if not isinstance(dtype, str) or not get_dtype(dtype).is_floating_point:
                raise ValueError(f"vocab_fsdp_plan.{name} must be floating point")
    factor = vp_plan.get("gradient_divide_factor")
    if isinstance(factor, bool) or factor not in (None, 1.0):
        raise ValueError("Titan vocabulary gradients require gradient_divide_factor=1")


@dataclass(kw_only=True, slots=True)
class VocabParallelTarget(Embedding.Config):
    """An embedding selected in explicit recipe pattern order."""

    selection_index: int


class _VocabGroup:
    """Share a mesh, base seed, and table counter within one parallelization context."""

    _groups: WeakValueDictionary = WeakValueDictionary()

    @classmethod
    def for_context(
        cls,
        context: ParallelismContext,
        config: AscendVocabParallelEmbedding.Config,
    ) -> _VocabGroup:
        key = (id(context), config.vocab_parallel_size)
        group = cls._groups.get(key)
        if group is None:
            group = cls(context, config)
            cls._groups[key] = group
        return group

    def __init__(
        self,
        context: ParallelismContext,
        config: AscendVocabParallelEmbedding.Config,
    ) -> None:
        self.context = context
        self._next_table_index = 0
        if (context.tp, context.cp, context.pp) != (1, 1, 1):
            raise ValueError("Vocabulary parallelism currently requires TP=CP=PP=1")
        size = config.vocab_parallel_size
        device_type = context.world_mesh.device_type
        if device_type != "npu":
            raise RuntimeError("Vocabulary parallelism requires an Ascend NPU")
        backends = dist.get_backend_config().split(",")
        if "npu:hccl" not in backends:
            raise RuntimeError(
                "Vocabulary parallelism requires a real NPU process group"
            )
        if config.requires_cpu_backend and "cpu:gloo" not in backends:
            raise RuntimeError("Host VP requires CPU Gloo on the default process group")
        if context.world_size % size:
            raise ValueError("vocab_parallel_size must divide the training world size")
        self.mesh = init_device_mesh(
            device_type,
            (context.world_size // size, 1, size),
            mesh_dim_names=("vdp", "vfsdp", "vp"),
        )
        # Titan can offset the worker seed by mesh rank, while global rank 0
        # always carries offset 0. VDP replicas must initialize identical rows.
        seed_tensor = torch.tensor(
            torch.initial_seed() % (2**63), dtype=torch.int64, device=device_type
        )
        dist.broadcast(seed_tensor, src=0)
        self.seed = int(seed_tensor.item())

    def claim_table_index(self) -> int:
        index = self._next_table_index
        self._next_table_index += 1
        return index


class AscendVocabParallelEmbedding(Embedding):
    """Use Turbo for weight distribution and Titan for activation layouts."""

    weight: torch.nn.Parameter
    padding_idx: int | None
    _param_init: dict[str, Callable] | None = None
    _vp_vocab_start_index: int
    _table_index: int | None

    @dataclass(kw_only=True, slots=True)
    class Config(Embedding.Config):
        is_vocab_parallel_embedding: ClassVar[bool] = True
        vocab_parallel_size: int
        vp_plan: dict[str, Any]
        fsdp_plan: dict[str, Any]
        selection_index: int | None = None

        @property
        def requires_cpu_backend(self) -> bool:
            return self.vp_plan.get("host_by_cpu", False)

        def __post_init__(self) -> None:
            validate_vp_options(
                vocab_parallel_size=self.vocab_parallel_size,
                vp_plan=self.vp_plan,
                vocab_fsdp_plan=self.fsdp_plan,
            )
            for name in ("apply_modules", "apply_vfsdp_modules"):
                if self.vp_plan.get(name) != [""]:
                    raise ValueError(f"VP requires leaf-scoped vp_plan.{name}")

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self._vocab_config = config
        self._table_index = config.selection_index

    def _parallelize(self, parallelism_context: ParallelismContext) -> None:
        config = self._vocab_config
        self._vocab_group = _VocabGroup.for_context(parallelism_context, config)
        mesh = self._vocab_group.mesh
        from fsdp_turbo.distributed.vocab_parallel import (
            vocab_fully_shard_modules,
            vocab_parallelize_modules,
        )
        from fsdp_turbo.fsdp_turbo_config import FSDPPlanConfig, VPPlanConfig

        vp_plan = VPPlanConfig(**config.vp_plan)
        fsdp_plan = FSDPPlanConfig(**config.fsdp_plan)
        vp_mesh = mesh["vp"]
        vocab_parallelize_modules(self, vp_mesh, vp_plan)
        vocab_fully_shard_modules(
            self,
            mesh["vdp", "vfsdp"],
            vp_plan,
            fsdp_plan,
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
        if self._vocab_config.requires_cpu_backend and isinstance(self.weight, DTensor):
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
        # Titan parallelizes siblings in reverse order, but initializes them
        # in model order. Keep the assigned index for repeated init_states.
        if self._table_index is None:
            self._table_index = self._vocab_group.claim_table_index()
        table_seed = (self._vocab_group.seed + self._table_index * mesh.size()) % (
            2**63
        )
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


@override(
    target=Embedding.Config,
    exact=True,
    fqns=["*.layers.*"],
    description="Ascend FSDPTurbo vocabulary-parallel internal embedding",
)
def npu_vocab_parallel_embedding(
    config: Embedding.Config,
    *,
    vocab_parallel_size: int,
    vp_plan: VPPlanConfig | Mapping[str, Any] | None = None,
    vocab_fsdp_plan: FSDPPlanConfig | Mapping[str, Any] | None = None,
) -> AscendVocabParallelEmbedding.Config:
    """Scope Turbo's plan to matched internal layer embeddings."""
    options = plan_kwargs(vp_plan)
    for name in ("apply_modules", "apply_vfsdp_modules"):
        if options.get(name) is not None:
            raise ValueError(
                "Target embeddings are selected by @override fqns; "
                f"leave vp_plan.{name}=None or use apply_vocab_parallel"
            )
        options[name] = [""]
    if options.get("gradient_divide_factor") is None:
        options["gradient_divide_factor"] = 1.0
    return derive(
        config,
        AscendVocabParallelEmbedding.Config,
        vocab_parallel_size=vocab_parallel_size,
        vp_plan=options,
        fsdp_plan=plan_kwargs(vocab_fsdp_plan),
    )


@override(
    target=VocabParallelTarget,
    exact=True,
    description="Ascend FSDPTurbo vocabulary parallelism for recipe-selected tables",
)
def npu_selected_vocab_parallel_embedding(
    config: VocabParallelTarget,
    **kwargs: Any,
) -> AscendVocabParallelEmbedding.Config:
    """Use the same leaf contract for an explicit selection of tables."""
    return npu_vocab_parallel_embedding(config, **kwargs)
