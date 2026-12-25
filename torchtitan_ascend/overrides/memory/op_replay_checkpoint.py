# SPDX-License-Identifier: BSD-3-Clause
"""Install Turbo activation checkpointing and Op Replay on a model instance."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field, InitVar, replace
from functools import wraps
from typing import TYPE_CHECKING
from weakref import WeakSet

import torch
from torchtitan.distributed.activation_remat import ActivationRematConfig
from torchtitan.models.base.module import Module

from torchtitan_ascend.device import get_device_name

if TYPE_CHECKING:
    from fsdp_turbo.memory.op_replay.op_replay import OpReplayScopeConfig
    from fsdp_turbo.memory.recompute.recompute import RecomputePlanConfig
    from fsdp_turbo.memory.swap.swap_core import SwapCache
    from fsdp_turbo.memory.swap.swap_manager import SwapPlanConfig
    from torch.distributed.device_mesh import DeviceMesh


logger = logging.getLogger(__name__)

_COLLECTIVE_OP_NAMESPACES = frozenset(
    {"c10d", "c10d_functional", "_c10d_functional", "_c10d_functional_autograd"}
)


def _validate_replay_scopes(scope_configs: tuple[OpReplayScopeConfig, ...]) -> None:
    """Check scope options and supported operators before allocating the cache."""
    from fsdp_turbo.memory.op_replay.op_replay import OpReplayScope

    for config in scope_configs:
        # Let Turbo resolve explicit and default whitelists before checking ops.
        for op in OpReplayScope.from_config(config).cache_ops:
            if not isinstance(op, torch._ops.OpOverload):
                raise ValueError(f"Expected a dispatcher overload, got {op!r}")
            if op.namespace in _COLLECTIVE_OP_NAMESPACES:
                raise ValueError(
                    f"Turbo Op Replay cannot cache collective operators: {op}"
                )
            schema = op._schema
            if schema.is_mutable:
                raise ValueError(
                    f"Turbo Op Replay cannot cache mutable operators: {op}"
                )
            if any(result.alias_info is not None for result in schema.returns):
                raise ValueError(
                    f"Turbo Op Replay cannot cache aliasing operators: {op}"
                )


def _checkpoint_targets(
    modules: dict[str, torch.nn.Module], pattern: str
) -> list[tuple[torch.nn.Module, str]]:
    """Resolve Turbo's module-first patterns to concrete callables."""
    from fsdp_turbo.utils.str_match import module_name_match

    matches = [
        (module, "forward")
        for name, module in modules.items()
        if module_name_match(pattern, name)
    ]
    parent, _, method = pattern.rpartition(".")
    if matches or not parent or not method:
        return matches
    return [
        (module, method)
        for name, module in modules.items()
        if module_name_match(parent, name) and callable(getattr(module, method, None))
    ]


def _configure_checkpoint_regions(
    model: torch.nn.Module, patterns: list[str]
) -> tuple[list[str], set[tuple[torch.nn.Module, str]]]:
    """Name candidate subtrees and select this pipeline stage's targets."""
    modules = dict(model.named_modules())
    local = []
    targets = set()
    for pattern in patterns:
        matches = _checkpoint_targets(modules, pattern)
        if matches:
            local.append(pattern)
            targets.update(matches)

    # Keep the target's own name and any existing save/recompute policies.
    # Method owners can also contain children called outside the checkpoint.
    if isinstance(model, Module):
        covered = {child for root, _ in targets for child in root.modules()}
        for name, module in modules.items():
            if isinstance(module, Module) and module in covered:
                module._remat_module_fqn = name
    return local, targets


def _restore_inputs_before_backward(function):
    """Trigger replay before a retained region's backward reads its inputs."""
    from torch.utils._pytree import tree_map_only
    from torch_remat._recompute_boundary import _checkpoint_recompute_boundary
    from torch_remat._region import _state

    def add_boundary(tensor):
        return (
            _checkpoint_recompute_boundary(tensor) if tensor.requires_grad else tensor
        )

    @wraps(function)
    def forward_with_boundary(*args, **kwargs):
        output = function(*args, **kwargs)
        state = _state.get()
        # Use the same recipes on both passes, even if an output was discarded.
        # Forward-only statistics need no boundary and can still stop early.
        if state is None or not any(
            record.saved_input_recipes for record in state.region_state.records.values()
        ):
            return output
        return tree_map_only(torch.Tensor, add_boundary, output)

    return forward_with_boundary


def _remat_replay_context(replay_context):
    """Keep forward-only work out of Turbo's per-operator FIFO queues."""
    from fsdp_turbo.memory.op_replay.op_replay import (
        OpReplayCachingMode,
        OpReplayReplayingMode,
    )
    from torch.utils._python_dispatch import TorchDispatchMode
    from torch_remat._region import _active_save_op

    class RematFilter(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args: tuple = (), kwargs=None):
            # Outside its retained decision TokenChoiceTopKRouter counts
            # tokens with a forward-only reduction of the boolean routing map.
            counts_tokens = (
                func is torch.ops.aten.sum.dim_IntList
                and not torch.is_grad_enabled()
                and args[0].dtype == torch.bool
                and args[0].ndim == 2
                and args[1] == [0]
            )
            if counts_tokens or _active_save_op.get() is not None:
                return func(*args, **(kwargs or {}))
            return super().__torch_dispatch__(func, types, args, kwargs)

    class CachingMode(RematFilter, OpReplayCachingMode):
        pass

    class ReplayingMode(RematFilter, OpReplayReplayingMode):
        pass

    def context_fn():
        caching, replaying = replay_context()
        return CachingMode(caching.session), ReplayingMode(replaying.session)

    return context_fn


def _remat_context():
    from torch_remat._region import _checkpoint_context_fn, _state

    # Method targets can overlap at runtime even when module paths are disjoint.
    if _state.get() is not None:
        raise RuntimeError("Nested torch_remat checkpoints are not supported")
    return _checkpoint_context_fn()


def _stateful_checkpoint_context(replay_context):
    if replay_context is None:
        return _remat_context
    from fsdp_turbo.memory.recompute.recompute import compose_checkpoint_contexts

    return compose_checkpoint_contexts(
        [_remat_context, _remat_replay_context(replay_context)]
    )


@dataclass(kw_only=True)
class TurboOpReplayRematConfig(ActivationRematConfig):
    """Activate Turbo checkpointing and replay before TorchTitan shards the model."""

    save_regions: list[str] = field(default_factory=list, init=False)
    recompute_plan: RecomputePlanConfig
    op_replay_scopes: tuple[OpReplayScopeConfig, ...] = ()
    swap_plan: SwapPlanConfig | None = None
    # Runtime bindings must stay out of the serialized recipe.
    get_replay_cache: InitVar[Callable[[], SwapCache] | None] = None
    pipeline_parallel: InitVar[bool] = False

    def __post_init__(self, get_replay_cache, pipeline_parallel) -> None:
        super().__post_init__()
        if self.recompute_plan.swap_inputs:
            raise ValueError("Turbo checkpoint input swapping is not supported")
        self._get_replay_cache = get_replay_cache
        self._roots: WeakSet[Module] = WeakSet()
        self._pipeline_targets: set[str] | None = set() if pipeline_parallel else None

    @property
    def requires_turbo_host_streams(self) -> bool:
        return bool(self.op_replay_scopes)

    def validate_pipeline_targets(
        self, pp_mesh: DeviceMesh, *, device: torch.device
    ) -> None:
        """Check coverage once per PP rank, after all of its stages are built."""
        if self._pipeline_targets is None:
            return
        from torchtitan.distributed.utils import dist_sum_tensor

        patterns = self.recompute_plan.apply_modules
        if not patterns:
            return
        found = torch.tensor(
            [int(pattern in self._pipeline_targets) for pattern in patterns],
            dtype=torch.int32,
            device=device,
        )
        counts = dist_sum_tensor(found, pp_mesh).tolist()
        missing = [
            name for name, count in zip(patterns, counts, strict=True) if not count
        ]
        if missing:
            raise RuntimeError(f"No checkpoint target on any pipeline stage: {missing}")

    def apply(
        self,
        model: Module,
        *,
        saved_tensors_hooks: Callable[..., object] | None = None,
    ) -> None:
        if saved_tensors_hooks is not None:
            raise ValueError(
                "Turbo Op Replay does not use torch_remat saved-tensor hooks"
            )

        # A multimodal encoder is already covered by its root, whereas a
        # second local pipeline stage needs its own checkpoint wrappers.
        if any(model is child for root in self._roots for child in root.modules()):
            return
        self._roots.add(model)
        plan = self.recompute_plan
        get_device_name()
        from fsdp_turbo.memory.recompute.recompute import recompute_modules

        if self.op_replay_scopes or self.swap_plan is not None:
            # Finalize Turbo's own settings only after the worker selects a device.
            from fsdp_turbo.fsdp_turbo_config import FSDPTurboConfig, MemoryConfig

            memory = MemoryConfig(
                recompute=bool(plan.apply_modules),
                recompute_plan=plan,
                op_replay_scopes=list(self.op_replay_scopes),
            )
            if self.swap_plan is not None:
                memory.swap_plan = self.swap_plan
            FSDPTurboConfig(memory=memory)

        targets = set()
        if isinstance(model, Module) or self._pipeline_targets is not None:
            local, targets = _configure_checkpoint_regions(model, plan.apply_modules)
            if self._pipeline_targets is not None:
                if not local:
                    return
                self._pipeline_targets.update(local)
                plan = replace(plan, apply_modules=local)
        context_fn = None
        if self.op_replay_scopes:
            from fsdp_turbo.memory.op_replay.op_replay import build_op_replay_context_fn

            _validate_replay_scopes(self.op_replay_scopes)
            assert self._get_replay_cache is not None
            context_fn = build_op_replay_context_fn(
                model,
                list(self.op_replay_scopes),
                use_reentrant=False,
                op_cache=self._get_replay_cache(),
            )

        if isinstance(model, Module):
            context_fn = _stateful_checkpoint_context(context_fn)
            # Install after replay scopes, inside the checkpoint Turbo adds next.
            # A module and its explicit .forward refer to the same target.
            for module, method in targets:
                function = getattr(module, method)
                setattr(module, method, _restore_inputs_before_backward(function))

        logger.info("Turbo checkpoint plan: %s", plan)
        logger.info("Turbo Op Replay scopes: %s", self.op_replay_scopes)
        recompute_modules(
            model,
            plan,
            context_fn_factory=lambda module: context_fn,
            reject_nested=context_fn is not None,
        )
