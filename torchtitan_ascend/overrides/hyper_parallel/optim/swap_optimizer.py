# SPDX-License-Identifier: BSD-3-Clause
"""HyperParallel optimizer container and swap integration for TorchTitan."""

from contextlib import AbstractContextManager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, cast

from hyper_parallel.core.optimizer.swap_adam import swap_adam, TorchNewAdamWAdapter
from hyper_parallel.core.optimizer.swap_optimizer import (
    is_swap_optimizer,
    SwapOptimizerConfig as HyperParallelSwapOptimizerConfig,
)
from hyper_parallel.core.optimizer.swap_optimizer_base import (
    SwapOptimizer as _CoreSwapOptimizer,
)
from torch import nn
from torch.distributed.tensor import DTensor as TorchDTensor
from torchtitan.components.optim import OptimizersContainer
from torchtitan.components.optim.utils import (
    get_flat_optim_state_dict,
    init_optim_state,
    load_flat_optim_state_dict,
)
from torchtitan.distributed import ParallelismContext

from ._dtensor import restore_checkpoint_layout

_HYPER_PARALLEL_CONTAINER_BUILD_ACTIVE: ContextVar[bool] = ContextVar(
    "hyper_parallel_container_build_active",
    default=False,
)


def _require_hyper_parallel_optimizer_container() -> None:
    """Reject managed optimizers built by TorchTitan's regular container."""
    if not _HYPER_PARALLEL_CONTAINER_BUILD_ACTIVE.get():
        raise ValueError(
            "This HyperParallel optimizer configuration requires "
            "HyperParallelOptimizersContainer instead of OptimizersContainer"
        )


def _supports_checkpoint_state_broadcast(optimizer: Any) -> bool:
    """Return whether an optimizer can broadcast state for checkpointing."""
    broadcast = getattr(optimizer, "_broadcast_state_fused_for_ckpt", None)
    return callable(broadcast)


class _TorchDTensorPackedAdamWAdapter(TorchNewAdamWAdapter):
    """Keep native Torch DTensor identity for lazily-created packed states."""

    _slots: dict[tuple[int, str], Any]
    optimizer: Any
    runtime: Any

    def _init_param_state(self, param: Any, group: dict[str, Any]) -> None:
        super()._init_param_state(param, group)
        if not self.runtime.packed_enabled or not isinstance(param, TorchDTensor):
            return

        state = self.optimizer.state[param]
        for key in cast(Any, self)._configured_state_keys():
            slot = self._slots.get((id(param), key))
            if slot is None or not slot.packed or slot.tensor is not None:
                continue
            self._promote_pending_slot(param, key, state, slot)

    def _promote_pending_slot(
        self,
        param: Any,
        key: str,
        state: dict[str, Any],
        slot: Any,
    ) -> None:
        """Attach a native DTensor shell before a packed state is staged."""
        logical_tensor = self.runtime.make_empty_state_like(param)
        cpu_tensor = self.runtime.make_zero_cpu_tensor_like(param)
        slot.tensor = logical_tensor
        slot.logical_tensor = logical_tensor
        slot.cpu_tensor = cpu_tensor
        slot.state = "host"
        try:
            self.runtime.release_device_storage(slot)
        except Exception:
            slot.tensor = None
            slot.logical_tensor = None
            slot.cpu_tensor = None
            slot.state = "pending"
            raise
        state[key] = logical_tensor


def swap_adamw_optimizer(
    optimizer: Any,
    config: HyperParallelSwapOptimizerConfig,
) -> Any:
    """Wrap AdamW, patching native Torch DTensor packed-state creation."""
    if config.packed_swap and any(
        isinstance(param, TorchDTensor)
        for group in optimizer.param_groups
        for param in group["params"]
    ):
        return _CoreSwapOptimizer(
            optimizer,
            config,
            adapter_factory=_TorchDTensorPackedAdamWAdapter,
        )
    return swap_adam(optimizer, config)


class HyperParallelOptimizersContainer(OptimizersContainer):
    """Checkpoint regular, owner-only, and swap HyperParallel optimizers."""

    optimizers: list[Any]

    @dataclass(kw_only=True, slots=True)
    class Config(OptimizersContainer.Config):
        pass

    def __init__(
        self,
        config: Config,
        *,
        model_parts: list[nn.Module],
        enable_accelerator_graph: bool = False,
        parallelism_context: ParallelismContext | None = None,
    ) -> None:
        token = _HYPER_PARALLEL_CONTAINER_BUILD_ACTIVE.set(True)
        try:
            super().__init__(
                config,
                model_parts=model_parts,
                enable_accelerator_graph=enable_accelerator_graph,
                parallelism_context=parallelism_context,
            )
        finally:
            _HYPER_PARALLEL_CONTAINER_BUILD_ACTIVE.reset(token)

    def state_dict(self) -> dict[str, Any]:
        """Export flat FQN state while honoring managed state lifetimes."""
        prepared = []
        try:
            for optimizer in self.optimizers:
                if is_swap_optimizer(optimizer):
                    prepare = getattr(optimizer, "_prepare_swap_checkpoint", None)
                    if callable(prepare):
                        prepare()
                        prepared.append(optimizer)
                    continue
                if _supports_checkpoint_state_broadcast(optimizer):
                    if getattr(optimizer, "_param_to_broadcast_info", None):
                        prepared.append(optimizer)
                    continue

            for optimizer in prepared:
                broadcast = getattr(optimizer, "_broadcast_state_fused_for_ckpt", None)
                if callable(broadcast):
                    broadcast()

            result: dict[str, Any] = {}
            for optimizer in self.optimizers:
                if not is_swap_optimizer(
                    optimizer
                ) and not _supports_checkpoint_state_broadcast(optimizer):
                    init_optim_state(optimizer)
                optimizer_state = get_flat_optim_state_dict(optimizer)
                if is_swap_optimizer(optimizer):
                    restore_checkpoint_layout(optimizer, optimizer_state)
                result.update(optimizer_state)
            return result
        finally:
            for optimizer in reversed(prepared):
                cleanup = getattr(optimizer, "cleanup_synced_state", None)
                if callable(cleanup):
                    cleanup()
                    continue
                finish = getattr(optimizer, "_finish_swap_checkpoint", None)
                if callable(finish):
                    finish()

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restore flat FQN state without stepping managed optimizers."""
        for optimizer in self.optimizers:
            if not is_swap_optimizer(optimizer):
                if not _supports_checkpoint_state_broadcast(optimizer):
                    init_optim_state(optimizer)
                load_flat_optim_state_dict(optimizer, state_dict)
                continue

            load_context = getattr(optimizer, "_swap_checkpoint_load_context", None)
            context: AbstractContextManager[Any] = nullcontext()
            if callable(load_context):
                context = cast(
                    AbstractContextManager[Any], load_context(state_dict, True)
                )
            with context:
                load_flat_optim_state_dict(optimizer, state_dict)
