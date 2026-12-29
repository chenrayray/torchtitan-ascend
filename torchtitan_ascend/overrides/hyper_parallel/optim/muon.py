# SPDX-License-Identifier: BSD-3-Clause
"""TorchTitan adapter for HyperParallel Muon."""

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal

import torch
from hyper_parallel.core.optimizer.dtensor_compat import detect_dtensor_backend
from hyper_parallel.core.optimizer.muon import Muon as _HyperParallelMuon
from hyper_parallel.core.optimizer.swap_optimizer import swap_optimizer
from torchtitan.components.optim import BaseOptimizer
from torchtitan.distributed import ParallelismContext

from ._dtensor import group_parameters_for_hsdp
from ._utils import initialize_group_steps, iter_parameters, materialize_param_groups
from .swap_optimizer import (
    _require_hyper_parallel_optimizer_container,
    HyperParallelSwapOptimizerConfig,
)


class HyperParallelMuon(_HyperParallelMuon, BaseOptimizer):
    """Expose HyperParallel Muon through TorchTitan's optimizer config API."""

    _hsdp_assignment_batches: dict[int, dict[str, Any]]
    _hsdp_grouping: dict[int, tuple[list[Any], list[Any]]]
    param_groups: list[dict[str, Any]]
    state: dict[Any, dict[str, Any]]
    unshard_params_by_group: dict[int, list[torch.Tensor]]

    @dataclass(kw_only=True, slots=True)
    class Config(BaseOptimizer.Config):
        """Configuration for HyperParallel Muon in a TorchTitan container."""

        lr: float = 2e-2
        weight_decay: float = 0.1
        matched_adamw_rms: float = 0.2
        momentum: float | tuple[float, ...] = 0.95
        momentum_mode: Literal["legacy", "vanilla"] = "vanilla"
        nesterov: bool = True
        ns_steps: int = 5
        ns_variant: Literal["legacy", "asym5", "custom"] = "asym5"
        hsdp_replica_count: int | None = None
        ns_coefficients: Sequence[tuple[float, float, float]] | None = None
        ns_epsilon: float = 1e-10
        zeropower_fn: Callable[..., torch.Tensor] | None = None
        momentum_update_fn: Callable[..., Iterable[torch.Tensor]] | None = None
        reshape_fn: Callable[..., Iterable[torch.Tensor]] | None = None
        ns_transform_fn: Callable[..., Any] | None = None
        post_update_fn: Callable[..., None] | None = None
        zero_rms_scale_mode: Literal["zero", "use_lr"] = "zero"
        apply_lr_in_update: bool = False
        overlap_shard_comm: bool = True
        swap: HyperParallelSwapOptimizerConfig | None = None

        def build(
            self,
            *,
            params: Iterable[dict[str, Any]] | Iterable[torch.Tensor],
            parallelism_context: ParallelismContext | None = None,
        ) -> torch.optim.Optimizer:
            """Build Muon and optionally wrap it with optimizer-state swap."""
            config = replace(self)
            _require_hyper_parallel_optimizer_container()
            optimizer = HyperParallelMuon(config, params=params)
            if config.swap is None:
                return optimizer
            return swap_optimizer(optimizer, config.swap)

    def __init__(
        self,
        config: Config,
        *,
        params: Iterable[dict[str, Any]] | Iterable[torch.Tensor],
    ) -> None:
        param_groups = materialize_param_groups(params)
        parameters = list(iter_parameters(param_groups))
        invalid = [
            getattr(param, "model_name", "<unnamed>")
            for param in parameters
            if param.ndim < 2
        ]
        if invalid:
            raise ValueError(
                "HyperParallelMuon only supports matrix parameters; "
                f"got non-matrix parameters: {invalid}"
            )

        detect_dtensor_backend([], param_groups)
        super().__init__(
            param_groups,
            lr=config.lr,
            weight_decay=config.weight_decay,
            matched_adamw_rms=config.matched_adamw_rms,
            momentum=config.momentum,
            momentum_mode=config.momentum_mode,
            nesterov=config.nesterov,
            ns_steps=config.ns_steps,
            ns_variant=config.ns_variant,
            hsdp_replica_count=config.hsdp_replica_count,
            ns_coefficients=config.ns_coefficients,
            ns_epsilon=config.ns_epsilon,
            zeropower_fn=config.zeropower_fn,
            momentum_update_fn=config.momentum_update_fn,
            reshape_fn=config.reshape_fn,
            ns_transform_fn=config.ns_transform_fn,
            post_update_fn=config.post_update_fn,
            zero_rms_scale_mode=config.zero_rms_scale_mode,
            apply_lr_in_update=config.apply_lr_in_update,
            overlap_shard_comm=config.overlap_shard_comm,
        )
        initialize_group_steps(self)
        if config.swap is None:
            for param in self._local_state_parameters(parameters):
                self.state[param]["momentum_buffer"] = torch.zeros_like(
                    param, memory_format=torch.preserve_format
                )

    def _group_dtensor_by_mesh(self) -> None:
        """Preserve native DTensor shard order in HyperParallel's HSDP schedule."""
        self._hsdp_grouping = {
            index: group_parameters_for_hsdp(group["params"])
            for index, group in enumerate(self.param_groups)
        }

    def _local_state_parameters(
        self, params: Iterable[torch.Tensor]
    ) -> list[torch.Tensor]:
        """Select parameters whose Muon state is owned by this rank."""
        parameters = list(params)
        schedule = self._hsdp_assignment_batches
        if not schedule:
            return parameters

        local_param_ids: set[int] = set()
        for group_index, group in enumerate(self.param_groups):
            info = schedule.get(group_index)
            if not info:
                local_params = self.unshard_params_by_group.get(
                    group_index, group["params"]
                )
                local_param_ids.update(id(param) for param in local_params)
                continue

            local_param_ids.update(id(param) for param in info.get("no_comm", []))
            for batch_group in info.get("batch_groups", []):
                for assignment in batch_group.get("sub_batches", []):
                    local_param_ids.update(
                        id(param) for param in assignment.owned_params
                    )

        return [param for param in parameters if id(param) in local_param_ids]
