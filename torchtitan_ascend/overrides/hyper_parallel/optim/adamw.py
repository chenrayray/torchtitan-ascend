# SPDX-License-Identifier: BSD-3-Clause
"""TorchTitan adapter for HyperParallel AdamW."""

from collections.abc import Iterable
from dataclasses import dataclass, replace
from typing import Any

import hyper_parallel.core.optimizer.utils  # noqa: F401 - install rank0 logging helpers
import torch
from hyper_parallel.core.optimizer.adamw import AdamW as _HyperParallelAdamW
from hyper_parallel.core.optimizer.dtensor_compat import detect_dtensor_backend
from torchtitan.components.optim import BaseOptimizer
from torchtitan.distributed import ParallelismContext

from ._utils import initialize_group_steps, materialize_param_groups
from .swap_optimizer import (
    _require_hyper_parallel_optimizer_container,
    HyperParallelSwapOptimizerConfig,
    swap_adamw_optimizer,
)


class HyperParallelAdamW(_HyperParallelAdamW, BaseOptimizer):
    """Expose HyperParallel AdamW through TorchTitan's optimizer config API."""

    param_groups: list[dict[str, Any]]
    state: dict[Any, dict[str, Any]]

    @dataclass(kw_only=True, slots=True)
    class Config(BaseOptimizer.Config):
        """Configuration for HyperParallel AdamW in a TorchTitan container."""

        lr: float = 1e-3
        betas: tuple[float, float] = (0.9, 0.999)
        eps: float = 1e-8
        weight_decay: float = 0.01
        amsgrad: bool = False
        maximize: bool = False
        swap: HyperParallelSwapOptimizerConfig | None = None

        def build(
            self,
            *,
            params: Iterable[dict[str, Any]] | Iterable[torch.Tensor],
            parallelism_context: ParallelismContext | None = None,
        ) -> torch.optim.Optimizer:
            """Build AdamW and optionally wrap it with optimizer-state swap."""
            config = replace(self)
            _require_hyper_parallel_optimizer_container()
            optimizer = HyperParallelAdamW(config, params=params)
            if config.swap is None:
                return optimizer
            return swap_adamw_optimizer(optimizer, config.swap)

    def __init__(
        self,
        config: Config,
        *,
        params: Iterable[dict[str, Any]] | Iterable[torch.Tensor],
    ) -> None:
        param_groups = materialize_param_groups(params)
        detect_dtensor_backend(param_groups, [])
        super().__init__(
            param_groups,
            lr=config.lr,
            betas=config.betas,
            eps=config.eps,
            weight_decay=config.weight_decay,
            amsgrad=config.amsgrad,
            maximize=config.maximize,
        )
        initialize_group_steps(self)
        if config.swap is None:
            self._initialize_checkpoint_state()

    def _initialize_checkpoint_state(self) -> None:
        """Initialize checkpoint moments without a dummy step; swap stays lazy."""
        for group in self.param_groups:
            state_names = ("exp_avg", "exp_avg_sq")
            if group["amsgrad"]:
                state_names += ("max_exp_avg_sq",)
            for param in group["params"]:
                for name in state_names:
                    self.state[param][name] = torch.zeros_like(
                        param, memory_format=torch.preserve_format
                    )
