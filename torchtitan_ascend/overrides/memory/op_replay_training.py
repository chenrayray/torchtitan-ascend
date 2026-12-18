# SPDX-License-Identifier: BSD-3-Clause
"""Bind Turbo Op Replay configuration and cache lifetime to TorchTitan."""

from __future__ import annotations

import logging
import math
from copy import copy
from dataclasses import dataclass
from typing import cast, TYPE_CHECKING

import torch
from torchtitan.models.common.moe import MoE
from torchtitan.trainer import Trainer
from torchtitan.training_engine import TrainingEngine

from .op_replay_checkpoint import TurboOpReplayRematConfig

if TYPE_CHECKING:
    from fsdp_turbo.memory.op_replay.op_replay import OpReplayScopeConfig
    from fsdp_turbo.memory.recompute.recompute import RecomputePlanConfig
    from fsdp_turbo.memory.swap.swap_core import SwapCache
    from fsdp_turbo.memory.swap.swap_manager import SwapManager, SwapPlanConfig
    from torchtitan.models.base.model import BaseModel


logger = logging.getLogger(__name__)


class TurboOpReplayTrainingEngine(TrainingEngine):
    """Own one shared replay cache for this engine's model.

    Create the cache on first use and call ``step_end()`` once per optimizer
    step to archive statistics. On close, clear the cache, synchronize the
    device, and release the host slabs.
    """

    config: TurboOpReplayTrainer.Config
    device: torch.device
    model_config: BaseModel.Config
    num_completed_steps: int
    _swap_manager: SwapManager | None = None

    def _get_or_create_replay_cache(self) -> SwapCache:
        if self._swap_manager is None:
            from fsdp_turbo.memory.swap.swap_manager import SwapManager, SwapPlanConfig

            # The swap plan describes resources shared by every memory feature,
            # so it stays a trainer-level field rather than an Op Replay one.
            plan = self.config.swap_plan
            manager = SwapManager(SwapPlanConfig() if plan is None else plan)
            cache = manager.get_cache("op_replay")
            # Publish ownership after successful creation so close() cannot
            # retry a failed cache construction.
            self._swap_manager = manager
            return cache
        return self._swap_manager.get_cache("op_replay")

    def _initialize_model(
        self, *, hf_assets_path: str, create_seed_checkpoint: bool = False
    ) -> None:
        if self.device.type != "npu":
            raise RuntimeError("Turbo replay requires an Ascend NPU")
        if self.model_config.local_compile_regions:
            raise ValueError(
                "Turbo replay requires model local compilation to be disabled"
            )
        if next(self.model_config.traverse(MoE.Config), None) is not None:
            raise ValueError("Turbo replay currently requires a dense model")

        config = self.config
        runtime_config = copy(config)
        runtime_config.activation_remat = TurboOpReplayRematConfig(
            recompute_plan=config.recompute_plan,
            op_replay_scopes=config.op_replay_scopes,
            get_replay_cache=self._get_or_create_replay_cache,
        )
        # Only the top-level remat field changes; nested configs stay shared.
        # Bind the cache callback here without mutating the recipe's config.
        self.config = runtime_config
        try:
            super()._initialize_model(
                hf_assets_path=hf_assets_path,
                create_seed_checkpoint=create_seed_checkpoint,
            )
        finally:
            self.config = config

    def optim_step(self) -> torch.Tensor:
        grad_norm = super().optim_step()
        manager = self._swap_manager
        if manager is None:
            return grad_norm
        manager.step_end()
        if self.num_completed_steps == 1:
            cache = manager.get_cache("op_replay")
            logger.info("Turbo replay first-step cache stats: %s", cache.stats)
        return grad_norm

    def close(self) -> None:
        try:
            super().close()
        finally:
            manager = self._swap_manager
            self._swap_manager = None
            if manager is not None:
                cache = manager.get_cache("op_replay")
                cache.clear()
                # Cache waits order device streams; release the host slabs only
                # after every copy finished, including one from an aborted step.
                torch.accelerator.synchronize(self.device)
                cache.release_empty_slabs()


class TurboOpReplayTrainer(Trainer):
    """Select the Engine and configuration that own Turbo Op Replay resources."""

    engine_cls = TurboOpReplayTrainingEngine

    @dataclass(kw_only=True, slots=True)
    class Config(Trainer.Config):
        recompute_plan: RecomputePlanConfig
        op_replay_scopes: tuple[OpReplayScopeConfig, ...] = ()
        # None keeps Turbo's swap defaults; keep_rate, eviction policy, prefetch,
        # pinning and the CPU arena are configured on this shared plan.
        swap_plan: SwapPlanConfig | None = None

        def __post_init__(self) -> None:
            Trainer.Config.__post_init__(self)
            config = cast(Trainer.Config, self)
            if self.recompute_plan.swap_inputs:
                raise ValueError(
                    "Turbo checkpoint input swapping is not wired into this integration"
                )
            parallelism = config.parallelism
            if (
                parallelism.tensor_parallel_degree,
                parallelism.context_parallel_degree,
                parallelism.expert_parallel_degree,
                parallelism.pipeline_parallel_degree,
            ) != (1, 1, 1, 1):
                raise ValueError("Turbo replay requires TP=CP=EP=PP=1")
            if (
                not config.training.disable_cuda_graphs
                or config.optim.enable_cuda_graph
            ):
                raise ValueError("Turbo replay requires graph execution to be disabled")
            if config.activation_remat is not None:
                raise ValueError(
                    "Turbo replay requires the upstream remat policy to be disabled"
                )
            if (
                config.validator is not None
                or config.sdc_replayer is not None
                or config.dist_moe_runtime is not None
                or config.create_seed_checkpoint
            ):
                raise ValueError(
                    "Turbo replay does not support validation, SDC replay, "
                    "a distributed MoE runtime, or seed checkpoint creation"
                )
            if self.swap_plan is not None and not math.isfinite(
                self.swap_plan.capacity_mb
            ):
                raise ValueError("swap_plan.capacity_mb must be finite")
