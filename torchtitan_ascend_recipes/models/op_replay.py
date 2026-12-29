# SPDX-License-Identifier: BSD-3-Clause
"""Compose Turbo activation replay with the trainer selected by the recipe."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from torchtitan.config import derive
from torchtitan.trainer import Trainer

from torchtitan_ascend.overrides.memory.op_replay_checkpoint import (
    TurboOpReplayRematConfig,
)

from torchtitan_ascend.overrides.memory.op_replay_training import OpReplayCache

if TYPE_CHECKING:
    from fsdp_turbo.memory.op_replay.op_replay import OpReplayScopeConfig
    from fsdp_turbo.memory.recompute.recompute import RecomputePlanConfig
    from fsdp_turbo.memory.swap.swap_manager import SwapPlanConfig


def _validate_config(config: Trainer.Config) -> None:
    policy = config.activation_remat
    if not isinstance(policy, TurboOpReplayRematConfig):
        raise ValueError("Do not replace activation_remat after applying Turbo replay")
    if config.model.local_compile.regions:
        raise ValueError("Turbo replay requires model local compilation to be disabled")
    if (
        not config.training.disable_accelerator_graphs
        or config.optim.enable_accelerator_graph
    ):
        raise ValueError("Turbo replay requires graph execution to be disabled")
    if (
        config.validator is not None
        or config.sdc_replayer is not None
        or config.create_seed_checkpoint
    ):
        raise ValueError(
            "Turbo replay does not support validation, SDC replay, or seed checkpoint creation"
        )


def apply_op_replay(
    config: Trainer.Config,
    *,
    recompute_plan: RecomputePlanConfig,
    op_replay_scopes: tuple[OpReplayScopeConfig, ...] = (),
    swap_plan: SwapPlanConfig | None = None,
) -> Trainer.Config:
    """Add Turbo checkpointing and optional replay to a recipe's trainer."""
    if config.activation_remat is not None:
        raise ValueError(
            "Disable the existing activation_remat before applying Turbo replay"
        )
    base_config = type(config)
    trainer_cls = base_config._owner

    # Trainer has no close hook. Extend the selected owner without replacing
    # its engine, optimizer, or model-specific config initialization.
    class WithOpReplay(trainer_cls):
        @dataclass(kw_only=True, slots=True)
        class Config(base_config):
            def __post_init__(self) -> None:
                base_config.__post_init__(self)
                _validate_config(self)

        def __init__(self, config: Config, **kwargs) -> None:
            # Config.build() copies only the top level. Bind the cache on a
            # fresh policy so two runs of the same recipe never share it.
            self._replay_cache = OpReplayCache(config.activation_remat.swap_plan)
            pipeline = config.parallelism.pipeline_parallel_degree > 1
            policy = config.activation_remat = replace(
                config.activation_remat,
                get_replay_cache=self._replay_cache.get,
                pipeline_parallel=pipeline,
            )
            try:
                super().__init__(config=config, **kwargs)
            except BaseException:
                self._replay_cache.close()
                raise
            try:
                if pipeline:
                    policy.validate_pipeline_targets(
                        self.engine.parallelism_context.get_mesh("pp"),
                        device=self.engine.device,
                    )
                self._replay_cache.attach(self.engine.optim.optimizers)
            except BaseException:
                self.close()
                raise

        def close(self) -> None:
            try:
                super().close()
            finally:
                self._replay_cache.close()

    # Post-init can rebuild model subtrees, and the CLI mutates override and comm.
    return derive(
        deepcopy(config),
        WithOpReplay.Config,
        activation_remat=TurboOpReplayRematConfig(
            recompute_plan=recompute_plan,
            op_replay_scopes=op_replay_scopes,
            swap_plan=swap_plan,
        ),
    )
