# SPDX-License-Identifier: BSD-3-Clause
"""Shared settings for synchronous Ascend RL recipes."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torchtitan.rl.controller.controller import Controller


def apply_ascend_rl(config: Controller.Config) -> None:
    """Keep one rollout batch in flight and reset cached KV on policy updates."""
    config.generator_router.hot_swap = False
    config.async_loop.target_offpolicy_steps = 0
    config.async_loop.windowed_fifo_batches = 1
    config.rollouter.worker_pool_size = 1
    config.generator.reset_kv_cache_on_model_state_dict_load = True
    config.metrics.enable_wandb = False
    config.trainer.debug.seed = 100
    for role in (config.trainer, config.generator):
        role.debug.enable_structured_logging = True
