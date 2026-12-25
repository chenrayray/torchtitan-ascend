# SPDX-License-Identifier: BSD-3-Clause
"""Own Op Replay swap resources for one training run."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from fsdp_turbo.memory.swap.swap_core import SwapCache
    from fsdp_turbo.memory.swap.swap_manager import SwapManager, SwapPlanConfig


logger = logging.getLogger(__name__)


class OpReplayCache:
    """One lazily allocated cache per training run, shared by all scopes."""

    def __init__(self, plan: SwapPlanConfig | None) -> None:
        self._plan = plan
        self._swap_manager: SwapManager | None = None
        self._step_hook: torch.utils.hooks.RemovableHandle | None = None
        self._first_step = True

    def get(self) -> SwapCache:
        if self._swap_manager is None:
            from fsdp_turbo.memory.swap.swap_manager import SwapManager, SwapPlanConfig

            manager = SwapManager(self._plan or SwapPlanConfig())
            cache = manager.get_cache("op_replay")
            # Publish ownership after successful creation so close() cannot
            # retry a failed cache construction.
            self._swap_manager = manager
            return cache
        return self._swap_manager.get_cache("op_replay")

    def attach(self, optimizers: torch.optim.Optimizer) -> None:
        if self._swap_manager is not None:
            self._step_hook = optimizers.register_step_post_hook(self._step_end)

    def _step_end(self, _optimizer, _args, _kwargs) -> None:
        assert self._swap_manager is not None
        self._swap_manager.step_end()
        if self._first_step:
            cache = self._swap_manager.get_cache("op_replay")
            logger.info("Turbo replay first-step cache stats: %s", cache.stats)
            self._first_step = False

    def close(self) -> None:
        if (handle := self._step_hook) is not None:
            handle.remove()
            self._step_hook = None
        manager = self._swap_manager
        self._swap_manager = None
        if manager is not None:
            cache = manager.get_cache("op_replay")
            cache.clear()
            # A failed step may still have copies in flight on the worker device.
            torch.accelerator.synchronize()
            cache.release_empty_slabs()
