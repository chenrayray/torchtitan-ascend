# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""One quorum decision and one optimizer update per training step."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, TYPE_CHECKING

from torchtitan.experiments.torchft.optimizer import TorchFTOptimizersContainer

if TYPE_CHECKING:
    from torchft_ascend.extensions.manager import ManagerEx
    from torchft_ascend.extensions.recovery.hccl import HcclRecovery

    from .manager import NPUTorchFTManager


class NPUTorchFTOptimizersContainer(TorchFTOptimizersContainer):
    """Optimizer container that wraps the update in NPU device recovery."""

    # optimizers is set by the Any-typed base constructor; all redeclared for the type checker.
    optimizers: Any
    hccl_recovery: "HcclRecovery"
    _transaction_manager: "ManagerEx"

    @dataclass(kw_only=True, slots=True)
    class Config(TorchFTOptimizersContainer.Config):
        if TYPE_CHECKING:
            # Inherited from the Any-typed base config; redeclared for visibility only.
            optimizers: Any

    def configure_fault_tolerance(self, ft_manager: "NPUTorchFTManager") -> None:
        super().configure_fault_tolerance(ft_manager)
        self.hccl_recovery = ft_manager.process_group.recovery
        self._transaction_manager = ft_manager.manager

    def zero_grad(self, set_to_none: bool = True) -> None:
        # Inside forward_backward: start the attempt and quorum here to keep the step one ordered attempt.
        self.hccl_recovery.begin_attempt()
        self._transaction_manager._begin_step()
        super().zero_grad(set_to_none=set_to_none)

    def step(self, closure: Callable[[], float] | None = None) -> float | None:
        if closure is not None:
            raise ValueError("TorchFT optimizer does not support closures")
        if not self._transaction_manager.should_commit():
            return None
        self.hccl_recovery.apply_optimizer(self._step_optimizers)

    def _step_optimizers(self) -> None:
        # Direct dispatch preserves the upstream fix for recursive container hooks.
        for optimizer in self.optimizers:
            optimizer.step()
