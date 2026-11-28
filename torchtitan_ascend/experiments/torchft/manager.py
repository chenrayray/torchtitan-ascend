# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Synchronous TorchFT manager for the NPU FSDP training path."""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import timedelta
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
import torchft
from torch.distributed._composable.fsdp.fully_shard import FSDPModule

from torchft_ascend.extensions.manager import ManagerEx
from torchft_ascend.extensions.process_group import ProcessGroupHCCLEx
from torchtitan.experiments.torchft.config.job_config import FaultTolerance
from torchtitan.experiments.torchft.manager import TorchFTManager

if TYPE_CHECKING:
    from torchft.process_group import ManagedProcessGroup


def _set_fsdp_all_reduce_hook(
    module: FSDPModule,
    hook: Callable[[torch.Tensor], None],
) -> None:
    state = module._get_fsdp_state()
    param_groups = state._fsdp_param_groups
    if len(param_groups) <= 1:
        module.set_all_reduce_hook(hook)
        return

    if not all(hasattr(group, "_all_reduce_hook") for group in param_groups):
        raise RuntimeError(
            "The installed PyTorch FSDP parameter-group API is incompatible with TorchFT all-reduce hooks."
        )
    for param_group in param_groups:
        param_group._all_reduce_hook = hook


def _install_all_reduce_hooks(
    model_parts: list[torch.nn.Module],
    hook: Callable[[torch.Tensor], None],
) -> int:
    num_fsdp_modules = 0

    def apply_hook(module: torch.nn.Module) -> None:
        nonlocal num_fsdp_modules
        if not isinstance(module, FSDPModule):
            return
        num_fsdp_modules += 1
        _set_fsdp_all_reduce_hook(module, hook)

    for model_part in model_parts:
        model_part.apply(apply_hook)
    return num_fsdp_modules


class NPUTorchFTManager(TorchFTManager):
    """TorchFT manager bound to the HCCL process group and NPU device recovery."""

    if TYPE_CHECKING:
        # TorchFT is optional in base CI; inherited members redeclared for the type checker.
        manager: ManagerEx
        enabled: bool

    @dataclass(kw_only=True, slots=True)
    class Config(FaultTolerance):
        if TYPE_CHECKING:
            # Redeclared from the Any-typed base with real defaults for keyword construction.
            replica_id: int = 0
            group_size: int = 0
            min_replica_size: int = 1

        enable: bool = True
        process_group: str = "hccl"
        use_async_quorum: bool = False
        quorum_timeout_seconds: int = 300
        """Vote deadline; must cover state export/load and a dead peer's full restart recycle."""
        device_recovery_timeout_seconds: int = 60
        max_consecutive_hccl_recoveries: int = 3
        quorum_warmup_timeout_seconds: int = 90

    @staticmethod
    def validate_config(config: Config) -> None:
        if not config.enable:
            raise ValueError("NPU TorchFT requires enabled fault tolerance")
        if config.process_group != "hccl":
            raise ValueError("NPU TorchFT requires the hccl process group")
        if config.use_async_quorum or config.semi_sync_method is not None:
            raise ValueError(
                "NPU TorchFT supports synchronous quorum only; asynchronous quorum, LocalSGD and DiLoCo are unsupported"
            )
        if config.group_size < 2:
            raise ValueError("NPU TorchFT requires at least two elastic DP replicas")
        if not 1 <= config.min_replica_size <= config.group_size:
            raise ValueError("min_replica_size must be between 1 and group_size")
        if not 0 <= config.replica_id < config.group_size:
            raise ValueError("replica_id must be between 0 and group_size - 1")
        if (
            config.quorum_timeout_seconds <= 0
            or config.device_recovery_timeout_seconds <= 0
            or config.quorum_warmup_timeout_seconds <= 0
            or config.max_consecutive_hccl_recoveries <= 0
        ):
            raise ValueError(
                "TorchFT timeouts and the consecutive recovery limit must be positive"
            )

    def __init__(self, config: Config) -> None:
        self.validate_config(config)
        self.group_size = config.group_size
        self.replica_id = config.replica_id
        # Required by the optimizer container interface; quorum runs synchronously below.
        self.use_async_quorum = False
        self.process_group = ProcessGroupHCCLEx(
            timedelta(milliseconds=config.process_group_timeout_ms),
            warmup_timeout=timedelta(seconds=config.quorum_warmup_timeout_seconds),
            recovery_timeout=timedelta(seconds=config.device_recovery_timeout_seconds),
            # Post-recovery canary: fails a worker with an unusable device so torchrun restarts it.
            canary_timeout=timedelta(seconds=15),
        )
        self._manager = ManagerEx(
            pg=self.process_group,
            min_replica_size=config.min_replica_size,
            load_state_dict=None,
            state_dict=None,
            use_async_quorum=False,
            replica_id=f"torchtitan_ft_{config.replica_id}",
            init_sync=True,
            quorum_timeout=timedelta(seconds=config.quorum_timeout_seconds),
        )
        self.replicate_pg = torchft.process_group.ManagedProcessGroup(self._manager)
        self.replicate_pg.register("dp_replicate")

    def maybe_set_all_reduce_hook(self, model_parts: list[torch.nn.Module]) -> None:
        @torch.compiler.disable(
            reason="TorchFT collective completion must stay outside compiled autograd"
        )
        def all_reduce_hook(output: torch.Tensor) -> None:
            if self.replicate_pg.size() <= 1:
                return
            work = dist.all_reduce(
                output, group=self.replicate_pg, op=dist.ReduceOp.AVG, async_op=True
            )
            self.process_group.wait_for_completion(work)

        num_fsdp_modules = _install_all_reduce_hooks(model_parts, all_reduce_hook)
        if num_fsdp_modules == 0:
            raise ValueError("NPU TorchFT requires FSDP-sharded model parts")

    @property
    def loss_sync_pg(self) -> "ManagedProcessGroup | None":
        # Synchronous quorum still syncs losses; None is for semi-sync, which is rejected.
        return self.replicate_pg
