# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Explicit NPU TorchFT trainer configuration and normal training lifecycle."""

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any, TYPE_CHECKING

import torch

from torchft_ascend.extensions.manager import ManagerEx
from torchtitan.components.data.types import TrainingMicrobatch
from torchtitan.distributed import utils as dist_utils
from torchtitan.experiments.torchft.checkpoint import TorchFTCheckpointManager
from torchtitan.experiments.torchft.trainer import FaultTolerantTrainer
from torchtitan.models.common.aux_loss import collect_aux_loss_metrics

from torchtitan_ascend.experiments.torchft.manager import NPUTorchFTManager
from torchtitan_ascend.experiments.torchft.optimizer import (
    NPUTorchFTOptimizersContainer,
)
from torchtitan_ascend.experiments.torchft.step_recovery import StepRecovery


def ft_checkpointer() -> TorchFTCheckpointManager.Config:
    """Per-replica checkpoints for healing; the final save keeps the full training state."""
    return TorchFTCheckpointManager.Config(
        enable_ft_dataloader_checkpoints=True,
        last_save_model_only=False,
    )


class NPUFaultTolerantTrainer(FaultTolerantTrainer):
    """Fault-tolerant trainer wiring NPU device recovery into the training loop."""

    # Set by the Any-typed base constructor; redeclared for the type checker.
    engine: Any
    metrics_processor: Any
    gradient_accumulation_steps: int
    num_pp_microbatches: int

    @dataclass(kw_only=True, slots=True)
    class Config(FaultTolerantTrainer.Config):
        fault_tolerance: NPUTorchFTManager.Config = field(
            default_factory=NPUTorchFTManager.Config
        )
        checkpointer: TorchFTCheckpointManager.Config | None = field(
            default_factory=ft_checkpointer
        )
        """The final save must keep the full training state; a relaunched replica resumes from it."""

        reset_auxiliary_state: Callable[[], None] | None = None

        if TYPE_CHECKING:
            # Inherited from the Any-typed base config; redeclared for visibility only.
            parallelism: Any

    def __init__(self, config: Config) -> None:
        self._validate_supported_config(config)
        super().__init__(config)
        engine = self.engine
        ft_manager = engine.ft_manager
        if not isinstance(ft_manager, NPUTorchFTManager):
            raise TypeError("NPUFaultTolerantTrainer requires NPUTorchFTManager")
        manager = ft_manager.manager
        if not isinstance(manager, ManagerEx):
            raise TypeError("NPUFaultTolerantTrainer requires ManagerEx")
        if not isinstance(engine.optim.optimizers, NPUTorchFTOptimizersContainer):
            raise TypeError(
                "NPUFaultTolerantTrainer requires NPUTorchFTOptimizersContainer"
            )
        self._manager = manager
        self._resumed_step_adopted = False
        self.recovery = StepRecovery(
            ft_manager.process_group.recovery,
            manager=manager,
            model_parts=engine.model_parts,
            train_state=engine,
            lr_schedulers=engine.optim.lr_schedulers,
            max_consecutive_recoveries=config.fault_tolerance.max_consecutive_hccl_recoveries,
            reset_auxiliary_state=config.reset_auxiliary_state
            or self._reset_auxiliary_state,
        )

    @staticmethod
    def _validate_supported_config(config: Config) -> None:
        NPUTorchFTManager.validate_config(config.fault_tolerance)
        checkpointer = config.checkpointer
        if checkpointer is None or not checkpointer.enable_ft_dataloader_checkpoints:
            raise ValueError(
                "NPU TorchFT requires checkpointing with per-replica dataloader checkpoints"
            )

        parallelism = config.parallelism
        if parallelism.data_parallel_replicate_degree != 1:
            raise ValueError(
                "TorchFT manages elastic DP replicas; data_parallel_replicate_degree must be 1"
            )
        if parallelism.data_parallel_shard_degree <= 1:
            raise ValueError(
                "NPU TorchFT requires FSDP (data_parallel_shard_degree > 1)"
            )
        if (
            parallelism.tensor_parallel_degree != 1
            or parallelism.context_parallel_degree != 1
            or parallelism.pipeline_parallel_degree != 1
        ):
            raise ValueError(
                "NPU TorchFT supports FSDP only; TP, CP and PP are unsupported"
            )

    def _reset_auxiliary_state(self) -> None:
        """Default no-op; recipes inject model-specific resets via Config."""

    def train_step(self, data_iterator: Iterator[TrainingMicrobatch]):
        if not self._resumed_step_adopted:
            # Resume restores the engine's step counter but not the manager's quorum counter;
            # adopting it here keeps the lighthouse's equal-step sync consistent.
            self._resumed_step_adopted = True
            self._manager.adopt_resumed_step(self.engine.num_completed_steps)
        return self.recovery.run_step(self._train_step, data_iterator)

    def _train_step(self, data_iterator: Iterator[TrainingMicrobatch]) -> None:
        """Run one full training step, collecting metrics before the vote."""
        engine = self.engine
        current_step = engine.num_completed_steps + 1
        # Save the current step learning rate for logging
        lr = engine.optim.lr_schedulers.schedulers[0].get_last_lr()[0]
        should_log = self.metrics_processor.should_log(current_step)
        # Start a new metrics window after the last log or validation, so a
        # checkpoint or validation run at that step stays out of it;
        # should_log() initializes step_last_log on the first step, so keep
        # this check after it.
        if self.metrics_processor.step_last_log == engine.num_completed_steps:
            self.metrics_processor.reset()
        elif self.metrics_processor.step_last_log is not None and (
            self.metrics_processor.step_last_log > engine.num_completed_steps
        ):
            # Healing can rewind past the last logged step; rewind the marker or metrics.log() divides by zero.
            self.metrics_processor.step_last_log = engine.num_completed_steps
            self.metrics_processor.reset()

        # All groups form one optimizer step. Each microbatch group forms one
        # complete PP step, or one local forward/backward when PP is disabled.
        parallelism_context = engine.parallelism_context
        microbatch_groups: list[list[TrainingMicrobatch]] = []
        local_loss_token_counts: torch.Tensor | None = None
        local_routing_token_counts: torch.Tensor | None = None
        for _ in range(self.gradient_accumulation_steps):
            microbatch_group = []
            for _ in range(self.num_pp_microbatches):
                microbatch = next(data_iterator)
                if local_loss_token_counts is None:
                    local_loss_token_counts = torch.zeros_like(
                        microbatch.loss_token_counts
                    )
                    local_routing_token_counts = torch.zeros_like(
                        microbatch.routing_token_counts
                    )
                local_loss_token_counts.add_(microbatch.loss_token_counts)
                assert local_routing_token_counts is not None
                local_routing_token_counts.add_(microbatch.routing_token_counts)
                microbatch_group.append(microbatch)
            microbatch_groups.append(microbatch_group)

        assert local_loss_token_counts is not None
        assert local_routing_token_counts is not None
        local_main_loss_token_count = (
            local_loss_token_counts
            if local_loss_token_counts.ndim == 0
            else local_loss_token_counts[0]
        )
        num_loss_objectives = local_loss_token_counts.numel()
        # Keep token counts on device (no CPU sync); loss and routing counts share one all-reduce.
        global_token_counts = torch.cat(
            (
                local_loss_token_counts.reshape(-1),
                local_routing_token_counts.reshape(-1),
            ),
        ).to(engine.device)
        if parallelism_context.dp_enabled:
            global_token_counts = dist_utils.dist_sum_tensor(
                global_token_counts, parallelism_context.get_mesh("dp")
            )
        global_loss_token_counts = global_token_counts[:num_loss_objectives].reshape(
            local_loss_token_counts.shape
        )
        global_routing_token_counts = global_token_counts[num_loss_objectives:].reshape(
            local_routing_token_counts.shape
        )
        forward_backward_result = engine.forward_backward(
            microbatch_groups=microbatch_groups,
            global_loss_token_counts=global_loss_token_counts,
            global_routing_token_counts=global_routing_token_counts,
        )
        global_main_loss_token_count = (
            global_loss_token_counts
            if global_loss_token_counts.ndim == 0
            else global_loss_token_counts[0]
        )

        # log metrics
        if not should_log:
            engine.optim_step()
            return

        accumulated_loss = forward_backward_result.loss

        if parallelism_context.dp_cp_enabled:
            ft_pg = engine.ft_manager.loss_sync_pg
            assert (
                ft_pg is not None
            ), "Synchronous TorchFT requires a loss process group"
            loss_mesh = parallelism_context.get_optional_mesh("loss")

            # For global_avg_loss, we want the average loss across all ranks:
            # accumulated_loss = local_loss_sum / global_loss_token_counts
            # global_avg_loss = sum(local_loss_sum) / global_loss_token_counts
            #                 = sum(accumulated_loss)
            #
            # For global_max_loss, we want the max of local average losses across ranks:
            # local_avg_loss = local_loss_sum / local_loss_token_counts
            #                = (accumulated_loss * global_main_loss_token_count) / local_main_loss_token_count
            # global_max_loss = max(local_avg_loss)
            local_avg_loss = (
                accumulated_loss
                * global_main_loss_token_count
                / local_main_loss_token_count
            )
            global_avg_loss, global_max_loss, global_ntokens_seen = (
                dist_utils.dist_sum(accumulated_loss, loss_mesh, ft_pg),
                dist_utils.dist_max(local_avg_loss, loss_mesh, ft_pg),
                dist_utils.dist_sum(
                    torch.tensor(
                        engine.ntokens_seen,
                        dtype=torch.int64,
                        device=engine.device,
                    ),
                    loss_mesh,
                    ft_pg,
                ),
            )
            # Avoid artificial jumps in logged loss when replicas leave or rejoin.
            global_avg_loss /= ft_pg.size()
        else:
            global_avg_loss = global_max_loss = accumulated_loss.item()
            global_ntokens_seen = engine.ntokens_seen

        extra_metrics = {
            "n_tokens_seen": global_ntokens_seen,
            "lr": lr,
            **collect_aux_loss_metrics(engine.parallelism_context),
        }

        # No new cross-replica collective may be issued after a successful vote.
        grad_norm = engine.optim_step()
        self.metrics_processor.log(
            engine.num_completed_steps,
            global_avg_loss,
            global_max_loss,
            grad_norm.item(),
            extra_metrics=extra_metrics,
        )
