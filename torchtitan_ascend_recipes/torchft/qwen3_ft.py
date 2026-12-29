# SPDX-License-Identifier: BSD-3-Clause
"""Qwen3 fault-tolerant recipes: TorchFT replicas on HCCL, one factory per replica id
(``--config qwen3_ft_replica_<id>``); ids beyond the founding pair join a live quorum."""

from typing import TYPE_CHECKING

from torchtitan.config.parallelism import ParallelismConfig

from torchtitan_ascend_recipes.models.qwen3 import qwen3_debugmodel_npu

from torchtitan_ascend_recipes.torchft._ft import (
    ft_config,
    GROUP_SIZE,
    SCALE_OUT_GROUP_SIZE,
)

if TYPE_CHECKING:
    from torchtitan_ascend.experiments.torchft.trainer import NPUFaultTolerantTrainer


def _parallelism() -> ParallelismConfig:
    # The debugmodel's default topology enables sequence parallel; keep it
    # explicit here instead of depending on the model recipe's internal default.
    return ParallelismConfig(enable_sequence_parallel=True)


def qwen3_ft_replica_0() -> "NPUFaultTolerantTrainer.Config":
    return ft_config(qwen3_debugmodel_npu, 0, parallelism=_parallelism())


def qwen3_ft_replica_1() -> "NPUFaultTolerantTrainer.Config":
    return ft_config(qwen3_debugmodel_npu, 1, parallelism=_parallelism())


def qwen3_ft_replica_2() -> "NPUFaultTolerantTrainer.Config":
    """Join a three-replica group that can train with two active replicas.

    Set FT_GROUP_SIZE=3 for all replicas from the start.
    See torchtitan_ascend/experiments/torchft/README.md.
    """
    return ft_config(
        qwen3_debugmodel_npu,
        2,
        parallelism=_parallelism(),
        group_size=SCALE_OUT_GROUP_SIZE,
        min_replica_size=GROUP_SIZE,
    )
