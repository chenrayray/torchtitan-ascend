# SPDX-License-Identifier: BSD-3-Clause
"""Qwen3.5 fault-tolerant recipes: TorchFT replicas on HCCL wrapping ``qwen35_debugmodel_npu``."""

from typing import TYPE_CHECKING

from torchtitan_ascend_recipes.models.qwen3_5 import qwen35_debugmodel_npu

from torchtitan_ascend_recipes.torchft._ft import ft_config

if TYPE_CHECKING:
    from torchtitan_ascend.experiments.torchft.trainer import NPUFaultTolerantTrainer


def qwen35_ft_replica_0() -> "NPUFaultTolerantTrainer.Config":
    return ft_config(qwen35_debugmodel_npu, 0)


def qwen35_ft_replica_1() -> "NPUFaultTolerantTrainer.Config":
    return ft_config(qwen35_debugmodel_npu, 1)
