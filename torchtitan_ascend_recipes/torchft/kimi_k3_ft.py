# SPDX-License-Identifier: BSD-3-Clause
"""Kimi K3 fault-tolerant recipes: TorchFT replicas on HCCL.

AdamW only: DistMuon's cross-rank plan validation is incompatible with torchft's healing load;
hang detection relies on the process-group watchdog, so the long ``train_timeout_seconds`` stays.
"""

from typing import TYPE_CHECKING

from torchtitan_ascend_recipes.models.kimi_k3 import kimi_k3_debugmodel_npu

from torchtitan_ascend_recipes.torchft._ft import (
    ft_config,
    GROUP_SIZE,
    SCALE_OUT_GROUP_SIZE,
)

if TYPE_CHECKING:
    from torchtitan_ascend.experiments.torchft.trainer import NPUFaultTolerantTrainer


def _adamw_only(config: "NPUFaultTolerantTrainer.Config") -> None:
    """Drop the DistMuon entry; the remaining AdamW (``pattern=".*"``) covers every parameter."""
    from torchtitan.components.optim import AdamW

    optimizers = config.optim.optimizer.optimizers
    adamw = [entry for entry in optimizers if isinstance(entry, AdamW.Config)]
    if len(adamw) != 1:
        raise ValueError(f"expected exactly one AdamW entry, found {len(adamw)}")
    config.optim.optimizer.optimizers = adamw


def kimi_k3_ft_replica_0() -> "NPUFaultTolerantTrainer.Config":
    config = ft_config(kimi_k3_debugmodel_npu, 0)
    _adamw_only(config)
    return config


def kimi_k3_ft_replica_1() -> "NPUFaultTolerantTrainer.Config":
    config = ft_config(kimi_k3_debugmodel_npu, 1)
    _adamw_only(config)
    return config


def kimi_k3_ft_replica_2() -> "NPUFaultTolerantTrainer.Config":
    """Join a three-replica group that can train with two active replicas.

    Set FT_GROUP_SIZE=3 for all replicas from the start.
    See torchtitan_ascend/experiments/torchft/README.md.
    """
    config = ft_config(
        kimi_k3_debugmodel_npu,
        2,
        group_size=SCALE_OUT_GROUP_SIZE,
        min_replica_size=GROUP_SIZE,
    )
    _adamw_only(config)
    return config
