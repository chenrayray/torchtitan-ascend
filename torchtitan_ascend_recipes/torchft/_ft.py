# SPDX-License-Identifier: BSD-3-Clause
"""Shared assembly for the NPU TorchFT model recipes."""

import os
from collections.abc import Callable
from dataclasses import replace
from typing import Any, TYPE_CHECKING

from torchtitan.config import derive
from torchtitan.config.parallelism import ParallelismConfig

if TYPE_CHECKING:
    from torchtitan_ascend.experiments.torchft.trainer import NPUFaultTolerantTrainer

# FT_* environment variables override these topology defaults at launch.
# See torchtitan_ascend/experiments/torchft/README.md.
GROUP_SIZE = 2
# Planned maximum when a scale-out third replica joins; every replica must agree on it.
SCALE_OUT_GROUP_SIZE = 3
NPUS_PER_REPLICA = 2


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    if value is None:
        return default
    try:
        return int(value)
    except ValueError as error:
        raise ValueError(f"{name}={value!r} must be an integer") from error


def ft_config(
    base_factory: Callable[..., Any],
    replica_id: int,
    *,
    parallelism: ParallelismConfig | None = None,
    group_size: int | None = None,
    min_replica_size: int | None = None,
) -> "NPUFaultTolerantTrainer.Config":
    """Wrap a model recipe factory into the NPU TorchFT trainer config (FT_* env vars override).

    The shard degree is fixed on one ParallelismConfig before the factory builds
    the base config, and that same instance reaches the trainer. Pass
    ``parallelism`` to keep a model's non-shard topology, e.g. Qwen3's sequence
    parallelism.
    """
    from torchtitan.experiments.torchft.optimizer import TorchFTOptim

    # torch_npu-dependent imports stay local so non-FT runs never load them.
    from torchtitan_ascend.experiments.torchft.manager import NPUTorchFTManager
    from torchtitan_ascend.experiments.torchft.optimizer import (
        NPUTorchFTOptimizersContainer,
    )
    from torchtitan_ascend.experiments.torchft.trainer import (
        ft_checkpointer,
        NPUFaultTolerantTrainer,
    )

    group_size = _env_int(
        "FT_GROUP_SIZE", GROUP_SIZE if group_size is None else group_size
    )
    min_replica_size = _env_int(
        "FT_MIN_REPLICA_SIZE",
        group_size if min_replica_size is None else min_replica_size,
    )
    npus_per_replica = _env_int("FT_NPUS_PER_REPLICA", NPUS_PER_REPLICA)

    if parallelism is None:
        parallelism = ParallelismConfig()
    parallelism = replace(parallelism, data_parallel_shard_degree=npus_per_replica)
    base = base_factory(parallelism=parallelism)
    return derive(
        base,
        NPUFaultTolerantTrainer.Config,
        # The model recipes disable checkpointing; NPU TorchFT requires its own
        # per-replica checkpoints, so state the FT default instead of copying None.
        checkpointer=ft_checkpointer(),
        optim=derive(
            base.optim,
            TorchFTOptim.Config,
            optimizer=derive(
                base.optim.optimizer,
                NPUTorchFTOptimizersContainer.Config,
            ),
        ),
        fault_tolerance=NPUTorchFTManager.Config(
            replica_id=replica_id,
            group_size=group_size,
            min_replica_size=min_replica_size,
        ),
        training=replace(base.training, disable_accelerator_graphs=True),
    )
