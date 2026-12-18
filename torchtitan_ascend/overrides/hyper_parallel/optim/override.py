# SPDX-License-Identifier: BSD-3-Clause
"""TorchTitan config override for HyperParallel optimizers."""

import logging
from collections.abc import Callable, Iterable
from typing import Literal

import torch
from torchtitan.components.optim import AdamW, DistMuon, OptimizersContainer
from torchtitan.config import derive, override
from torchtitan.distributed.flex_shard import BlockShard

from .adamw import HyperParallelAdamW
from .muon import HyperParallelMuon
from .swap_optimizer import (
    HyperParallelOptimizersContainer,
    HyperParallelSwapOptimizerConfig,
)

logger = logging.getLogger(__name__)


def _adapt_adamw_config(
    config: AdamW.Config,
    *,
    swap: HyperParallelSwapOptimizerConfig | None,
) -> HyperParallelAdamW.Config:
    """Map AdamW state semantics while replacing its foreach/fused backend."""
    if config.moment_dtype != "parameter":
        raise ValueError(
            "HyperParallelAdamW requires AdamW.Config moment_dtype='parameter'"
        )
    if config.fused is False:
        logger.warning(
            "AdamW.Config(fused=False) is ignored: HyperParallel AdamW always "
            "uses the fused implementation."
        )
    return derive(config, HyperParallelAdamW.Config, swap=swap)


def _dist_muon_reshape_fn(
    config: DistMuon.Config,
) -> Callable[[str, torch.Tensor], Iterable[torch.Tensor]] | None:
    """Translate DistMuon's BlockShard matrix views to HyperParallel views."""
    block_sharding_by_fqn: dict[str, BlockShard] = {}
    for fqn, layout in config.compute_sharding_by_fqn.items():
        if layout.compute_dtype not in (None, torch.bfloat16):
            raise ValueError(
                "HyperParallelMuon requires DistMuon ComputeLayout "
                f"compute_dtype=torch.bfloat16 or None; got {layout.compute_dtype} "
                f"for {fqn!r}"
            )
        block_shardings = {
            sharding
            for sharding in layout.shardings_by_mesh_axis.values()
            if type(sharding) is BlockShard
        }
        if not block_shardings:
            continue
        if len(block_shardings) != 1:
            raise ValueError(
                "HyperParallelMuon requires one consistent BlockShard layout "
                f"per parameter; got {block_shardings!r} for {fqn!r}"
            )
        block_sharding = block_shardings.pop()
        if block_sharding.dim != 0:
            raise ValueError(
                "HyperParallelMuon only adapts DistMuon BlockShard on dim 0; "
                f"got dim {block_sharding.dim} for {fqn!r}"
            )
        block_sharding_by_fqn[fqn] = block_sharding

    if not block_sharding_by_fqn:
        return None

    def reshape(param_fqn: str, ns_input: torch.Tensor) -> Iterable[torch.Tensor]:
        block_sharding = block_sharding_by_fqn.get(param_fqn)
        if block_sharding is None:
            return (ns_input,)
        if ns_input.ndim != 2:
            raise ValueError(
                "DistMuon BlockShard adaptation requires a 2D parameter; "
                f"got shape {tuple(ns_input.shape)} for {param_fqn!r}"
            )
        num_blocks = block_sharding.num_blocks(ns_input.shape[0])
        block_sizes = tuple(
            block_sharding.block_sizes[block_index % len(block_sharding.block_sizes)]
            for block_index in range(num_blocks)
        )
        return torch.split(ns_input, block_sizes, dim=0)

    return reshape


def _adapt_dist_muon_config(
    config: DistMuon.Config,
    *,
    momentum_mode: Literal["legacy", "vanilla"],
    overlap_shard_comm: bool,
    swap: HyperParallelSwapOptimizerConfig | None,
) -> HyperParallelMuon.Config:
    """Map the compatible DistMuon configuration to HyperParallel Muon."""
    if config.adjust_lr_fn != "match_rms_adamw":
        raise ValueError(
            "HyperParallelMuon can only replace DistMuon with "
            "adjust_lr_fn='match_rms_adamw'; "
            f"got {config.adjust_lr_fn!r}"
        )

    ns_variant = "custom" if config.ns_steps else "legacy"
    ns_coefficients = (
        (config.ns_coefficients,) * config.ns_steps if config.ns_steps else None
    )
    return derive(
        config,
        HyperParallelMuon.Config,
        matched_adamw_rms=0.2,
        momentum_mode=momentum_mode,
        ns_variant=ns_variant,
        ns_coefficients=ns_coefficients,
        ns_epsilon=config.eps,
        reshape_fn=_dist_muon_reshape_fn(config),
        overlap_shard_comm=overlap_shard_comm,
        swap=swap,
    )


@override(
    target=OptimizersContainer.Config,
    exact=True,
    description="HyperParallel Muon, AdamW, and optimizer container",
)
def hyper_parallel_optimizers_container(
    config: OptimizersContainer.Config,
    *,
    momentum_mode: Literal["legacy", "vanilla"] = "vanilla",
    overlap_shard_comm: bool = True,
    swap: HyperParallelSwapOptimizerConfig | None = None,
) -> HyperParallelOptimizersContainer.Config:
    """Replace TorchTitan optimizer configs and their owning container."""
    optimizers = []
    for optimizer in config.optimizers:
        if type(optimizer) is DistMuon.Config:
            optimizer = _adapt_dist_muon_config(
                optimizer,
                momentum_mode=momentum_mode,
                overlap_shard_comm=overlap_shard_comm,
                swap=swap,
            )
        elif type(optimizer) is AdamW.Config:
            optimizer = _adapt_adamw_config(optimizer, swap=swap)
        optimizers.append(optimizer)

    return derive(
        config,
        HyperParallelOptimizersContainer.Config,
        optimizers=optimizers,
    )
