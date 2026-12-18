# SPDX-License-Identifier: BSD-3-Clause
"""Install Turbo activation checkpointing and Op Replay on a model instance."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import TYPE_CHECKING

import torch
from torchtitan.distributed.activation_remat import ActivationRematConfig

if TYPE_CHECKING:
    from fsdp_turbo.memory.op_replay.op_replay import OpReplayScopeConfig
    from fsdp_turbo.memory.recompute.recompute import RecomputePlanConfig
    from fsdp_turbo.memory.swap.swap_core import SwapCache
    from torchtitan.models.base.module import Module


logger = logging.getLogger(__name__)

_COLLECTIVE_OP_NAMESPACES = frozenset(
    {"c10d", "c10d_functional", "_c10d_functional", "_c10d_functional_autograd"}
)


def _validate_scope_options(config: OpReplayScopeConfig) -> None:
    """Validate options not checked by Turbo's standalone scope dataclass."""
    from fsdp_turbo.memory.swap.quantizer import Fp8BlockwiseQuantizer, QUANTIZERS

    if not isinstance(config.save_rng, bool):
        raise ValueError("Op Replay save_rng must be a boolean")
    if config.quantizer is not None and (
        not isinstance(config.quantizer, str) or config.quantizer not in QUANTIZERS
    ):
        raise ValueError(f"Unknown Op Replay payload quantizer {config.quantizer!r}")
    if (
        not isinstance(config.fp8_block_size, int)
        or config.fp8_block_size not in Fp8BlockwiseQuantizer.SUPPORTED_BLOCK_SIZES
    ):
        raise ValueError("Op Replay fp8_block_size is unsupported")
    if (
        config.quantizer != Fp8BlockwiseQuantizer.name
        and config.fp8_block_size != Fp8BlockwiseQuantizer.DEFAULT_BLOCK_SIZE
    ):
        raise ValueError("fp8_block_size requires quantizer='fp8_blockwise'")


def _validate_replay_scopes(scope_configs: tuple[OpReplayScopeConfig, ...]) -> None:
    """Check scope options and supported operators before allocating the cache."""
    from fsdp_turbo.memory.op_replay.op_replay import OpReplayScope
    from fsdp_turbo.memory.swap.quantizer import Fp8BlockwiseQuantizer

    for config in scope_configs:
        _validate_scope_options(config)
        # Let Turbo resolve explicit and default whitelists before checking ops.
        for op in OpReplayScope.from_config(config).cache_ops:
            if not isinstance(op, torch._ops.OpOverload):
                raise ValueError(f"Expected a dispatcher overload, got {op!r}")
            if op.namespace in _COLLECTIVE_OP_NAMESPACES:
                raise ValueError(
                    f"Turbo Op Replay cannot cache collective operators: {op}"
                )
            schema = op._schema
            if schema.is_mutable:
                raise ValueError(
                    f"Turbo Op Replay cannot cache mutable operators: {op}"
                )
            if any(result.alias_info is not None for result in schema.returns):
                raise ValueError(
                    f"Turbo Op Replay cannot cache aliasing operators: {op}"
                )

    if any(config.quantizer == Fp8BlockwiseQuantizer.name for config in scope_configs):
        from fsdp_turbo.ops.quantize import fp8_payload_quant_supported

        if not fp8_payload_quant_supported():
            raise ValueError("fp8_blockwise is unsupported on the selected device")


class TurboOpReplayRematConfig(ActivationRematConfig):
    """Activate Turbo checkpointing and replay before TorchTitan shards the model."""

    def __init__(
        self,
        *,
        recompute_plan: RecomputePlanConfig,
        op_replay_scopes: tuple[OpReplayScopeConfig, ...],
        get_replay_cache: Callable[[], SwapCache],
    ) -> None:
        super().__init__(save_regions=[])
        self._recompute_plan = recompute_plan
        self._op_replay_scopes = op_replay_scopes
        self._get_replay_cache = get_replay_cache

    def apply(
        self,
        model: Module,
        *,
        saved_tensors_hooks: Callable[..., object] | None = None,
    ) -> None:
        if saved_tensors_hooks is not None:
            raise ValueError(
                "Turbo Op Replay does not use torch_remat saved-tensor hooks"
            )

        from fsdp_turbo.memory.recompute.recompute import recompute_modules

        context_fn = None
        if self._op_replay_scopes:
            from fsdp_turbo.memory.op_replay.op_replay import build_op_replay_context_fn

            _validate_replay_scopes(self._op_replay_scopes)
            context_fn = build_op_replay_context_fn(
                model,
                list(self._op_replay_scopes),
                use_reentrant=False,
                op_cache=self._get_replay_cache(),
            )

        logger.info("Turbo checkpoint plan: %s", self._recompute_plan)
        logger.info("Turbo Op Replay scopes: %s", self._op_replay_scopes)
        recompute_modules(
            model,
            self._recompute_plan,
            context_fn_factory=lambda _module: context_fn,
            reject_nested=context_fn is not None,
        )
