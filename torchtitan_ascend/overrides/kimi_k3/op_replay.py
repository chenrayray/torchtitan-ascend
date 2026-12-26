# SPDX-License-Identifier: BSD-3-Clause
"""Full text-block rematerialization with a per-checkpoint FSDPTurbo replay session."""

from __future__ import annotations

from dataclasses import dataclass
from functools import wraps
from typing import cast, TYPE_CHECKING

import torch
import torch_remat as remat
from torchtitan.distributed.activation_remat import (
    DefaultActivationRematConfig,
    FullActivationRematConfig,
)


if TYPE_CHECKING:
    from fsdp_turbo.memory.op_replay.op_replay import OpReplayScopeConfig
    from fsdp_turbo.memory.swap.swap_manager import SwapPlanConfig


def _checkpoint_with_replay(
    forward, name, make_context, *, determinism_check="default", hooks=None
):
    @wraps(forward)
    def checkpointed(*args, **kwargs):
        if not torch.is_grad_enabled():
            return forward(*args, **kwargs)
        # Each invocation owns a FIFO, including multiple microbatches in flight.
        record, replay = make_context()

        def run(*inputs, **kw):
            mode = replay if remat.is_recomputing() else record
            with mode:
                return forward(*inputs, **kw)

        checkpoint = remat.checkpoint(
            region_name=name,
            determinism_check=determinism_check,
            preserve_rng_state=False,
            saved_tensors_hooks=hooks,
        )
        return checkpoint(run)(*args, **kwargs)

    return checkpointed


@dataclass(kw_only=True, slots=True)
class KimiOpReplayConfig(FullActivationRematConfig):
    swap_plan: SwapPlanConfig
    op_replay_scopes: tuple[OpReplayScopeConfig, ...]
    num_offload_layers: int | None = None

    def __post_init__(self):
        super(KimiOpReplayConfig, self).__post_init__()
        if self.swap_plan.capacity_mb < 0:
            raise ValueError("Activation offload requires a nonnegative swap capacity")
        if not 0.0 <= self.swap_plan.keep_rate <= 1.0:
            raise ValueError("keep_rate must be in [0, 1]")
        if self.swap_plan.eviction_policy not in ("fifo", "belady", "size_order"):
            raise ValueError(
                f"Unknown swap eviction_policy: {self.swap_plan.eviction_policy}"
            )

    def apply(self, model, *, saved_tensors_hooks=None):
        from torchtitan.models.kimi_k3.model import KimiK3Model

        if not isinstance(model, KimiK3Model):
            # K3 calls apply() separately for its vision encoder.
            return DefaultActivationRematConfig().apply(
                model, saved_tensors_hooks=saved_tensors_hooks
            )
        layers = list(model.layers.named_children())
        count = (
            len(layers) if self.num_offload_layers is None else self.num_offload_layers
        )
        if not 0 < count <= len(layers):
            raise ValueError(f"num_offload_layers must be in [1, {len(layers)}]")

        from fsdp_turbo.memory.op_replay.op_replay import build_op_replay_context_fn
        from fsdp_turbo.memory.swap.swap_manager import SwapManager

        manager = SwapManager(self.swap_plan)
        cache = manager.get_cache("op_replay")
        make_context = build_op_replay_context_fn(
            model, list(self.op_replay_scopes), use_reentrant=False, op_cache=cache
        )
        model.op_replay_manager = manager
        remat_config = cast(FullActivationRematConfig, self)
        for ordinal, (layer_id, block) in enumerate(layers):
            block.configure_remat_regions(
                remat_config.save_regions, remat_config.recompute_regions
            )
            name = f"layers.{layer_id}"
            hooks = saved_tensors_hooks(block, name) if saved_tensors_hooks else None
            if ordinal >= count:
                block.forward = remat.checkpoint(
                    region_name=name,
                    determinism_check=remat_config.determinism_check,
                    preserve_rng_state=False,
                    saved_tensors_hooks=hooks,
                )(block.forward)
                continue
            block.forward = _checkpoint_with_replay(
                block.forward,
                name,
                make_context,
                determinism_check=remat_config.determinism_check,
                hooks=hooks,
            )
