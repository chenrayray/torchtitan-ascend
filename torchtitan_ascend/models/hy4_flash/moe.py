# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# TorchTitan portions retain BSD-3-Clause (see LICENSE).

"""Latent-width MoE reusing upstream routed experts with a clamped SwiGLU."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import cast

import torch
import torch.nn.functional as F
import torch_remat as remat

from torchtitan.models.common import ClampedSwiGLU, Linear, RMSNorm
from torchtitan.models.common.feed_forward import DenseFeedForward
from torchtitan.models.common.moe import MoE, RoutedExperts, TokenChoiceTopKRouter


class Hy4ClampedSwiGLU(ClampedSwiGLU):
    """Clamped SwiGLU without the upstream class's additional SiLU term."""

    limit: float

    @dataclass(kw_only=True, slots=True)
    class Config(ClampedSwiGLU.Config):
        pass

    def _activation_fn(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        gate = gate.clamp(max=self.limit)
        up = up.clamp(min=-self.limit, max=self.limit)
        return F.silu(gate) * up


class Hy4LatentMoE(MoE):
    """Route in full width, execute routed experts in latent width, then normalize."""

    routed_experts: RoutedExperts
    router: TokenChoiceTopKRouter
    shared_experts: DenseFeedForward | None
    expert_bias_E: torch.Tensor | None  # noqa: N815
    remat_region_name: Callable[[str], str]
    _maybe_shard_routed_branch_inputs_across_tp: Callable[
        ..., tuple[torch.Tensor, torch.Tensor | None]
    ]
    _maybe_zero_fill_routed_output_to_tp_partial: Callable[[torch.Tensor], torch.Tensor]
    _maybe_all_reduce_moe_output_across_tp: Callable[[torch.Tensor], torch.Tensor]

    @dataclass(kw_only=True, slots=True)
    class Config(MoE.Config):
        num_experts: int
        router: TokenChoiceTopKRouter.Config
        routed_experts: RoutedExperts.Config
        shared_experts: DenseFeedForward.Config | None
        load_balance_coeff: float | None
        freeze_expert_bias: bool
        pre_expert_proj: Linear.Config
        post_expert_proj: Linear.Config
        combine_output_norm: RMSNorm.Config
        sharding_config: dict | None = None

    def __init__(self, config: Config):
        super().__init__(config)
        self.pre_expert_proj = config.pre_expert_proj.build()
        self.post_expert_proj = config.post_expert_proj.build()
        self.combine_output_norm = config.combine_output_norm.build()

    def _apply(self, fn, recurse=True):
        expert_bias = self.expert_bias_E
        preserved = expert_bias.data if expert_bias is not None else None
        super()._apply(fn, recurse=recurse)
        expert_bias = self.expert_bias_E
        if (
            expert_bias is not None
            and preserved is not None
            and preserved.device.type != "meta"
        ):
            expert_bias.data = preserved.to(
                device=expert_bias.data.device, dtype=torch.float32
            )
        return self

    def forward(
        self,
        x_TD: torch.Tensor,
        *,
        padding_mask_T: torch.Tensor | None = None,
        aux_loss_denominator: torch.Tensor | None = None,
        **router_kwargs,
    ) -> torch.Tensor:
        routed_x, routed_padding = self._maybe_shard_routed_branch_inputs_across_tp(
            x_TD, padding_mask_T
        )
        topk_scores, topk_expert_ids, routing_map = self.router(
            routed_x,
            self.expert_bias_E,
            padding_mask_T=routed_padding,
            aux_loss_denominator=aux_loss_denominator,
            **router_kwargs,
        )
        num_local_tokens = routing_map.sum(dim=0)
        routed_input = self.pre_expert_proj(routed_x)
        remat.recompute_needs_tensor(routed_input)
        routed_output = cast(Callable[..., torch.Tensor], self.routed_experts)(
            routed_input,
            topk_scores,
            topk_expert_ids,
            num_local_tokens,
            padding_mask_T=routed_padding,
        )
        routed_output = self._maybe_zero_fill_routed_output_to_tp_partial(routed_output)
        output = self.post_expert_proj(routed_output)
        if self.shared_experts is not None:
            shared = self.shared_experts(x_TD)
            output = remat.region(
                torch.add,
                self.remat_region_name("shared_add"),
                recompute=False,
            )(output, shared)
        output = self._maybe_all_reduce_moe_output_across_tp(output)
        remat.recompute_needs_tensor(output)
        return self.combine_output_norm(output)


__all__ = [
    "Hy4ClampedSwiGLU",
    "Hy4LatentMoE",
]
