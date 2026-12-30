# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""LongCat-2.5 MoE reusing upstream Router/RoutedExperts with identity experts.

Shape suffix legend:
  B = batch size, L = sequence length, T = tokens (B * L), D = hidden size,
  E = routed experts, K = top-k routes.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial

import torch
from torch import nn
from torchtitan.models.base.module import Module
from torchtitan.models.common.activation import Softmax, SwiGLU
from torchtitan.models.common.linear import GroupedLinear
from torchtitan.models.common.linear.hi_mid_lo_linear import HiMidLoLinear
from torchtitan.models.common.moe import RoutedExperts, TokenChoiceTopKRouter
from torchtitan.models.common.moe.token_dispatcher import AllToAllTokenDispatcher


class LongCatMoE(Module):
    """Route tokens to learned RoutedExperts and identity experts."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        hidden_size: int = 8192
        expert_ffn_hidden_size: int = 2048
        n_routed_experts: int = 768
        zero_expert_num: int = 128
        moe_topk: int = 12
        routed_scaling_factor: float = 9.0
        router: TokenChoiceTopKRouter.Config | None = None
        routed_experts: RoutedExperts.Config | None = None

        def __post_init__(self) -> None:
            if (
                self.n_routed_experts < 1
                or not 0 < self.moe_topk <= self.n_routed_experts + self.zero_expert_num
            ):
                raise ValueError(
                    "moe_topk must fit the routed and identity expert pool."
                )
            total_experts = self.n_routed_experts + self.zero_expert_num
            weight_init = {"weight": partial(nn.init.normal_, std=0.02)}
            if self.router is None:
                self.router = TokenChoiceTopKRouter.Config(
                    num_experts=total_experts,
                    gate=HiMidLoLinear.Config(
                        in_features=self.hidden_size,
                        out_features=total_experts,
                        bias=False,
                        param_init=dict(weight_init),
                    ),
                    score_func=Softmax.Config(),
                    top_k=self.moe_topk,
                    route_norm=False,
                    route_scale=self.routed_scaling_factor,
                )
            else:
                self.router = replace(
                    self.router,
                    num_experts=total_experts,
                    gate=replace(
                        self.router.gate,
                        in_features=self.hidden_size,
                        out_features=total_experts,
                    ),
                    top_k=self.moe_topk,
                    route_scale=self.routed_scaling_factor,
                )
            if self.routed_experts is None:
                self.routed_experts = RoutedExperts.Config(
                    w13=GroupedLinear.Config(
                        group_size=self.n_routed_experts,
                        in_features=self.hidden_size,
                        out_features=self.expert_ffn_hidden_size,
                        num_linears=2,
                        param_init=dict(weight_init),
                    ),
                    w2=GroupedLinear.Config(
                        group_size=self.n_routed_experts,
                        in_features=self.expert_ffn_hidden_size,
                        out_features=self.hidden_size,
                        num_linears=1,
                        param_init=dict(weight_init),
                    ),
                    activation_fn=SwiGLU.Config(),
                    token_dispatcher=AllToAllTokenDispatcher.Config(
                        num_experts=self.n_routed_experts,
                        top_k=self.moe_topk,
                    ),
                )
            else:
                self.routed_experts = replace(
                    self.routed_experts,
                    w13=replace(
                        self.routed_experts.w13,
                        group_size=self.n_routed_experts,
                        in_features=self.hidden_size,
                        out_features=self.expert_ffn_hidden_size,
                    ),
                    w2=replace(
                        self.routed_experts.w2,
                        group_size=self.n_routed_experts,
                        in_features=self.expert_ffn_hidden_size,
                        out_features=self.hidden_size,
                    ),
                    token_dispatcher=replace(
                        self.routed_experts.token_dispatcher,
                        num_experts=self.n_routed_experts,
                        top_k=self.moe_topk,
                    ),
                )

    router_bias: torch.Tensor
    register_buffer: Callable[..., None]
    __call__: Callable[..., torch.Tensor]

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.n_routed_experts = config.n_routed_experts
        total_experts = config.n_routed_experts + config.zero_expert_num
        assert config.router is not None and config.routed_experts is not None
        self.router = config.router.build()
        self.routed_experts = config.routed_experts.build()
        self.register_buffer("router_bias", torch.zeros(total_experts))

    def _init_self_buffers(self, *, buffer_device: torch.device | None = None) -> None:
        device = buffer_device or self.router_bias.device
        self.router_bias = torch.zeros(
            self.router_bias.shape, dtype=torch.float32, device=device
        )

    def forward(self, hidden_BLD: torch.Tensor) -> torch.Tensor:
        """Route tokens across learned experts and the identity expert branch."""
        flat_TD = hidden_BLD.flatten(0, 1)
        topk_scores_TK, topk_ids_TK, _ = self.router(flat_TD, self.router_bias)
        is_identity_TK = topk_ids_TK >= self.n_routed_experts
        weights_TK = topk_scores_TK.to(flat_TD.dtype)
        identity_T1 = (weights_TK * is_identity_TK).sum(-1, keepdim=True)
        routed_ids_TK = topk_ids_TK.masked_fill(is_identity_TK, 0)
        routed_weights_TK = weights_TK.masked_fill(is_identity_TK, 0)
        counts_E = torch.bincount(
            routed_ids_TK.flatten().long(), minlength=self.n_routed_experts
        )
        routed_out_TD = self.routed_experts(
            flat_TD, routed_weights_TK, routed_ids_TK, counts_E
        )
        return (routed_out_TD + flat_TD * identity_T1).view_as(hidden_BLD)


__all__ = ["LongCatMoE"]
