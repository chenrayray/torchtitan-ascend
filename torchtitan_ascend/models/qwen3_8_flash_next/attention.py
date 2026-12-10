# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Projection, rotary embedding and indexer loss for Flash-Next."""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, TYPE_CHECKING

import torch
import torch.nn.functional as F
import torch_remat as remat

from torchtitan.models.common import Linear
from torchtitan.models.common.aux_loss import AuxLoss
from torchtitan.models.qwen3_5.rope import MRoPE as Qwen35MRoPE

# T = packed tokens, H = heads, F = rotary channels,
# C = projection channels, Q = queries, B = selected blocks.


class SplitLinear(Linear):
    """Keep projection and gate parameters separate, with grouped output order."""

    @dataclass(kw_only=True, slots=True)
    class Config(Linear.Config):
        projection: Linear.Config
        gates: Linear.Config
        num_groups: int
        param_init: dict[str, Callable] | None = field(default_factory=dict)
        if TYPE_CHECKING:
            bias: bool
            num_linears: int
            in_features: int
            out_features: int

        def __post_init__(self) -> None:
            if any(
                linear.bias or linear.num_linears != 1
                for linear in (self, self.projection, self.gates)
            ):
                raise ValueError("SplitLinear requires one bias-free projection")
            if self.num_groups < 1 or any(
                linear.out_features % self.num_groups
                for linear in (self.projection, self.gates)
            ):
                raise ValueError("SplitLinear projections must contain whole groups")
            if any(
                linear.in_features != self.in_features
                for linear in (self.projection, self.gates)
            ) or self.out_features != (
                self.projection.out_features + self.gates.out_features
            ):
                raise ValueError("SplitLinear dimensions must match its projections")

    if TYPE_CHECKING:
        weight: Any

    def __init__(self, config: Config):
        super().__init__(config)
        del self.weight
        self.projection = config.projection.build()
        self.gates = config.gates.build()
        self.projection_channels_per_group = (
            config.projection.out_features // config.num_groups
        )
        # Split gates by their fixed per-group width, not by the projection's
        # local group count: under TP the SPMD checker reads a passed size as
        # global, and the local count differs from the global one.
        self.gate_channels_per_group = config.gates.out_features // config.num_groups

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        projection_THC = self.projection(input).unflatten(
            -1, (-1, self.projection_channels_per_group)
        )
        gates_THC = self.gates(input).unflatten(-1, (-1, self.gate_channels_per_group))
        remat.recompute_needs_tensor(projection_THC, gates_THC)
        return torch.cat((projection_THC, gates_THC), -1).flatten(-2)


class MRoPE(Qwen35MRoPE):
    """Reuse Qwen3.5's position selection with activation-dtype rotation."""

    @dataclass(kw_only=True, slots=True)
    class Config(Qwen35MRoPE.Config):
        pass

    @staticmethod
    def apply_rotary_emb(
        query: torch.Tensor,
        key: torch.Tensor | None,
        rope_cache: torch.Tensor,
        *,
        inverse: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if inverse:
            raise NotImplementedError("MRoPE does not support inverse rotation")
        rotary_dim = query.shape[-1]
        # NOTE: Preserve HF Flash-Next numerics by casting cos/sin to the
        # activation dtype before rotation. FP32 rotation followed by a final
        # cast changes BF16 rounding.
        cos_T1F = rope_cache[..., :rotary_dim].to(query.dtype)
        sin_T1F = rope_cache[..., rotary_dim:].to(query.dtype)

        def rotate(x_THF: torch.Tensor) -> torch.Tensor:
            first_THF, second_THF = x_THF.chunk(2, -1)
            return x_THF * cos_T1F + torch.cat((-second_THF, first_THF), -1) * sin_T1F

        query_THF = rotate(query)
        return query_THF if key is None else (query_THF, rotate(key))


class QSAIndexerLoss(AuxLoss):
    """KL loss on selected complete blocks from the report's sparse training stage."""

    @dataclass(kw_only=True, slots=True)
    class Config(AuxLoss.Config):
        pass

    @staticmethod
    def block_kl(scores_QB: torch.Tensor, teacher_QB: torch.Tensor) -> torch.Tensor:
        valid_QB = scores_QB.isfinite()
        log_probs_QB = F.log_softmax(
            scores_QB.masked_fill(~valid_QB, torch.finfo(torch.float32).min), -1
        )
        teacher_QB = teacher_QB.detach() * valid_QB
        teacher_QB = teacher_QB / teacher_QB.sum(-1, keepdim=True).clamp_min(1e-30)
        return (torch.xlogy(teacher_QB, teacher_QB) - teacher_QB * log_probs_QB).sum()
