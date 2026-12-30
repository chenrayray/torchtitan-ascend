# SPDX-License-Identifier: BSD-3-Clause
"""Shared pure-PyTorch normalization modules."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import nn
from torchtitan.models.base.module import Module

__all__ = ["AddRMSNorm"]


class AddRMSNorm(Module):
    """Residual addition followed by RMSNorm, returning ``(normalized, summed)``."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        normalized_shape: int
        eps: float = 1e-6
        param_init: dict[str, Callable[..., Any]] | None = field(
            default_factory=lambda: {"weight": nn.init.ones_}
        )

    __call__: Callable[..., tuple[torch.Tensor, torch.Tensor]]

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.normalized_shape = config.normalized_shape
        self.eps = config.eps
        self.weight = nn.Parameter(torch.ones(config.normalized_shape))

    def reset_parameters(self) -> None:
        nn.init.ones_(self.weight)

    def forward(
        self,
        input: torch.Tensor,
        residual: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        summed_fp32 = input.float() + residual.float()
        rstd = torch.rsqrt(summed_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        normalized = (summed_fp32 * rstd * self.weight.float()).to(input.dtype)
        return normalized, summed_fp32.to(input.dtype)
