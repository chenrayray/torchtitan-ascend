# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.

"""Independent hyper-connections without Sinkhorn combination weights."""

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from torchtitan.models.base.module import Module


class Hy4HyperConnection(Module):
    """Reduce and expand independent hidden streams in FP32."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        dim: int
        hc_mult: int
        hc_magnitude: float
        hc_eps: float
        norm_eps: float
        param_init: dict | None = None

    def __init__(self, config: Config):
        super().__init__()
        self.hc_mult = config.hc_mult
        self.hc_eps = config.hc_eps
        self.norm_eps = config.norm_eps
        self.hc_post_magnitude = config.hc_magnitude
        self.fn = nn.Parameter(
            torch.empty(2 * config.hc_mult, config.hc_mult * config.dim)
        )
        self.base = nn.Parameter(torch.empty(2 * config.hc_mult))
        self.scale = nn.Parameter(torch.empty(2))

    def _apply(self, fn, recurse=True):
        preserved = [parameter.data for parameter in (self.fn, self.base, self.scale)]
        super()._apply(fn, recurse=recurse)
        for parameter, data in zip(
            (self.fn, self.base, self.scale), preserved, strict=True
        ):
            if data.device.type != "meta":
                parameter.data = data.to(
                    device=parameter.data.device, dtype=torch.float32
                )
        return self

    def _init_self_parameters(self):
        super()._init_self_parameters()
        for parameter in (self.fn, self.base, self.scale):
            parameter.data = parameter.data.float()

    def forward(
        self, hidden_streams: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dtype = hidden_streams.dtype
        flat = hidden_streams.flatten(-2).float()
        inverse_rms = torch.rsqrt(flat.square().mean(-1, keepdim=True) + self.norm_eps)
        mixes = F.linear(flat, self.fn.float()) * inverse_rms
        pre_base, post_base = self.base.float().split(self.hc_mult, dim=-1)
        pre_scale, post_scale = self.scale.float().unbind(0)
        pre_logits, post_logits = mixes.split(self.hc_mult, dim=-1)
        pre = torch.sigmoid(pre_logits * pre_scale + pre_base) + self.hc_eps
        post = (
            self.hc_post_magnitude * torch.sigmoid(post_logits * post_scale + post_base)
            + self.hc_eps
        )
        reduced = torch.sum(pre.unsqueeze(-1) * hidden_streams.float(), dim=-2)
        return post, reduced.to(dtype)


class Hy4HyperHead(Module):
    """Collapse the final independent hidden streams before the output norm."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        dim: int
        hc_mult: int
        hc_eps: float
        norm_eps: float
        param_init: dict | None = None

    def __init__(self, config: Config):
        super().__init__()
        self.hc_mult = config.hc_mult
        self.eps = config.hc_eps
        self.norm_eps = config.norm_eps
        self.hc_fn = nn.Parameter(
            torch.empty(config.hc_mult, config.hc_mult * config.dim)
        )
        self.hc_base = nn.Parameter(torch.empty(config.hc_mult))
        self.hc_scale = nn.Parameter(torch.empty(1))

    def _apply(self, fn, recurse=True):
        preserved = [
            parameter.data for parameter in (self.hc_fn, self.hc_base, self.hc_scale)
        ]
        super()._apply(fn, recurse=recurse)
        for parameter, data in zip(
            (self.hc_fn, self.hc_base, self.hc_scale), preserved, strict=True
        ):
            if data.device.type != "meta":
                parameter.data = data.to(
                    device=parameter.data.device, dtype=torch.float32
                )
        return self

    def _init_self_parameters(self):
        super()._init_self_parameters()
        for parameter in (self.hc_fn, self.hc_base, self.hc_scale):
            parameter.data = parameter.data.float()

    def forward(self, hidden_streams: torch.Tensor) -> torch.Tensor:
        dtype = hidden_streams.dtype
        flat = hidden_streams.flatten(-2).float()
        inverse_rms = torch.rsqrt(flat.square().mean(-1, keepdim=True) + self.norm_eps)
        mixes = F.linear(flat, self.hc_fn.float()) * inverse_rms
        pre = (
            torch.sigmoid(mixes * self.hc_scale.float() + self.hc_base.float())
            + self.eps
        )
        return torch.sum(pre.unsqueeze(-1) * hidden_streams.float(), dim=-2).to(dtype)


__all__ = ["Hy4HyperConnection", "Hy4HyperHead"]
