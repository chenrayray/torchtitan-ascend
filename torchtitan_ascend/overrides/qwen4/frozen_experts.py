# SPDX-License-Identifier: BSD-3-Clause

"""Group routed BF16 expert matmuls while preserving Qwen4's router."""

from dataclasses import dataclass
from types import MethodType

import torch
from torchtitan.config import derive, override

from torchtitan_ascend.device import require_device
from torchtitan_ascend.models.qwen4.model import Qwen4TextModel
from torchtitan_ascend.overrides.common.linear.grouped_linear import (
    _AscendGroupedMatmul,
)


def frozen_experts_forward(experts, hidden, expert_indices, routing_weights):
    if hidden.dtype != torch.bfloat16 or hidden.device.type != "npu":
        raise ValueError("Qwen4 grouped experts require BF16 Ascend input")
    assignments = expert_indices.flatten()
    order = torch.argsort(assignments.float(), stable=True)
    token_indices = torch.div(order, expert_indices.size(-1), rounding_mode="floor")
    offsets = torch.bincount(
        assignments.to(torch.int64), minlength=experts.num_experts
    ).cumsum(0)
    rows = hidden.index_select(0, token_indices)
    projection = _AscendGroupedMatmul.apply(rows, experts.gate_up_proj, offsets)
    gate, value = projection.chunk(2, dim=-1)
    expert_out = _AscendGroupedMatmul.apply(
        experts.act_fn(gate) * value, experts.down_proj, offsets
    )
    routing = routing_weights.flatten().index_select(0, order).unsqueeze(-1)
    return torch.zeros_like(hidden).index_add(
        0, token_indices, (expert_out * routing).to(hidden.dtype)
    )


class AscendQwen4FrozenExperts(Qwen4TextModel):
    @dataclass(kw_only=True, slots=True)
    class Config(Qwen4TextModel.Config):
        pass

    def __init__(self, config):
        require_device("Ascend950", feature="Qwen4 frozen grouped experts")
        super().__init__(config)
        for layer in self.model.language_model.layers:
            experts = layer.mlp.experts
            experts.forward = MethodType(frozen_experts_forward, experts)


@override(
    target=Qwen4TextModel.Config,
    exact=True,
    description="Ascend grouped matmul for the frozen Qwen4 expert weights",
)
def npu_qwen4_frozen_experts(
    config: Qwen4TextModel.Config,
) -> AscendQwen4FrozenExperts.Config:
    return derive(config, AscendQwen4FrozenExperts.Config)
