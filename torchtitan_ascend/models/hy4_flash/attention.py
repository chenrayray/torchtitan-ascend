# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# TorchTitan portions retain BSD-3-Clause (see LICENSE).

"""Gated MLA with eager sliding-window and compressed-index attention."""

from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_remat as remat

from torchtitan.models.base.module import Module
from torchtitan.models.common import ComplexRoPE, Linear, RMSNorm
from torchtitan.models.common.attention import InnerAttention, MLAAttention
from torchtitan.models.common.linear import maybe_gather_tp_input
from torchtitan.models.deepseek_v3.attention import DeepSeekMLAAttention


def _document_slices(positions: torch.Tensor) -> list[tuple[int, int]]:
    """Return packed document boundaries from non-decreasing positions per document."""
    if positions.numel() == 0:
        return []
    values = positions.detach().cpu().tolist()
    starts = [0]
    starts.extend(
        index for index in range(1, len(values)) if values[index] <= values[index - 1]
    )
    return [
        (start, starts[index + 1] if index + 1 < len(starts) else len(values))
        for index, start in enumerate(starts)
    ]


def _base_attention_mask(
    positions: torch.Tensor,
    *,
    sliding_window: int | None,
    padding_mask: torch.Tensor | None,
) -> torch.Tensor:
    """Build a boolean causal mask without crossing packed document boundaries."""
    num_tokens = positions.shape[0]
    allowed = torch.zeros(
        num_tokens, num_tokens, dtype=torch.bool, device=positions.device
    )
    for start, end in _document_slices(positions):
        local_positions = positions[start:end]
        causal = local_positions[:, None] >= local_positions[None, :]
        if sliding_window is not None:
            causal &= (
                local_positions[:, None] - local_positions[None, :]
            ) < sliding_window
        allowed[start:end, start:end] = causal
    if padding_mask is not None:
        allowed &= ~padding_mask[None, :]
    return allowed


class Hy4CompressedIndexer(Module):
    """Select complete compressed key groups and always recall the current group."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        dim: int
        q_lora_rank: int
        index_n_heads: int
        index_head_dim: int
        index_topk: int
        index_kpool: int
        qk_rope_head_dim: int
        query_projection: Linear.Config
        head_weight_projection: Linear.Config
        token_key_projection: Linear.Config
        token_key_norm: RMSNorm.Config
        key_value_projection: Linear.Config
        key_gate_projection: Linear.Config
        key_norm: RMSNorm.Config
        rope: ComplexRoPE.Config
        param_init: dict | None = None

    def __init__(self, config: Config):
        super().__init__()
        self.n_heads = config.index_n_heads
        self.head_dim = config.index_head_dim
        self.index_topk = config.index_topk
        self.index_kpool = config.index_kpool
        self.group_topk = config.index_topk // config.index_kpool
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.query_projection = config.query_projection.build()
        self.head_weight_projection = config.head_weight_projection.build()
        self.token_key_projection = config.token_key_projection.build()
        self.token_key_norm = config.token_key_norm.build()
        self.key_value_projection = config.key_value_projection.build()
        self.key_gate_projection = config.key_gate_projection.build()
        self.key_norm = config.key_norm.build()
        self.intra_group_ape = nn.Parameter(
            torch.empty(config.index_kpool, config.index_head_dim)
        )
        self.rope = config.rope.build()

    def _apply(self, fn, recurse=True):
        parameters = (
            self.key_value_projection.weight,
            self.key_gate_projection.weight,
            self.intra_group_ape,
        )
        preserved = [parameter.data for parameter in parameters]
        super()._apply(fn, recurse=recurse)
        parameters = (
            self.key_value_projection.weight,
            self.key_gate_projection.weight,
            self.intra_group_ape,
        )
        for parameter, data in zip(parameters, preserved, strict=True):
            if data.device.type != "meta":
                parameter.data = data.to(
                    device=parameter.data.device, dtype=torch.float32
                )
        return self

    def _init_self_parameters(self):
        super()._init_self_parameters()
        for parameter in (
            self.key_value_projection.weight,
            self.key_gate_projection.weight,
            self.intra_group_ape,
        ):
            parameter.data = parameter.data.float()

    def pool_groups(self, token_keys: torch.Tensor) -> torch.Tensor:
        num_groups = token_keys.shape[0] // self.index_kpool
        grouped = token_keys[: num_groups * self.index_kpool].reshape(
            num_groups, self.index_kpool, self.head_dim
        )
        grouped = grouped.to(self.key_value_projection.weight.dtype)
        values = self.key_value_projection(grouped)
        gate_logits = self.key_gate_projection(grouped)
        remat.recompute_needs_tensor(values, gate_logits)
        gates = gate_logits + self.intra_group_ape
        pooled = (values * gates.softmax(dim=1)).sum(dim=1)
        return self.key_norm(pooled).to(token_keys.dtype)

    def select_tokens(
        self,
        hidden_states: torch.Tensor,
        q_resid: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        """Return a boolean ``[query, key]`` recall mask for the packed sequence."""
        token_keys = self.token_key_projection(hidden_states)
        remat.recompute_needs_tensor(token_keys)
        token_keys = self.token_key_norm(token_keys)
        length = positions.shape[0]
        if length <= self.index_topk:
            return torch.ones(length, length, dtype=torch.bool, device=positions.device)

        group_keys = self.pool_groups(token_keys)
        num_groups = group_keys.shape[0]
        query_group = torch.arange(length, device=positions.device) // self.index_kpool
        group_positions = positions[: num_groups * self.index_kpool : self.index_kpool]

        query = self.query_projection(q_resid)
        remat.recompute_needs_tensor(query)
        query = query.view(length, self.n_heads, self.head_dim)
        nope_dim = self.head_dim - self.qk_rope_head_dim
        query_pass, query_rope = query.split([nope_dim, self.qk_rope_head_dim], dim=-1)
        query_rope = self.rope(query_rope, None, positions)
        query = torch.cat((query_pass, query_rope), dim=-1)

        key_pass, key_rope = group_keys.unsqueeze(1).split(
            [nope_dim, self.qk_rope_head_dim], dim=-1
        )
        key_rope = self.rope(key_rope, None, group_positions)
        keys = torch.cat((key_pass, key_rope), dim=-1).squeeze(1)

        head_weights = self.head_weight_projection(hidden_states)
        remat.recompute_needs_tensor(head_weights)
        head_weights = head_weights.float() * (
            self.n_heads**-0.5 * self.head_dim**-0.5
        )
        scores = F.relu(torch.matmul(query.float(), keys.float().transpose(0, 1)))
        logits = torch.matmul(head_weights.unsqueeze(-2), scores).squeeze(-2)
        group_ids = torch.arange(num_groups, device=logits.device)
        logits = logits.masked_fill(
            group_ids[None, :] >= query_group[:, None], float("-inf")
        )
        complete_topk = min(self.group_topk - 1, num_groups)
        recalled_groups = torch.cat(
            (
                logits.topk(complete_topk, dim=-1).indices,
                query_group.unsqueeze(-1),
            ),
            dim=-1,
        )
        offsets = torch.arange(self.index_kpool, device=logits.device)
        recalled = (
            (recalled_groups.unsqueeze(-1) * self.index_kpool + offsets)
            .flatten(-2)
            .clamp(max=length - 1)
        )
        selected = torch.zeros(length, length, dtype=torch.bool, device=logits.device)
        selected.scatter_(-1, recalled, True)
        return selected


class Hy4BaseMaskCache:
    """Build and memoize indexed/SWA base attention masks once per packed batch."""

    def __init__(
        self, positions: torch.Tensor, padding_mask: torch.Tensor | None
    ) -> None:
        self.positions = positions
        self.padding_mask = padding_mask
        self.masks: dict[int | None, torch.Tensor] = {}

    def get(self, sliding_window: int | None) -> torch.Tensor:
        if sliding_window not in self.masks:
            self.masks[sliding_window] = _base_attention_mask(
                self.positions,
                sliding_window=sliding_window,
                padding_mask=self.padding_mask,
            )
        return self.masks[sliding_window]


class Hy4EagerInnerAttention(InnerAttention):
    """Eager attention with learned sinks and optional compressed-index recall."""

    @dataclass(kw_only=True, slots=True)
    class Config(InnerAttention.Config):
        sliding_window: int | None = None

    def forward(
        self,
        q_THK: torch.Tensor,
        k_THK: torch.Tensor,
        v_THV: torch.Tensor,
        *,
        attention_metadata=None,
        scale: float,
        positions: torch.Tensor,
        padding_mask: torch.Tensor | None,
        selection_mask: torch.Tensor | None,
        sinks: torch.Tensor,
        base_mask: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        del attention_metadata, kwargs
        if base_mask is None:
            base_mask = _base_attention_mask(
                positions,
                sliding_window=self.sliding_window,
                padding_mask=padding_mask,
            )
        allowed = base_mask if selection_mask is None else base_mask & selection_mask
        attention_mask = torch.zeros(
            allowed.shape, dtype=q_THK.dtype, device=q_THK.device
        ).masked_fill(~allowed, torch.finfo(q_THK.dtype).min)

        query = q_THK.transpose(0, 1)
        key = k_THK.transpose(0, 1)
        value = v_THV.transpose(0, 1)
        attn_weights = torch.matmul(query, key.transpose(-1, -2)) * scale
        attn_weights = attn_weights + attention_mask.unsqueeze(0)
        sink_logits = sinks.reshape(-1, 1, 1).expand(query.shape[0], query.shape[1], -1)
        attn_weights = torch.cat((attn_weights, sink_logits), dim=-1)
        attn_weights = attn_weights - attn_weights.max(dim=-1, keepdim=True).values
        probs = F.softmax(attn_weights, dim=-1, dtype=attn_weights.dtype)
        probs = probs[..., :-1].to(value.dtype)
        output = torch.matmul(probs, value)
        return output.transpose(0, 1).contiguous()

    def __init__(self, config: Config):
        super().__init__()
        self.sliding_window = config.sliding_window


class Hy4Attention(DeepSeekMLAAttention):
    """DeepSeek MLA projections plus Hy4 gates, sinks, and output norm."""

    n_heads: int
    qk_head_dim: int
    kv_lora_rank: int
    qk_rope_head_dim: int
    wq_a: Linear
    wq_b: Linear
    wkv_a: Linear
    wo: Linear
    q_norm: RMSNorm
    kv_norm: RMSNorm
    inner_attention: MLAAttention
    softmax_scale: float
    _apply_rope_to_q_and_k_pe: Callable[..., tuple[torch.Tensor, torch.Tensor]]

    @dataclass(kw_only=True, slots=True)
    class Config(DeepSeekMLAAttention.Config):
        dim: int
        n_heads: int
        wq_a: Linear.Config | None
        wq_b: Linear.Config | None
        wkv_a: Linear.Config
        wo: Linear.Config
        q_lora_rank: int
        kv_lora_rank: int
        q_norm: RMSNorm.Config
        kv_norm: RMSNorm.Config
        qk_nope_head_dim: int
        qk_rope_head_dim: int
        v_head_dim: int
        rope: ComplexRoPE.Config
        inner_attention: MLAAttention.Config
        gate_proj: Linear.Config
        post_proj_norm: RMSNorm.Config
        learnable_sink_init: float
        compressed_indexer: Hy4CompressedIndexer.Config | None = None
        param_init: dict | None = None

    def __init__(self, config: Config):
        super().__init__(config)
        self.gate_projection_size = config.v_head_dim
        self.gate_proj = config.gate_proj.build()
        self.post_proj_norm = config.post_proj_norm.build()
        self.sinks = nn.Parameter(
            torch.full((config.n_heads,), config.learnable_sink_init)
        )
        self.compressed_indexer = (
            config.compressed_indexer.build()
            if config.compressed_indexer is not None
            else None
        )

    def _apply(self, fn, recurse=True):
        preserved = self.sinks.data
        super()._apply(fn, recurse=recurse)
        if preserved.device.type != "meta":
            self.sinks.data = preserved.to(
                device=self.sinks.data.device, dtype=torch.float32
            )
        return self

    def _init_self_parameters(self):
        super()._init_self_parameters()
        self.sinks.data = self.sinks.data.float()

    def forward(
        self,
        x: torch.Tensor,
        attention_metadata=None,
        positions: torch.Tensor | None = None,
        *,
        padding_mask: torch.Tensor | None = None,
        base_mask: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        del kwargs
        x = maybe_gather_tp_input(self, x)
        num_tokens = x.shape[0]
        if positions is None:
            positions = torch.arange(num_tokens, device=x.device)

        gate_states = self.gate_proj(x).view(
            num_tokens,
            self.n_heads,
            self.gate_projection_size,
        )
        q_resid = self.wq_a(x)
        remat.recompute_needs_tensor(q_resid)
        q_resid = self.q_norm(q_resid)
        q = self.wq_b(q_resid).view(
            num_tokens,
            -1,
            self.qk_head_dim,
        )
        kv = self.wkv_a(x)
        kv, k_pe = torch.split(
            kv,
            [
                self.kv_lora_rank,
                self.qk_rope_head_dim,
            ],
            dim=-1,
        )
        remat.recompute_needs_tensor(q, kv, k_pe)
        q, k_pe = self._apply_rope_to_q_and_k_pe(q, k_pe, positions)
        kv_c_normed = self.kv_norm(kv)
        k_shared = k_pe.squeeze(1)

        selection_mask = (
            self.compressed_indexer.select_tokens(x, q_resid, positions)
            if self.compressed_indexer is not None
            else None
        )
        output = self.inner_attention(
            q,
            kv_c_normed,
            k_shared,
            attention_metadata=attention_metadata,
            scale=self.softmax_scale,
            positions=positions,
            padding_mask=padding_mask,
            selection_mask=selection_mask,
            sinks=self.sinks,
            base_mask=base_mask,
        )
        remat.recompute_needs_tensor(output, gate_states)
        output = output * torch.sigmoid(gate_states)
        output = output.contiguous().view(num_tokens, -1)
        output = self.wo(output)
        remat.recompute_needs_tensor(output)
        return self.post_proj_norm(output)


__all__ = [
    "Hy4Attention",
    "Hy4BaseMaskCache",
    "Hy4CompressedIndexer",
    "Hy4EagerInnerAttention",
]
