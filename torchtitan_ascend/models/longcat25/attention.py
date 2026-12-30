# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""LongCat-2.5 YaRN RoPE and absorbed sparse MLA attention.

Shape suffix legend:
  B = batch size, L = sequence length, T = packed tokens (B * L),
  D = hidden size, H = attention heads, R = kv_lora_rank, P = rotary dim,
  K = selected top-k keys, N = qk_nope_head_dim, V = v_head_dim.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from functools import partial

import torch
import torch.nn.functional as F
from torch import nn
from torchtitan.models.base.module import Module
from torchtitan.models.common.linear import Linear
from torchtitan.models.common.nn_modules import RMSNorm

from .indexer import apply_rope, LSAIndexer


def _yarn_mscale(factor: float, magnitude: float) -> float:
    return 1.0 + 0.1 * magnitude * math.log(factor) if factor > 1.0 else 1.0


class _RotaryCoefficients:
    """Compute LongCat YaRN rotary cosine/sine tables for token positions."""

    def __init__(self, config: LongCatAttention.Config) -> None:
        self.dim = config.qk_rope_head_dim
        self.theta = config.rope_theta
        scaling = config.rope_scaling or {}
        self.factor = scaling.get("factor", 1.0)
        self.mscale_all_dim = _yarn_mscale(
            self.factor, scaling.get("mscale_all_dim", 0.0)
        )
        self.rotary_mscale = (
            _yarn_mscale(self.factor, scaling.get("mscale", 1.0)) / self.mscale_all_dim
        )
        self.extrapolation = scaling.get("extrapolation_factor", 1.0)
        self.attention_factor = scaling.get("attn_factor", 1.0)
        if self.factor != 1.0:
            context = scaling["original_max_position_embeddings"]
            beta_fast = scaling.get("beta_fast", 32.0)
            beta_slow = scaling.get("beta_slow", 1.0)
            self.low = max(0, math.floor(self._correction_index(context, beta_fast)))
            self.high = min(
                self.dim - 1, math.ceil(self._correction_index(context, beta_slow))
            )

    def _correction_index(self, context: float, rotations: float) -> float:
        return (
            self.dim
            * math.log(context / (2 * math.pi * rotations))
            / (2 * math.log(self.theta))
        )

    def __call__(
        self, position_ids: torch.Tensor, dtype: torch.dtype = torch.float32
    ) -> tuple[torch.Tensor, torch.Tensor]:
        channels = torch.arange(
            self.dim // 2, device=position_ids.device, dtype=torch.float32
        )
        powers = self.theta ** (2 * channels / self.dim)
        frequency = 1.0 / powers
        scale = self.rotary_mscale
        if self.factor != 1.0:
            width = self.high - self.low or 0.001
            extrapolation = (
                1.0 - ((channels - self.low) / width).clamp(0.0, 1.0)
            ) * self.extrapolation
            frequency = (
                1.0 / (self.factor * powers) * (1.0 - extrapolation)
                + frequency * extrapolation
            )
            scale *= self.attention_factor
        angles = position_ids.float().unsqueeze(-1) * frequency
        return (angles.cos() * scale).to(dtype), (angles.sin() * scale).to(dtype)


def document_spans(
    segment_ids_BL: torch.Tensor,
) -> tuple[tuple[tuple[int, int, bool], ...], ...]:
    """Return host ``(start, end, is_padding)`` spans per batch row.

    ``segment_ids_BL`` is a device tensor with non-negative document IDs and
    ``-1`` on padding tokens.
    """
    rows: list[tuple[tuple[int, int, bool], ...]] = []
    for segments_L in segment_ids_BL:
        length = segments_L.numel()
        if length == 0:
            rows.append(())
            continue
        changes = segments_L[1:].ne(segments_L[:-1]).nonzero(as_tuple=False).flatten()
        bounds = [0, *(changes + 1).tolist(), length]
        # Single host transfer for segment IDs at span starts.
        start_ids = segments_L[bounds[:-1]].tolist()
        rows.append(
            tuple(
                (start, end, seg_id < 0)
                for start, end, seg_id in zip(bounds[:-1], bounds[1:], start_ids)
            )
        )
    return tuple(rows)


class LongCatAttention(Module):
    """Multi-head latent attention with document-local sparse key selection."""

    @dataclass(kw_only=True, slots=True)
    class Config(LSAIndexer.Config):
        """MLA projection geometry, YaRN RoPE, and sparse-attention settings."""

        num_attention_heads: int = 64
        kv_lora_rank: int = 512
        qk_nope_head_dim: int = 128
        v_head_dim: int = 128
        mla_scale_q_lora: bool = True
        mla_scale_kv_lora: bool = True
        rms_norm_eps: float = 1e-5
        max_position_embeddings: int = 524288
        rope_theta: float = 1e6
        rope_scaling: dict = field(
            default_factory=lambda: {
                "original_max_position_embeddings": 8192,
                "rope_type": "deepseek_yarn",
                "factor": 120,
                "beta_fast": 32,
                "beta_slow": 1,
                "mscale": 1,
                "mscale_all_dim": 1,
            }
        )
        has_indexer: bool = True
        q_a_layernorm: RMSNorm.Config | None = None
        kv_a_layernorm: RMSNorm.Config | None = None

        def __post_init__(self) -> None:
            LSAIndexer.Config.__post_init__(self)
            norm_init = {"weight": nn.init.ones_}
            if self.q_a_layernorm is None:
                self.q_a_layernorm = RMSNorm.Config(
                    normalized_shape=self.q_lora_rank,
                    eps=self.rms_norm_eps,
                    param_init=dict(norm_init),
                )
            else:
                self.q_a_layernorm = replace(
                    self.q_a_layernorm,
                    normalized_shape=self.q_lora_rank,
                    eps=self.rms_norm_eps,
                )
            if self.kv_a_layernorm is None:
                self.kv_a_layernorm = RMSNorm.Config(
                    normalized_shape=self.kv_lora_rank,
                    eps=self.rms_norm_eps,
                    param_init=dict(norm_init),
                )
            else:
                self.kv_a_layernorm = replace(
                    self.kv_a_layernorm,
                    normalized_shape=self.kv_lora_rank,
                    eps=self.rms_norm_eps,
                )

    __call__: Callable[..., tuple[torch.Tensor, torch.Tensor]]

    def __init__(self, config: Config, *, has_indexer: bool | None = None) -> None:
        super().__init__()
        use_indexer = config.has_indexer if has_indexer is None else has_indexer
        self.head_count = config.num_attention_heads
        self.qk_nope_dim = config.qk_nope_head_dim
        self.qk_rope_dim = config.qk_rope_head_dim
        self.qk_dim = self.qk_nope_dim + self.qk_rope_dim
        self.value_dim = config.v_head_dim
        self.kv_rank = config.kv_lora_rank
        self.topk = config.index_topk
        self.rotary = _RotaryCoefficients(config)
        self.scale = self.qk_dim**-0.5 * self.rotary.mscale_all_dim**2
        self.q_scale = (
            math.sqrt(config.hidden_size / config.q_lora_rank)
            if config.mla_scale_q_lora
            else 1.0
        )
        self.kv_scale = (
            math.sqrt(config.hidden_size / config.kv_lora_rank)
            if config.mla_scale_kv_lora
            else 1.0
        )

        linear_init = {"weight": partial(nn.init.normal_, std=0.02)}
        self.q_a_proj = Linear.Config(
            in_features=config.hidden_size,
            out_features=config.q_lora_rank,
            bias=False,
            param_init=dict(linear_init),
        ).build()
        q_norm_cfg = config.q_a_layernorm or RMSNorm.Config(
            normalized_shape=config.q_lora_rank,
            eps=config.rms_norm_eps,
            param_init={"weight": nn.init.ones_},
        )
        self.q_a_layernorm = q_norm_cfg.build()
        self.q_b_proj = Linear.Config(
            in_features=config.q_lora_rank,
            out_features=self.head_count * self.qk_dim,
            bias=False,
            param_init=dict(linear_init),
        ).build()
        self.kv_a_proj_with_mqa = Linear.Config(
            in_features=config.hidden_size,
            out_features=self.kv_rank + self.qk_rope_dim,
            bias=False,
            param_init=dict(linear_init),
        ).build()
        kv_norm_cfg = config.kv_a_layernorm or RMSNorm.Config(
            normalized_shape=self.kv_rank,
            eps=config.rms_norm_eps,
            param_init={"weight": nn.init.ones_},
        )
        self.kv_a_layernorm = kv_norm_cfg.build()
        self.kv_b_proj = Linear.Config(
            in_features=self.kv_rank,
            out_features=self.head_count * (self.qk_nope_dim + self.value_dim),
            bias=False,
            param_init=dict(linear_init),
        ).build()
        self.o_proj = Linear.Config(
            in_features=self.head_count * self.value_dim,
            out_features=config.hidden_size,
            bias=False,
            param_init=dict(linear_init),
        ).build()
        self.indexer = LSAIndexer(config) if use_indexer else None

    def _kv_a_proj(self, x_TD: torch.Tensor) -> torch.Tensor:
        return self.kv_a_proj_with_mqa(x_TD)

    def _attend(
        self,
        absorbed_THR: torch.Tensor,
        kv_T1R: torch.Tensor,
        query_rope_THP: torch.Tensor,
        key_rope_T1P: torch.Tensor,
        indices_TK: torch.Tensor,
        cu_ends_D: torch.Tensor,
    ) -> torch.Tensor:
        """Pure-PyTorch absorbed sparse MLA fallback over packed documents."""
        total_tokens = absorbed_THR.size(0)
        starts_D = F.pad(cu_ends_D[:-1], (1, 0), value=0)
        lengths_D = cu_ends_D - starts_D
        doc_starts_T = torch.repeat_interleave(starts_D, lengths_D)
        valid_TK = indices_TK >= 0
        global_idx_TK = (doc_starts_T[:, None] + indices_TK.clamp_min(0)).clamp(
            0, total_tokens - 1
        )
        kv_TR = kv_T1R.squeeze(1)
        k_rope_TP = key_rope_T1P.squeeze(1)
        gathered_kv_TKR = kv_TR[global_idx_TK]
        gathered_rope_TKP = k_rope_TP[global_idx_TK]
        scores_THK = (
            torch.einsum("thr,tkr->thk", absorbed_THR.float(), gathered_kv_TKR.float())
            + torch.einsum(
                "thp,tkp->thk", query_rope_THP.float(), gathered_rope_TKP.float()
            )
        ) * self.scale
        scores_THK = scores_THK.masked_fill(~valid_TK[:, None, :], -torch.inf)
        empty_T = ~valid_TK.any(dim=-1)
        weights_THK = torch.softmax(
            scores_THK.masked_fill(empty_T[:, None, None], 0.0), dim=-1
        ).masked_fill(empty_T[:, None, None], 0.0)
        return torch.einsum("thk,tkr->thr", weights_THK, gathered_kv_TKR.float()).to(
            absorbed_THR.dtype
        )

    def forward(
        self,
        hidden_BLD: torch.Tensor,
        position_ids_BL: torch.Tensor,
        documents: tuple[tuple[tuple[int, int, bool], ...], ...],
        indices_BLK: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute absorbed sparse MLA over packed documents.

        Args:
            hidden_BLD: Device activation tensor ``[B, L, D]``.
            position_ids_BL: Device token positions ``[B, L]``.
            documents: Host nested tuples of ``(start, end, is_padding)`` spans
                per batch row, as returned by ``document_spans``.
            indices_BLK: Optional device int32 tensor ``[B, L, K]`` of
                document-local sparse key indices reused from a CLI source layer.

        Returns:
            Tuple of device output ``[B, L, D]`` and device int32 indices ``[B, L, K]``.
        """
        batch_size, seq_len, _ = hidden_BLD.shape
        total_tokens = batch_size * seq_len
        x_TD = hidden_BLD.reshape(total_tokens, -1)
        pos_T = position_ids_BL.reshape(total_tokens)
        cos_T1P, sin_T1P = (
            table.reshape(total_tokens, 1, -1)
            for table in self.rotary(pos_T, x_TD.dtype)
        )
        latent_TR = self.q_a_layernorm(self.q_a_proj(x_TD))
        kv_proj = self._kv_a_proj(x_TD)
        kv_TR, key_rope_TP = kv_proj.split((self.kv_rank, self.qk_rope_dim), dim=-1)
        kv_T1R = (self.kv_a_layernorm(kv_TR) * self.kv_scale).unsqueeze(1)
        key_rope_T1P = apply_rope(key_rope_TP.unsqueeze(1), cos_T1P, sin_T1P)

        flat_spans: list[tuple[int, int, bool]] = []
        cu_ends: list[int] = []
        for batch, spans in enumerate(documents):
            base = batch * seq_len
            for start, end, is_padding in spans:
                g_start, g_end = base + start, base + end
                flat_spans.append((g_start, g_end, is_padding))
                cu_ends.append(g_end)
        if indices_BLK is None:
            if self.indexer is None:
                raise ValueError("CLI consumer attention requires precomputed indices.")
            indices_TK = self.indexer(
                x_TD, latent_TR, cos_T1P, sin_T1P, spans=flat_spans
            )
            indices_BLK = indices_TK.view(batch_size, seq_len, self.topk)
        else:
            indices_TK = indices_BLK.reshape(total_tokens, self.topk)

        query_THD = self.q_b_proj(latent_TR * self.q_scale).view(
            total_tokens, self.head_count, self.qk_dim
        )
        plain_THN, rope_THP = query_THD.split(
            (self.qk_nope_dim, self.qk_rope_dim), dim=-1
        )
        weights = self.kv_b_proj.weight.unflatten(0, (self.head_count, -1))
        key_weight_HNR, value_weight_HVR = weights.split(
            (self.qk_nope_dim, self.value_dim), dim=1
        )
        absorbed_THR = torch.bmm(
            plain_THN.transpose(0, 1), key_weight_HNR.contiguous()
        ).transpose(0, 1)
        query_rope_THP = apply_rope(rope_THP, cos_T1P, sin_T1P)
        cu_ends_D = position_ids_BL.new_tensor(cu_ends, dtype=torch.int32)
        attended_THR = self._attend(
            absorbed_THR,
            kv_T1R,
            query_rope_THP,
            key_rope_T1P,
            indices_TK,
            cu_ends_D,
        )
        values_HTV = torch.bmm(
            attended_THR.transpose(0, 1), value_weight_HVR.transpose(1, 2).contiguous()
        )
        output_TD = self.o_proj(
            values_HTV.transpose(0, 1).contiguous().view(total_tokens, -1)
        )
        return output_TD.view_as(hidden_BLD), indices_BLK


__all__ = [
    "LSAIndexer",
    "LongCatAttention",
    "apply_rope",
    "document_spans",
]
