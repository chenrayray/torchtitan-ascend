# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""LongCat-2.5 frozen sparse LSA indexer and rotary helper.

Shape suffix legend:
  L = document length, D = hidden size, H = indexer heads, P = rotary dim,
  K = selected top-k keys.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial

import torch
import torch.nn.functional as F
from torch import nn
from torchtitan.models.base.module import Module
from torchtitan.models.common.linear import Linear
from torchtitan.models.common.linear.hi_mid_lo_linear import HiMidLoLinear
from torchtitan.models.common.nn_modules import RMSNorm

_INDEXER_CHUNK_SIZE = 256
# Finite sentinels avoid leaving +/-inf in freed NPU allocator blocks, which
# can poison unzeroed npu_sparse_flash_attention workspace memory on CANN 9.2.
_INDEXER_FIXED_SCORE = 1e15
_INDEXER_MASKED_SCORE = -1e15
_INDEXER_INVALID_THRESHOLD = -5e14


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate adjacent pairs and store real/imaginary halves separately."""
    left, right = x.float()[..., ::2], x.float()[..., 1::2]
    cos_f, sin_f = cos.float(), sin.float()
    return torch.cat(
        (left * cos_f - right * sin_f, right * cos_f + left * sin_f), dim=-1
    ).to(x.dtype)


class LSAIndexer(Module):
    """Frozen causal key selector with sink and local-window priority."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        """Indexer projection dimensions and sparse top-k window."""

        hidden_size: int = 8192
        q_lora_rank: int = 1536
        qk_rope_head_dim: int = 64
        index_n_heads: int = 32
        index_head_dim: int = 128
        index_topk: int = 2048
        index_init_tokens: int = 16
        index_local_tokens: int = 1024
        attention_chunk_size: int = 2048
        k_norm: RMSNorm.Config | None = None

        def __post_init__(self) -> None:
            if (
                self.index_topk < 1
                or self.index_init_tokens + self.index_local_tokens > self.index_topk
            ):
                raise ValueError(
                    "index_init_tokens + index_local_tokens must fit in index_topk."
                )
            if self.k_norm is None:
                self.k_norm = RMSNorm.Config(
                    normalized_shape=self.index_head_dim,
                    eps=1e-6,
                    elementwise_affine=True,
                    param_init={"weight": nn.init.ones_},
                )
            else:
                self.k_norm = replace(
                    self.k_norm,
                    normalized_shape=self.index_head_dim,
                    eps=1e-6,
                    elementwise_affine=True,
                )

    __call__: Callable[..., torch.Tensor]

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.head_count = config.index_n_heads
        self.head_dim = config.index_head_dim
        self.rope_dim = config.qk_rope_head_dim
        self.topk = config.index_topk
        self.init_tokens = config.index_init_tokens
        self.local_tokens = config.index_local_tokens
        self.chunk_size = max(1, min(config.attention_chunk_size, _INDEXER_CHUNK_SIZE))
        self.scale = self.head_dim**-0.5

        linear_init = {"weight": partial(nn.init.normal_, std=0.02)}
        self.wq_b = Linear.Config(
            in_features=config.q_lora_rank,
            out_features=self.head_count * self.head_dim,
            bias=False,
            param_init=dict(linear_init),
        ).build()
        self.wk = Linear.Config(
            in_features=config.hidden_size,
            out_features=self.head_dim,
            bias=False,
            param_init=dict(linear_init),
        ).build()
        k_norm_cfg = config.k_norm or RMSNorm.Config(
            normalized_shape=self.head_dim,
            eps=1e-6,
            elementwise_affine=True,
            param_init={"weight": nn.init.ones_},
        )
        self.k_norm = k_norm_cfg.build()
        self.weights_proj = HiMidLoLinear.Config(
            in_features=config.hidden_size,
            out_features=self.head_count,
            bias=False,
            param_init=dict(linear_init),
        ).build()
        for param in self.parameters():
            param.requires_grad = False

    def forward(
        self,
        hidden_TD: torch.Tensor,
        q_latent_TR: torch.Tensor,
        cos_T1P: torch.Tensor,
        sin_T1P: torch.Tensor,
        spans: list[tuple[int, int, bool]] | None = None,
    ) -> torch.Tensor:
        """Select per-token document-local key indices for packed documents.

        All inputs are device tensors flattened across batch and sequence length.
        Returns an int32 device tensor of shape ``[T, topk]`` padded with ``-1``.
        """
        with torch.no_grad():
            total_tokens = hidden_TD.shape[0]
            doc_spans = spans if spans is not None else [(0, total_tokens, False)]
            queries_THD = self.wq_b(q_latent_TR).view(
                total_tokens, self.head_count, self.head_dim
            )
            raw_keys_TD = self.wk(hidden_TD)
            assert self.k_norm.weight is not None
            keys_TD = F.rms_norm(
                raw_keys_TD.float(),
                (self.head_dim,),
                self.k_norm.weight.float(),
                self.k_norm.eps,
            ).to(raw_keys_TD.dtype)
            if self.rope_dim:
                q_rot, q_plain = queries_THD.split(
                    (self.rope_dim, self.head_dim - self.rope_dim), dim=-1
                )
                k_rot, k_plain = keys_TD.split(
                    (self.rope_dim, self.head_dim - self.rope_dim), dim=-1
                )
                queries_THD = torch.cat(
                    (apply_rope(q_rot, cos_T1P, sin_T1P), q_plain), dim=-1
                )
                keys_TD = torch.cat(
                    (
                        apply_rope(k_rot.unsqueeze(1), cos_T1P, sin_T1P).squeeze(1),
                        k_plain,
                    ),
                    dim=-1,
                )
            weights_TH = (
                self.weights_proj(hidden_TD).float()
                * (self.head_count**-0.5)
                * self.scale
            )
            selected_parts: list[torch.Tensor] = []
            for start, end, is_padding in doc_spans:
                tokens = end - start
                if is_padding:
                    selected_parts.append(
                        hidden_TD.new_full((tokens, self.topk), -1, dtype=torch.int32)
                    )
                    continue
                doc_q = queries_THD[start:end]
                doc_k = keys_TD[start:end]
                doc_w = weights_TH[start:end]
                positions_L = torch.arange(tokens, device=hidden_TD.device)
                selected = min(self.topk, tokens)
                for c_start in range(0, tokens, self.chunk_size):
                    c_end = min(c_start + self.chunk_size, tokens)
                    scores_CL = torch.einsum(
                        "chd,ld->chl", doc_q[c_start:c_end].float(), doc_k.float()
                    ).relu()
                    scores_CL = (scores_CL * doc_w[c_start:c_end, :, None]).sum(dim=1)
                    q_pos = positions_L[c_start:c_end, None]
                    k_pos = positions_L[None, :]
                    fixed = (k_pos <= q_pos) & (
                        (k_pos < self.init_tokens) | (k_pos > q_pos - self.local_tokens)
                    )
                    scores_CL = scores_CL.masked_fill(fixed, _INDEXER_FIXED_SCORE)
                    scores_CL = scores_CL.masked_fill(
                        k_pos > q_pos, _INDEXER_MASKED_SCORE
                    )
                    values_CK, indices_CK = scores_CL.topk(selected, dim=-1)
                    indices_CK = indices_CK.to(torch.int32).masked_fill(
                        values_CK < _INDEXER_INVALID_THRESHOLD, -1
                    )
                    if selected < self.topk:
                        indices_CK = F.pad(
                            indices_CK, (0, self.topk - selected), value=-1
                        )
                    selected_parts.append(indices_CK)
            return torch.cat(selected_parts, dim=0)


__all__ = ["LSAIndexer", "apply_rope"]
