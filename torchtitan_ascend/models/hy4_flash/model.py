# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# TorchTitan portions retain BSD-3-Clause (see LICENSE).

"""Hy4 Flash text decoder with independent hyper-connection streams."""

from dataclasses import dataclass
from typing import cast

import spmd_types as spmd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_remat as remat

from torchtitan.models.base.module import Module, ModuleDict
from torchtitan.models.common import Embedding, Linear, RMSNorm
from torchtitan.models.common.attention import AttentionMetadataMap
from torchtitan.models.common.decoder import Decoder, TransformerBlock
from torchtitan.models.common.flops import (
    get_nparams_and_active_nparams,
    quadratic_attention_flops_per_token,
)
from torchtitan.models.common.moe import MoE

from .attention import Hy4Attention, Hy4BaseMaskCache, Hy4EagerInnerAttention
from .engram import Hy4EngramLayer
from .ihc import Hy4HyperConnection, Hy4HyperHead
from .state_dict_adapter import Hy4StateDictAdapter


def build_ngram_tokens(
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    *,
    max_ngram_size: int,
    pad_id: int,
) -> torch.Tensor:
    """Build token history without crossing packed document boundaries."""
    shifted = [input_ids]
    for offset in range(1, max_ngram_size):
        previous = F.pad(input_ids, (offset, 0), value=pad_id)[: input_ids.shape[0]]
        shifted.append(torch.where(positions < offset, pad_id, previous))
    return torch.stack(shifted, dim=-1)


class Hy4TransformerBlock(TransformerBlock):
    """Decoder block with Engram, iHC, gated MLA, and dense or latent-MoE FFN."""

    @dataclass(kw_only=True, slots=True)
    class Config(TransformerBlock.Config):
        attention: Hy4Attention.Config
        feed_forward: Module.Config
        attention_norm: Module.Config
        ffn_norm: Module.Config
        attn_hc: Hy4HyperConnection.Config
        ffn_hc: Hy4HyperConnection.Config
        post_mlp_layernorm: Module.Config
        engram_layer: Hy4EngramLayer.Config | None = None

    def __init__(self, config: Config):
        super().__init__()
        self.attention = config.attention.build()
        self.feed_forward = config.feed_forward.build()
        self.attention_norm = config.attention_norm.build()
        self.ffn_norm = config.ffn_norm.build()
        self.attn_hc = config.attn_hc.build()
        self.ffn_hc = config.ffn_hc.build()
        self.post_mlp_layernorm = config.post_mlp_layernorm.build()
        self.engram_layer = (
            config.engram_layer.build() if config.engram_layer is not None else None
        )

    def forward(
        self,
        x: torch.Tensor,
        attention_metadata=None,
        positions: torch.Tensor | None = None,
        *,
        ngram_tokens: torch.Tensor | None = None,
        engram_mask: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
        base_masks: Hy4BaseMaskCache | None = None,
        aux_loss_denominator: torch.Tensor | None = None,
    ) -> torch.Tensor:
        dtype = x.dtype
        if self.engram_layer is not None:
            if ngram_tokens is None or engram_mask is None:
                raise ValueError("Engram layers require ngram_tokens and engram_mask")
            x = x + self.engram_layer(x, ngram_tokens, engram_mask)

        residual = x
        post, x = self.attn_hc(x)
        inner = self.attention.inner_attention.inner_attention
        base_mask = (
            base_masks.get(inner.sliding_window)
            if base_masks is not None and isinstance(inner, Hy4EagerInnerAttention)
            else None
        )
        x = self.attention(
            self.attention_norm(x),
            attention_metadata,
            positions,
            padding_mask=padding_mask,
            base_mask=base_mask,
        )
        x = (
            post.float().unsqueeze(-1) * x.float().unsqueeze(-2) + residual.float()
        ).to(dtype)

        residual = x
        post, x = self.ffn_hc(x)
        x = self.ffn_norm(x)
        if isinstance(self.feed_forward, MoE):
            x = self.feed_forward(
                x,
                padding_mask_T=padding_mask,
                aux_loss_denominator=aux_loss_denominator,
            )
        else:
            x = self.feed_forward(x)
            remat.recompute_needs_tensor(x)
        x = self.post_mlp_layernorm(x)
        return (
            post.float().unsqueeze(-1) * x.float().unsqueeze(-2) + residual.float()
        ).to(dtype)


class Hy4Model(Decoder):
    """Text-only Hy4 Flash model using packed ``[tokens, features]`` activations."""

    tok_embeddings: Embedding
    layers: ModuleDict[Hy4TransformerBlock]
    norm: RMSNorm | None
    lm_head: Linear | None
    _skip_lm_head: bool

    state_dict_adapter_cls = Hy4StateDictAdapter
    supports_pipeline_parallel = False

    @dataclass(kw_only=True, slots=True)
    class Config(Decoder.Config):
        max_context_length: int
        dim: int
        vocab_size: int
        lm_head: Module.Config
        tok_embeddings: Module.Config
        norm: Module.Config
        layers: list
        enable_weight_tying: bool = False
        hc_mult: int
        n_layers: int
        norm_eps: float
        hc_head: Hy4HyperHead.Config
        engram_max_ngram_size: int
        engram_pad_id: int

        def get_nparams_and_flops(
            self, model: nn.Module, seq_len: int
        ) -> tuple[int, int]:
            hy4_model = cast(Hy4Model, model)
            nparams, active_nparams = get_nparams_and_active_nparams(hy4_model)
            attention_flops = 0
            for layer in self.layers:
                attention = layer.attention
                inner = attention.inner_attention.inner_attention
                attention_flops += quadratic_attention_flops_per_token(
                    num_heads=attention.n_heads,
                    qk_head_dim=(
                        attention.qk_nope_head_dim + attention.qk_rope_head_dim
                    ),
                    v_head_dim=attention.v_head_dim,
                    seq_len=seq_len,
                    sliding_window_size=inner.sliding_window,
                )
            return nparams, 6 * active_nparams + attention_flops

    @classmethod
    def _register_optimizer_hooks(
        cls, optimizers, model_parts, parallelism_context
    ) -> None:
        from torchtitan.models.common.aux_loss import register_aux_loss_zero_hook
        from torchtitan.models.common.moe import register_moe_load_balancing_hook

        register_moe_load_balancing_hook(optimizers, model_parts, parallelism_context)
        register_aux_loss_zero_hook(optimizers, model_parts, parallelism_context)

    def __init__(self, config: Config):
        from torchtitan.distributed.spmd_types import spmd_mesh_size

        if spmd_mesh_size("tp") > 1:
            raise NotImplementedError(
                "Hy4 Flash tensor parallelism is not yet supported"
            )
        if spmd_mesh_size("cp") > 1:
            raise NotImplementedError("Hy4 Flash context parallelism is not supported")
        super().__init__(config)
        self.hc_mult = config.hc_mult
        self.hc_head = config.hc_head.build()
        self.engram_max_ngram_size = config.engram_max_ngram_size
        self.engram_pad_id = config.engram_pad_id

    def forward(
        self,
        tokens: torch.Tensor,
        positions: torch.Tensor | None = None,
        attention_metadata: AttentionMetadataMap | None = None,
        *,
        padding_mask: torch.Tensor | None = None,
        aux_loss_denominators: torch.Tensor | None = None,
    ):
        if tokens.ndim != 1:
            raise ValueError("tokens must have shape [T]")

        if positions is None:
            positions = torch.arange(tokens.shape[0], device=tokens.device)

        input_ids = tokens.detach().long()
        hidden = self.tok_embeddings(tokens)
        hidden = hidden.unsqueeze(1).expand(-1, self.hc_mult, -1).contiguous()
        ngram_tokens = build_ngram_tokens(
            input_ids,
            positions,
            max_ngram_size=self.engram_max_ngram_size,
            pad_id=self.engram_pad_id,
        )
        engram_mask = input_ids != self.engram_pad_id

        with spmd.no_typecheck():
            aux_loss_denominator = (
                None if aux_loss_denominators is None else aux_loss_denominators[0]
            )
        base_masks = Hy4BaseMaskCache(positions, padding_mask)
        for layer in self.layers.values():
            layer_attention_metadata = (
                None
                if attention_metadata is None
                else attention_metadata.get(type(layer.attention.inner_attention))
            )
            hidden = layer(
                hidden,
                layer_attention_metadata,
                positions,
                ngram_tokens=ngram_tokens,
                engram_mask=engram_mask,
                padding_mask=padding_mask,
                base_masks=base_masks,
                aux_loss_denominator=aux_loss_denominator,
            )

        hidden = self.hc_head(hidden)
        hidden = self.norm(hidden) if self.norm is not None else hidden
        if not self._skip_lm_head and self.lm_head is not None:
            hidden = self.lm_head(hidden)
        return hidden


__all__ = ["Hy4Model", "Hy4TransformerBlock", "build_ngram_tokens"]
