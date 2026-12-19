# SPDX-License-Identifier: BSD-3-Clause
"""Paged full attention for GQA and materialized MLA K/V."""

from dataclasses import dataclass
from typing import ClassVar

from torch.nn.functional import pad
from torchtitan.models.base.module import Module
from torchtitan.models.common.attention import (
    GQAttention,
    InnerAttention,
    LinearAttention,
    MLAAttention,
)
from torchtitan.rl.generator.vllm.attention import VLLMInnerAttention


class AscendPagedAttention(VLLMInnerAttention):
    """Use upstream paged attention with Ascend's equal-width K/V cache."""

    vllm_attn: Module
    vllm_attn_scale_buffer_names: ClassVar[tuple[str, ...]]
    head_dim: int

    @dataclass(kw_only=True, slots=True)
    class Config(InnerAttention.Config):
        num_heads: int
        num_kv_heads: int
        head_dim: int
        value_head_dim: int | None = None

    def __init__(self, config: Config) -> None:
        self.output_head_dim = config.value_head_dim or config.head_dim
        if self.output_head_dim > config.head_dim:
            raise ValueError("Paged attention requires value_head_dim <= head_dim")
        # Equal widths keep backend selection with the vLLM platform.
        super().__init__(
            VLLMInnerAttention.Config(
                hidden_size=config.num_heads * config.head_dim,
                num_heads=config.num_heads,
                num_kv_heads=config.num_kv_heads,
                head_dim=config.head_dim,
            )
        )
        # vLLM initializes these buffers. TorchStore transfers policy weights only.
        self.vllm_attn._sharding_config = None
        for name in self.vllm_attn_scale_buffer_names:
            self.vllm_attn.register_buffer(
                name, getattr(self.vllm_attn, name), persistent=False
            )

    def forward(
        self, q_THK, k_THK, v_THV, *, attention_metadata=None, scale=None, **kwargs
    ):
        # T = tokens, H = heads, K and V = query/key and value head widths.
        if self.output_head_dim < self.head_dim:
            v_THV = pad(v_THV, (0, self.head_dim - self.output_head_dim))
        output_THK = super().forward(
            q_THK.contiguous(),
            k_THK.contiguous(),
            v_THV.contiguous(),
            attention_metadata=attention_metadata,
            scale=scale,
            **kwargs,
        )
        return output_THK[..., : self.output_head_dim]


def configure_paged_attention(attn, *, layer_index):
    if isinstance(attn, LinearAttention.Config):
        from .kda import make_paged_kda_config

        attn.inner_attention = make_paged_kda_config(attn, layer_index=layer_index)
        return
    mla = isinstance(attn.inner_attention, MLAAttention.Config)
    if isinstance(attn, GQAttention.Config):
        num_kv_heads = attn.n_kv_heads or attn.n_heads
        head_dim = attn.head_dim or attn.dim // attn.n_heads
        value_head_dim = None
    elif mla:
        num_kv_heads = attn.n_heads
        head_dim = attn.qk_nope_head_dim + attn.qk_rope_head_dim
        value_head_dim = attn.v_head_dim
    else:
        raise TypeError(f"Unsupported rollout attention: {type(attn).__qualname__}")
    paged = AscendPagedAttention.Config(
        num_heads=attn.n_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        value_head_dim=value_head_dim,
    )
    if mla:
        # Preserve TorchTitan's KV projection and native state-dict keys.
        attn.inner_attention.inner_attention = paged
    else:
        attn.inner_attention = paged


def configure_hybrid_state(model_cls, model_config):
    """Register vLLM recurrent state specs for models with KDA layers."""
    if any(
        isinstance(layer.attention, LinearAttention.Config)
        for layer in model_config.layers
    ):
        from torchtitan.rl.generator.vllm.kda import maybe_configure_kda_hybrid_model

        maybe_configure_kda_hybrid_model(model_cls, model_config)
