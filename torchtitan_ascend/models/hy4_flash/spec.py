# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.

"""Immutable Hy4 Flash architecture specifications and per-layer policies."""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast, Literal


AttentionType = Literal["indexed_attention", "sliding_attention"]
MlpType = Literal["dense", "sparse"]


@dataclass(frozen=True, kw_only=True, slots=True)
class Hy4Spec:
    """Model dimensions and numerical semantics shared by all flavors."""

    dim: int
    n_layers: int
    vocab_size: int
    max_context_length: int
    dense_inter_dim: int
    moe_inter_dim: int
    routed_expert_dim: int
    num_experts: int
    num_shared_experts: int
    top_k: int
    route_scale: float
    route_norm: bool
    swiglu_limit: float
    indexed_n_heads: int
    sliding_n_heads: int
    q_lora_rank: int
    kv_lora_rank: int
    qk_nope_head_dim: int
    qk_rope_head_dim: int
    v_head_dim: int
    swa_qk_nope_head_dim: int
    swa_qk_rope_head_dim: int
    swa_v_head_dim: int
    index_n_heads: int
    index_head_dim: int
    index_topk: int
    index_kpool: int
    hc_mult: int
    hc_magnitude: float
    hc_eps: float
    norm_eps: float
    initializer_range: float
    learnable_sink_init: float
    indexed_rope_theta: float
    sliding_rope_theta: float
    sliding_window: int
    layer_types: tuple[AttentionType, ...]
    mlp_layer_types: tuple[MlpType, ...]
    engram_layer_ids: tuple[int, ...]
    engram_max_ngram_size: int
    engram_n_head_per_ngram: int
    engram_n_embed_per_ngram: int
    engram_head_vocab_sizes: tuple[tuple[int, tuple[tuple[int, ...], ...]], ...]
    engram_pad_id: int
    engram_lookup_table_size: int
    engram_fp8_embedding: bool
    engram_seed: int

    def validate(self) -> None:
        if len(self.layer_types) != self.n_layers:
            raise ValueError("layer_types must have one entry per layer")
        if len(self.mlp_layer_types) != self.n_layers:
            raise ValueError("mlp_layer_types must have one entry per layer")
        if self.index_kpool <= 0 or self.index_topk <= 0:
            raise ValueError("index_kpool and index_topk must be positive")
        if self.index_topk % self.index_kpool != 0:
            raise ValueError("index_topk must be divisible by index_kpool")
        if self.index_head_dim <= self.qk_rope_head_dim:
            raise ValueError("index_head_dim must exceed qk_rope_head_dim")
        if self.top_k <= 0 or self.top_k > self.num_experts:
            raise ValueError("top_k must be in [1, num_experts]")
        if self.engram_max_ngram_size < 2:
            raise ValueError("engram_max_ngram_size must be at least two")
        if self.engram_n_embed_per_ngram % self.engram_n_head_per_ngram != 0:
            raise ValueError(
                "engram_n_embed_per_ngram must be divisible by heads per n-gram"
            )
        if len(set(self.engram_layer_ids)) != len(self.engram_layer_ids):
            raise ValueError("engram_layer_ids must not contain duplicates")
        if any(
            layer_id < 1 or layer_id > self.n_layers
            for layer_id in self.engram_layer_ids
        ):
            raise ValueError("Engram layer IDs are one-based and must be in range")
        if not self.engram_pad_id < self.engram_lookup_table_size:
            raise ValueError("engram_lookup_table_size must cover engram_pad_id")
        configured_layers = tuple(
            layer_id for layer_id, _ in self.engram_head_vocab_sizes
        )
        if configured_layers != self.engram_layer_ids:
            raise ValueError(
                "engram_head_vocab_sizes must follow engram_layer_ids order"
            )
        num_orders = self.engram_max_ngram_size - 1
        for layer_id, orders in self.engram_head_vocab_sizes:
            if len(orders) != num_orders or any(
                len(order) != self.engram_n_head_per_ngram for order in orders
            ):
                raise ValueError(
                    f"Invalid Engram hash moduli for one-based layer {layer_id}"
                )
            if any(size <= 0 for order in orders for size in order):
                raise ValueError("Engram hash moduli must be positive")


@dataclass(frozen=True, kw_only=True, slots=True)
class Hy4LayerPolicy:
    """Static structure of one decoder layer."""

    layer_id: int
    attention_type: AttentionType
    mlp_type: MlpType
    n_heads: int
    qk_nope_head_dim: int
    qk_rope_head_dim: int
    v_head_dim: int
    rope_theta: float
    engram_layer_id: int | None

    @property
    def owns_indexer(self) -> bool:
        return self.attention_type == "indexed_attention"


def layer_policies(spec: Hy4Spec) -> tuple[Hy4LayerPolicy, ...]:
    """Validate a specification and derive every layer's static structure."""
    spec.validate()
    engram_layers = dict(spec.engram_head_vocab_sizes)
    policies = []
    for layer_id, (attention_type, mlp_type) in enumerate(
        zip(spec.layer_types, spec.mlp_layer_types, strict=True)
    ):
        indexed = attention_type == "indexed_attention"
        one_based_id = layer_id + 1
        policies.append(
            Hy4LayerPolicy(
                layer_id=layer_id,
                attention_type=cast(AttentionType, attention_type),
                mlp_type=cast(MlpType, mlp_type),
                n_heads=(spec.indexed_n_heads if indexed else spec.sliding_n_heads),
                qk_nope_head_dim=(
                    spec.qk_nope_head_dim if indexed else spec.swa_qk_nope_head_dim
                ),
                qk_rope_head_dim=(
                    spec.qk_rope_head_dim if indexed else spec.swa_qk_rope_head_dim
                ),
                v_head_dim=spec.v_head_dim if indexed else spec.swa_v_head_dim,
                rope_theta=(
                    spec.indexed_rope_theta if indexed else spec.sliding_rope_theta
                ),
                engram_layer_id=(
                    one_based_id if one_based_id in engram_layers else None
                ),
            )
        )
    return tuple(policies)


def engram_moduli(spec: Hy4Spec, layer_id: int) -> tuple[tuple[int, ...], ...]:
    """Return hash moduli for a one-based Engram layer ID."""
    return dict(spec.engram_head_vocab_sizes)[layer_id]


__all__ = [
    "AttentionType",
    "Hy4LayerPolicy",
    "Hy4Spec",
    "MlpType",
    "engram_moduli",
    "layer_policies",
]
