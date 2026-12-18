# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# TorchTitan portions retain BSD-3-Clause (see LICENSE).

"""Hy4 Flash debug flavor and fully nested model Config construction."""

import dataclasses
import math
from functools import partial

import torch
import torch.nn as nn

from torchtitan.config import derive
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.config.transform import (
    ModelConfigConverter,
    validate_converter_compatibility,
)
from torchtitan.models.common import (
    ComplexRoPE,
    Embedding,
    Identity,
    Linear,
    RMSNorm,
    Sigmoid,
)
from torchtitan.models.common.attention import MLAAttention
from torchtitan.models.common.config_utils import (
    make_ffn_config,
    make_routed_experts_config,
    make_router_config,
    make_shared_expert_ffn_config,
)
from torchtitan.models.common.moe.sharding import moe_sharding_config

from .attention import Hy4Attention, Hy4CompressedIndexer, Hy4EagerInnerAttention
from .engram import Hy4EngramBranchScales, Hy4EngramEmbedding, Hy4EngramLayer
from .ihc import Hy4HyperConnection, Hy4HyperHead
from .model import Hy4Model, Hy4TransformerBlock
from .moe import Hy4ClampedSwiGLU, Hy4LatentMoE
from .sharding import set_hy4_sharding_config
from .spec import engram_moduli, Hy4LayerPolicy, Hy4Spec, layer_policies


_NORM_INIT = {"weight": nn.init.ones_}


def _linear_init(spec: Hy4Spec, *, bias: bool = False) -> dict:
    result = {
        "weight": partial(nn.init.normal_, std=spec.initializer_range),
    }
    if bias:
        result["bias"] = nn.init.zeros_
    return result


def _norm_config(dim: int, *, eps: float | None, affine: bool = True) -> RMSNorm.Config:
    return RMSNorm.Config(
        normalized_shape=dim,
        eps=eps,
        elementwise_affine=affine,
        param_init=_NORM_INIT if affine else {},
    )


def _linear_config(
    spec: Hy4Spec,
    in_features: int,
    out_features: int,
    *,
    bias: bool = False,
) -> Linear.Config:
    return Linear.Config(
        in_features=in_features,
        out_features=out_features,
        bias=bias,
        param_init=_linear_init(spec, bias=bias),
    )


def _hc_init(spec: Hy4Spec) -> dict:
    def init_base(base: torch.Tensor) -> None:
        with torch.no_grad():
            base.zero_()
            base[: spec.hc_mult] = -math.log(max(spec.hc_mult - 1, 1))

    return {
        "fn": partial(nn.init.normal_, std=spec.initializer_range),
        "base": init_base,
        "scale": partial(nn.init.constant_, val=0.01),
    }


def _hc_head_init(spec: Hy4Spec) -> dict:
    return {
        "hc_fn": partial(nn.init.normal_, std=spec.initializer_range),
        "hc_base": partial(nn.init.constant_, val=-math.log(max(spec.hc_mult - 1, 1))),
        "hc_scale": partial(nn.init.constant_, val=0.01),
    }


def _make_indexer_config(
    spec: Hy4Spec, policy: Hy4LayerPolicy
) -> Hy4CompressedIndexer.Config:
    return Hy4CompressedIndexer.Config(
        dim=spec.dim,
        q_lora_rank=spec.q_lora_rank,
        index_n_heads=spec.index_n_heads,
        index_head_dim=spec.index_head_dim,
        index_topk=spec.index_topk,
        index_kpool=spec.index_kpool,
        qk_rope_head_dim=policy.qk_rope_head_dim,
        query_projection=_linear_config(
            spec,
            spec.q_lora_rank,
            spec.index_n_heads * spec.index_head_dim,
        ),
        head_weight_projection=_linear_config(spec, spec.dim, spec.index_n_heads),
        token_key_projection=_linear_config(spec, spec.dim, spec.index_head_dim),
        token_key_norm=_norm_config(spec.index_head_dim, eps=spec.norm_eps),
        key_value_projection=_linear_config(
            spec, spec.index_head_dim, spec.index_head_dim
        ),
        key_gate_projection=_linear_config(
            spec, spec.index_head_dim, spec.index_head_dim
        ),
        key_norm=_norm_config(spec.index_head_dim, eps=spec.norm_eps),
        rope=ComplexRoPE.Config(
            dim=policy.qk_rope_head_dim,
            max_context_length=spec.max_context_length,
            theta=policy.rope_theta,
        ),
        param_init={
            "intra_group_ape": partial(nn.init.normal_, std=spec.initializer_range)
        },
    )


def _make_attention_config(
    spec: Hy4Spec, policy: Hy4LayerPolicy
) -> Hy4Attention.Config:
    qk_head_dim = policy.qk_nope_head_dim + policy.qk_rope_head_dim
    packed_kv_head_dim = policy.qk_nope_head_dim + policy.v_head_dim
    inner_attention = MLAAttention.Config(
        wkv_b=_linear_config(
            spec,
            spec.kv_lora_rank,
            policy.n_heads * packed_kv_head_dim,
        ),
        packed_kv_head_dim=packed_kv_head_dim,
        inner_attention=Hy4EagerInnerAttention.Config(
            sliding_window=(None if policy.owns_indexer else spec.sliding_window)
        ),
    )
    return Hy4Attention.Config(
        dim=spec.dim,
        n_heads=policy.n_heads,
        wq_a=_linear_config(spec, spec.dim, spec.q_lora_rank),
        wq_b=_linear_config(spec, spec.q_lora_rank, policy.n_heads * qk_head_dim),
        wkv_a=_linear_config(
            spec, spec.dim, spec.kv_lora_rank + policy.qk_rope_head_dim
        ),
        wo=_linear_config(spec, policy.n_heads * policy.v_head_dim, spec.dim),
        q_lora_rank=spec.q_lora_rank,
        kv_lora_rank=spec.kv_lora_rank,
        q_norm=_norm_config(spec.q_lora_rank, eps=spec.norm_eps),
        kv_norm=_norm_config(spec.kv_lora_rank, eps=spec.norm_eps),
        qk_nope_head_dim=policy.qk_nope_head_dim,
        qk_rope_head_dim=policy.qk_rope_head_dim,
        v_head_dim=policy.v_head_dim,
        rope=ComplexRoPE.Config(
            dim=policy.qk_rope_head_dim,
            max_context_length=spec.max_context_length,
            theta=policy.rope_theta,
        ),
        inner_attention=inner_attention,
        gate_proj=_linear_config(spec, spec.dim, policy.n_heads * policy.v_head_dim),
        post_proj_norm=_norm_config(spec.dim, eps=spec.norm_eps),
        learnable_sink_init=spec.learnable_sink_init,
        compressed_indexer=(
            _make_indexer_config(spec, policy) if policy.owns_indexer else None
        ),
        param_init={"sinks": partial(nn.init.constant_, val=spec.learnable_sink_init)},
    )


def _make_moe_config(spec: Hy4Spec, *, enable_ep: bool) -> Hy4LatentMoE.Config:
    routed = make_routed_experts_config(
        dim=spec.routed_expert_dim,
        hidden_dim=spec.moe_inter_dim,
        num_experts=spec.num_experts,
        top_k=spec.top_k,
        param_init={
            "w1_EFD": partial(nn.init.normal_, std=spec.initializer_range),
            "w2_EDF": partial(nn.init.normal_, std=spec.initializer_range),
            "w3_EFD": partial(nn.init.normal_, std=spec.initializer_range),
        },
        enable_ep=enable_ep,
    )
    routed = dataclasses.replace(
        routed,
        activation_fn=derive(
            routed.activation_fn,
            Hy4ClampedSwiGLU.Config,
            swiglu_alpha=1.0,
            swiglu_limit=spec.swiglu_limit,
        ),
    )
    return Hy4LatentMoE.Config(
        num_experts=spec.num_experts,
        router=make_router_config(
            dim=spec.dim,
            num_experts=spec.num_experts,
            gate_param_init=_linear_init(spec),
            score_func=Sigmoid.Config(),
            top_k=spec.top_k,
            route_norm=spec.route_norm,
            route_scale=spec.route_scale,
        ),
        routed_experts=routed,
        shared_experts=make_shared_expert_ffn_config(
            dim=spec.dim,
            hidden_dim=spec.moe_inter_dim * spec.num_shared_experts,
            w13_param_init=_linear_init(spec),
            w2_param_init=_linear_init(spec),
            enable_sp=False,
        ),
        load_balance_coeff=1e-3,
        freeze_expert_bias=True,
        pre_expert_proj=_linear_config(spec, spec.dim, spec.routed_expert_dim),
        post_expert_proj=_linear_config(spec, spec.routed_expert_dim, spec.dim),
        combine_output_norm=_norm_config(spec.dim, eps=spec.norm_eps),
        sharding_config=moe_sharding_config(enable_sp=False),
    )


def _make_engram_config(spec: Hy4Spec, layer_id: int) -> Hy4EngramLayer.Config:
    head_vocab_sizes = engram_moduli(spec, layer_id)
    flat_vocab_sizes = tuple(size for order in head_vocab_sizes for size in order)
    head_dim = spec.engram_n_embed_per_ngram // spec.engram_n_head_per_ngram
    engram_dim = (spec.engram_max_ngram_size - 1) * spec.engram_n_embed_per_ngram
    return Hy4EngramLayer.Config(
        layer_id=layer_id,
        dim=spec.dim,
        hc_mult=spec.hc_mult,
        max_ngram_size=spec.engram_max_ngram_size,
        n_head_per_ngram=spec.engram_n_head_per_ngram,
        n_embed_per_ngram=spec.engram_n_embed_per_ngram,
        head_vocab_sizes=head_vocab_sizes,
        pad_id=spec.engram_pad_id,
        lookup_table_size=spec.engram_lookup_table_size,
        fp8_embedding=spec.engram_fp8_embedding,
        seed=spec.engram_seed,
        multi_head_embedding=Hy4EngramEmbedding.Config(
            head_vocab_sizes=flat_vocab_sizes,
            embedding_dim=head_dim,
            embedding=Embedding.Config(
                num_embeddings=sum(flat_vocab_sizes),
                embedding_dim=head_dim,
                param_init=_linear_init(spec),
            ),
        ),
        lookup_per_head_norms=tuple(
            _norm_config(head_dim, eps=None) for _ in flat_vocab_sizes
        ),
        value_proj=_linear_config(spec, engram_dim, spec.dim, bias=True),
        key_projs=tuple(
            _linear_config(spec, engram_dim, spec.dim, bias=True)
            for _ in range(spec.hc_mult)
        ),
        norm_key=tuple(_norm_config(spec.dim, eps=None) for _ in range(spec.hc_mult)),
        norm_query=tuple(_norm_config(spec.dim, eps=None) for _ in range(spec.hc_mult)),
        unified_rmsnorm=_norm_config(spec.dim, eps=None, affine=False),
        unified_per_hc_scales=Hy4EngramBranchScales.Config(
            hc_mult=spec.hc_mult,
            dim=spec.dim,
            param_init={
                str(index): partial(nn.init.normal_, std=0.006)
                for index in range(spec.hc_mult)
            },
        ),
        param_init={"unified_pre_gamma": nn.init.ones_},
    )


def _debug_spec() -> Hy4Spec:
    """Six-layer single-GPU crop confirmed for forward and training alignment."""
    return Hy4Spec(
        dim=512,
        n_layers=6,
        vocab_size=120832,
        max_context_length=128,
        dense_inter_dim=1024,
        moe_inter_dim=128,
        routed_expert_dim=64,
        num_experts=8,
        num_shared_experts=1,
        top_k=2,
        route_scale=3.998,
        route_norm=True,
        swiglu_limit=10.0,
        indexed_n_heads=8,
        sliding_n_heads=16,
        q_lora_rank=128,
        kv_lora_rank=64,
        qk_nope_head_dim=192,
        qk_rope_head_dim=64,
        v_head_dim=256,
        swa_qk_nope_head_dim=192,
        swa_qk_rope_head_dim=64,
        swa_v_head_dim=256,
        index_n_heads=4,
        index_head_dim=128,
        index_topk=16,
        index_kpool=4,
        hc_mult=4,
        hc_magnitude=2.0,
        hc_eps=1e-6,
        norm_eps=1e-5,
        initializer_range=0.006,
        learnable_sink_init=0.0,
        indexed_rope_theta=10000000.0,
        sliding_rope_theta=10000.0,
        sliding_window=16,
        layer_types=(
            "indexed_attention",
            "indexed_attention",
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "indexed_attention",
        ),
        mlp_layer_types=("dense", "sparse", "sparse", "sparse", "sparse", "sparse"),
        engram_layer_ids=(2,),
        engram_max_ngram_size=3,
        engram_n_head_per_ngram=4,
        engram_n_embed_per_ngram=64,
        engram_head_vocab_sizes=((2, ((31, 37, 41, 43), (47, 53, 59, 61))),),
        engram_pad_id=120002,
        engram_lookup_table_size=120818,
        engram_fp8_embedding=True,
        engram_seed=0,
    )


MODEL_FLAVORS = {
    "debugmodel": (_debug_spec, 512),
}


def build_model_config(
    flavor: str,
    *,
    parallelism: ParallelismConfig,
    seq_len: int | None = None,
    converters: list[ModelConfigConverter.Config] | None = None,
) -> Hy4Model.Config:
    if flavor not in MODEL_FLAVORS:
        raise ValueError(
            f"Unknown hy4_flash flavor: {flavor}. Available: {list(MODEL_FLAVORS)}"
        )
    if parallelism.tensor_parallel_degree != 1:
        raise NotImplementedError(
            "Hy4 Flash currently requires tensor_parallel_degree=1"
        )
    if parallelism.context_parallel_degree != 1:
        raise NotImplementedError(
            "Hy4 Flash currently requires context_parallel_degree=1"
        )
    if parallelism.pipeline_parallel_degree != 1:
        raise NotImplementedError("Hy4 Flash does not support pipeline parallelism")
    spec_factory, max_context_len = MODEL_FLAVORS[flavor]
    context_len = max_context_len if seq_len is None else seq_len
    if context_len <= 0 or context_len > max_context_len:
        raise ValueError(
            f"seq_len must be in [1, {max_context_len}], got {context_len}"
        )
    spec = dataclasses.replace(spec_factory(), max_context_length=context_len)
    policies = layer_policies(spec)
    enable_ep = parallelism.expert_parallel_degree > 1

    layers = []
    for policy in policies:
        attention_norm = _norm_config(spec.dim, eps=spec.norm_eps)
        ffn_norm = _norm_config(spec.dim, eps=spec.norm_eps)
        if policy.mlp_type == "dense":
            feed_forward = make_ffn_config(
                dim=spec.dim,
                hidden_dim=spec.dense_inter_dim,
                w13_param_init=_linear_init(spec),
                w2_param_init=_linear_init(spec),
                enable_sp=False,
            )
            post_mlp_layernorm = _norm_config(spec.dim, eps=spec.norm_eps)
        else:
            feed_forward = _make_moe_config(spec, enable_ep=enable_ep)
            post_mlp_layernorm = Identity.Config()
        layers.append(
            Hy4TransformerBlock.Config(
                attention=_make_attention_config(spec, policy),
                feed_forward=feed_forward,
                attention_norm=attention_norm,
                ffn_norm=ffn_norm,
                attn_hc=Hy4HyperConnection.Config(
                    dim=spec.dim,
                    hc_mult=spec.hc_mult,
                    hc_magnitude=spec.hc_magnitude,
                    hc_eps=spec.hc_eps,
                    norm_eps=spec.norm_eps,
                    param_init=_hc_init(spec),
                ),
                ffn_hc=Hy4HyperConnection.Config(
                    dim=spec.dim,
                    hc_mult=spec.hc_mult,
                    hc_magnitude=spec.hc_magnitude,
                    hc_eps=spec.hc_eps,
                    norm_eps=spec.norm_eps,
                    param_init=_hc_init(spec),
                ),
                post_mlp_layernorm=post_mlp_layernorm,
                engram_layer=(
                    _make_engram_config(spec, policy.engram_layer_id)
                    if policy.engram_layer_id is not None
                    else None
                ),
            )
        )

    config = Hy4Model.Config(
        max_context_length=spec.max_context_length,
        dim=spec.dim,
        vocab_size=spec.vocab_size,
        lm_head=_linear_config(spec, spec.dim, spec.vocab_size),
        tok_embeddings=Embedding.Config(
            num_embeddings=spec.vocab_size,
            embedding_dim=spec.dim,
            padding_idx=spec.engram_pad_id,
            param_init=_linear_init(spec),
        ),
        norm=_norm_config(spec.dim, eps=spec.norm_eps),
        layers=layers,
        enable_weight_tying=False,
        hc_mult=spec.hc_mult,
        n_layers=spec.n_layers,
        norm_eps=spec.norm_eps,
        hc_head=Hy4HyperHead.Config(
            dim=spec.dim,
            hc_mult=spec.hc_mult,
            hc_eps=spec.hc_eps,
            norm_eps=spec.norm_eps,
            param_init=_hc_head_init(spec),
        ),
        engram_max_ngram_size=spec.engram_max_ngram_size,
        engram_pad_id=spec.engram_pad_id,
    )
    set_hy4_sharding_config(config, enable_sp=False, enable_ep=enable_ep)
    if converters is not None:
        validate_converter_compatibility(converters)
        for converter_cfg in converters:
            config = converter_cfg.build().convert(config)
    return config


__all__ = ["MODEL_FLAVORS", "build_model_config"]
