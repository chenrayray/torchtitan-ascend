# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# TorchTitan portions retain BSD-3-Clause (see LICENSE).

"""Declarative Hy4 sharding contracts used during Config construction."""

from dataclasses import replace

import spmd_types as spmd

from torchtitan.models.common.decoder_sharding import (
    colwise_sharding_config,
    lm_head_sharding_config,
    norm_sharding_config,
    pre_lm_head_norm_sharding_config,
    replicated_activation_placement,
    replicated_state_sharding_config,
    residual_activation_placement,
    rope_cache_sharding_config,
    rowwise_sharding_config,
    token_embedding_sharding_config,
)


_REPLICATED_WEIGHT = replicated_state_sharding_config("weight")
_REPLICATED_BIAS_WEIGHT = replicated_state_sharding_config("weight", "bias")


def _set_replicated_components(config) -> None:
    """Replicate model-specific states; common MoE factories retain EP declarations."""
    for name in (
        "wq_a",
        "wkv_a",
        "gate_proj",
    ):
        getattr(config, name).sharding_config = _REPLICATED_WEIGHT
    config.q_norm.sharding_config = _REPLICATED_WEIGHT
    config.kv_norm.sharding_config = _REPLICATED_WEIGHT
    config.post_proj_norm.sharding_config = _REPLICATED_WEIGHT
    config.rope.sharding_config = rope_cache_sharding_config()
    config.sharding_config = replicated_state_sharding_config("sinks")
    replicated_input = replicated_activation_placement()
    config.wq_b.sharding_config = colwise_sharding_config(input_layout=replicated_input)
    config.inner_attention.wkv_b.sharding_config = colwise_sharding_config(
        input_layout=replicated_input
    )
    config.wo.sharding_config = rowwise_sharding_config(
        output_layout=residual_activation_placement(enable_sp=False)
    )
    indexer = config.compressed_indexer
    if indexer is not None:
        for name in (
            "query_projection",
            "head_weight_projection",
            "token_key_projection",
            "key_value_projection",
            "key_gate_projection",
        ):
            getattr(indexer, name).sharding_config = _REPLICATED_WEIGHT
        indexer.token_key_norm.sharding_config = _REPLICATED_WEIGHT
        indexer.key_norm.sharding_config = _REPLICATED_WEIGHT
        indexer.rope.sharding_config = rope_cache_sharding_config()
        indexer.sharding_config = replicated_state_sharding_config("intra_group_ape")


def _set_engram_sharding(config) -> None:
    # [tokens, heads] -> [tokens, heads, dim]. Only the token axis is sharded.
    layout = replicated_activation_placement()
    config.multi_head_embedding.embedding.sharding_config = replace(
        _REPLICATED_WEIGHT,
        in_src_shardings={"input": layout},
        out_src_shardings=spmd.SpmdType(
            layout.local_type,
            partition_spec=spmd.PartitionSpec(*layout.partition_spec, None),
        ),
    )
    config.multi_head_embedding.sharding_config = replicated_state_sharding_config(
        "offsets"
    )
    config.value_proj.sharding_config = _REPLICATED_BIAS_WEIGHT
    for projection in config.key_projs:
        projection.sharding_config = _REPLICATED_BIAS_WEIGHT
    for norm in (
        *config.lookup_per_head_norms,
        *config.norm_key,
        *config.norm_query,
    ):
        norm.sharding_config = _REPLICATED_WEIGHT
    config.unified_rmsnorm.sharding_config = _REPLICATED_WEIGHT
    config.unified_per_hc_scales.sharding_config = replicated_state_sharding_config(
        *(str(index) for index in range(config.hc_mult))
    )
    config.sharding_config = replicated_state_sharding_config(
        "unified_pre_gamma", "head_vocab_sizes", "lookup_table", "hash_multipliers"
    )


def set_hy4_sharding_config(config, *, enable_sp: bool, enable_ep: bool) -> None:
    """Apply model-specific sharding without changing common MoE EP contracts."""
    del enable_ep
    if enable_sp:
        raise NotImplementedError("Hy4 Flash sequence parallelism is not supported")
    config.tok_embeddings.sharding_config = token_embedding_sharding_config(
        enable_sp=False
    )
    config.norm.sharding_config = pre_lm_head_norm_sharding_config(enable_sp=False)
    config.lm_head.sharding_config = lm_head_sharding_config()
    config.hc_head.sharding_config = replicated_state_sharding_config(
        "hc_fn", "hc_base", "hc_scale"
    )
    norm = norm_sharding_config(enable_sp=False)
    hc_state = replicated_state_sharding_config("fn", "base", "scale")
    for layer in config.layers:
        layer.attention_norm.sharding_config = norm
        layer.ffn_norm.sharding_config = norm
        layer.attn_hc.sharding_config = hc_state
        layer.ffn_hc.sharding_config = hc_state
        _set_replicated_components(layer.attention)
        if layer.engram_layer is not None:
            _set_engram_sharding(layer.engram_layer)
        if hasattr(layer.feed_forward, "pre_expert_proj"):
            layer.feed_forward.pre_expert_proj.sharding_config = _REPLICATED_WEIGHT
            layer.feed_forward.post_expert_proj.sharding_config = _REPLICATED_WEIGHT
            layer.feed_forward.combine_output_norm.sharding_config = norm
        else:
            layer.post_mlp_layernorm.sharding_config = norm


__all__ = ["set_hy4_sharding_config"]
