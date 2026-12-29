# Copyright (c) Meta Platforms, Inc. and affiliates.
# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# Adapted from TorchTitan model flavors. See LICENSE.

"""Multimodal Kimi K3 backbones used by the Ascend recipes."""

from functools import partial

from torchtitan.config import derive
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.common.moe import RoundRobinTokenChoiceTopKRouter
from torchtitan.models.kimi_k3.flavors import (
    kimi_k3_config,
    mla_config,
    vision_encoder_config,
)
from torchtitan.models.kimi_k3.model import KimiK3Model
from torchtitan.models.kimi_k3.moe import KimiLatentMoE


def _7b_backbone(
    attn_backend: str,
    *,
    seq_len: int,
    parallelism: ParallelismConfig,
) -> KimiK3Model.Config:
    dim = 4608
    return kimi_k3_config(
        max_context_length=seq_len,
        dim=dim,
        vocab_size=2048,
        num_layers=13,
        full_attention_layers={3, 7, 11, 12},
        attn_res_block_size=4,
        num_heads=64,
        q_lora_rank=896,
        kv_lora_rank=288,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        v_head_dim=128,
        kda_head_dim=128,
        conv_kernel_size=4,
        dense_hidden_dim=19456,
        latent_dim=2048,
        expert_hidden_dim=1792,
        num_experts=32,
        top_k=2,
        num_shared_experts=2,
        vision_encoder=vision_encoder_config(
            text_dim=dim,
            dim=512,
            qkv_dim=768,
            hidden_dim=2048,
            num_layers=2,
            num_heads=6,
            init_pos_emb_height=32,
            init_pos_emb_width=32,
        ),
        full_attention_config_factory=partial(mla_config, attn_backend=attn_backend),
        parallelism=parallelism,
    )


def _93l_28e_backbone(
    attn_backend: str,
    *,
    seq_len: int,
    parallelism: ParallelismConfig,
) -> KimiK3Model.Config:
    dim = 7168
    model = kimi_k3_config(
        max_context_length=seq_len,
        dim=dim,
        vocab_size=163840,
        num_layers=93,
        full_attention_layers=set(range(3, 92, 4)) | {92},
        attn_res_block_size=12,
        num_heads=96,
        q_lora_rank=1536,
        kv_lora_rank=512,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        v_head_dim=128,
        kda_head_dim=128,
        conv_kernel_size=4,
        dense_hidden_dim=33792,
        latent_dim=3584,
        expert_hidden_dim=3072,
        num_experts=28,
        top_k=16,
        num_shared_experts=2,
        vision_encoder=vision_encoder_config(
            text_dim=dim,
            dim=1024,
            qkv_dim=1536,
            hidden_dim=4096,
            num_layers=27,
            num_heads=12,
            init_pos_emb_height=64,
            init_pos_emb_width=64,
        ),
        full_attention_config_factory=partial(mla_config, attn_backend=attn_backend),
        parallelism=parallelism,
    )
    for layer in model.layers:
        ffn = layer.feed_forward
        if isinstance(ffn, KimiLatentMoE.Config):
            ffn.router = derive(ffn.router, RoundRobinTokenChoiceTopKRouter.Config)
    return model


def build_model_config(
    flavor: str,
    *,
    parallelism: ParallelismConfig,
    seq_len: int,
    attn_backend: str = "varlen",
) -> KimiK3Model.Config:
    if seq_len <= 0:
        raise ValueError("seq_len must be positive.")
    if flavor == "kimi-k3-7B":
        return _7b_backbone(attn_backend, seq_len=seq_len, parallelism=parallelism)
    if flavor == "kimi-k3-93l-28e":
        return _93l_28e_backbone(attn_backend, seq_len=seq_len, parallelism=parallelism)
    raise ValueError(f"Unknown Kimi K3 flavor: {flavor}")
