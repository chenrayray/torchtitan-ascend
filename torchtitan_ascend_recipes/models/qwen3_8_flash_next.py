# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# Adapted from TorchTitan training recipes. See LICENSE.

"""TorchTitan Flash-Next debug recipes with the Ascend GDN kernel."""

from dataclasses import replace

import torch
from torch.distributed.tensor import Shard

from torchtitan.components.optim import Adam, AdamW, OptimizersContainer
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.flex_shard import (
    BlockShard,
    BucketConfig,
    ComputeLayout,
    Owned,
)
from torchtitan.distributed.parallelism_context import MeshAxisName
from torchtitan.models.common.attention.gdn import GDN
from torchtitan.trainer import Trainer
from torchtitan_recipes.tests.models.qwen3_8_flash_next import (
    qwen38_flash_next_debugmodel,
    qwen38_flash_next_debugmodel_mm,
)

from torchtitan_ascend.config.override_utils import add_override
from torchtitan_ascend.models.qwen3_8_flash_next.attention import QSAAttention
from torchtitan_ascend.overrides.common.attention.gdn import npu_gated_delta_net
from torchtitan_ascend.overrides.dist_muon import AscendDistMuon


_POLAR_EXPRESS_COEFFICIENTS = (
    (8.2051, -22.9019, 16.4607),
    (4.0664, -2.8612, 0.5184),
    (3.9096, -2.8234, 0.5250),
    (3.2856, -2.4153, 0.4853),
    (2.2779, -1.6198, 0.3985),
    (1.8726, -1.2307, 0.3585),
    (1.8564, -1.2132, 0.3568),
    (1.8750, -1.2500, 0.3750),
)


def _per_expert_compute_layout(parallelism: ParallelismConfig) -> ComputeLayout:
    if parallelism.expert_parallel_degree == 1:
        return ComputeLayout(
            shardings_by_mesh_axis={MeshAxisName.DP_SHARD.value: Shard(0)},
            compute_dtype=torch.bfloat16,
        )
    return ComputeLayout(
        shardings_by_mesh_axis={
            MeshAxisName.EDP_SHARD.value: Shard(0),
            MeshAxisName.EP.value: Shard(0),
        },
        shard_order_by_tensor_dim={
            0: (MeshAxisName.EP.value, MeshAxisName.EDP_SHARD.value)
        },
        compute_dtype=torch.bfloat16,
    )


def make_dist_muon_optimizer(
    model_config,
    *,
    parallelism: ParallelismConfig,
    lr: float,
) -> OptimizersContainer.Config:
    """Build optimizer groups for Qwen4's local QSA and v0.4.0 GDN layout.

    Flash-Next debug recipes use the upstream factory for split GDN projections.
    """
    if parallelism.tensor_parallel_degree > 1:
        raise ValueError(
            "Flash-Next DistMuon does not support TP layouts yet; use AdamW"
        )
    owned = ComputeLayout(
        shardings_by_mesh_axis={MeshAxisName.DP_SHARD.value: Owned()},
        compute_dtype=torch.bfloat16,
    )

    def blocks_of(*num_rows: int) -> ComputeLayout:
        return ComputeLayout(
            shardings_by_mesh_axis={
                MeshAxisName.DP_SHARD.value: BlockShard(dim=0, block_sizes=num_rows)
            },
            compute_dtype=torch.bfloat16,
        )

    per_expert = _per_expert_compute_layout(parallelism)
    shared_gate_up = ComputeLayout(
        shardings_by_mesh_axis={MeshAxisName.DP_SHARD.value: Shard(0)},
        compute_dtype=torch.bfloat16,
    )
    compute_sharding_by_fqn: dict[str, ComputeLayout] = {}
    buckets: list[BucketConfig] = []
    for layer_id, layer in enumerate(model_config.layers):
        prefix = f"layers.{layer_id}"
        attention = layer.attention
        if isinstance(attention, GDN.Config):
            if attention.key_head_dim != attention.value_head_dim:
                raise ValueError(
                    "The Flash-Next DistMuon policy expects equal GDN key and "
                    f"value head dims, got {attention.key_head_dim} and "
                    f"{attention.value_head_dim}"
                )
            attention_shardings = {
                "in_proj_q": blocks_of(attention.key_head_dim),
                "in_proj_k": blocks_of(attention.key_head_dim),
                "in_proj_v": blocks_of(attention.value_head_dim),
                "out_proj": owned,
            }
        else:
            assert isinstance(attention, QSAAttention.Config)
            attention_shardings = {
                "wq.projection": blocks_of(attention.head_dim),
                "wk": blocks_of(attention.head_dim),
                "wv": blocks_of(attention.head_dim),
                "wo": owned,
                "indexer.index_qk_proj": blocks_of(attention.indexer.head_dim),
            }
        dense_shardings = {
            f"{prefix}.attention.{field}.weight": layout
            for field, layout in attention_shardings.items()
        }
        dense_shardings.update(
            {
                f"{prefix}.feed_forward.shared_experts.w13.weight": shared_gate_up,
                f"{prefix}.feed_forward.shared_experts.w2.weight": owned,
            }
        )
        if layer.ple is not None:
            dense_shardings.update(
                {
                    f"{prefix}.ple.{field}.weight": owned
                    for field in ("key_proj", "value_proj")
                }
            )
        routed_shardings = {
            f"{prefix}.feed_forward.routed_experts.{field}.weight": per_expert
            for field in ("w13", "w2")
        }
        compute_sharding_by_fqn.update(dense_shardings)
        compute_sharding_by_fqn.update(routed_shardings)
        buckets.extend(
            (
                BucketConfig(name=prefix, patterns=tuple(dense_shardings)),
                BucketConfig(
                    name=f"{prefix}.routed_experts", patterns=tuple(routed_shardings)
                ),
            )
        )
    muon_pattern = (
        r"^layers\.\d+\.(?:attention\.(?:in_proj_[qkv]|out_proj|"
        r"wq\.projection|wk|wv|wo|indexer\.index_qk_proj)|"
        r"feed_forward\.(?:routed_experts|shared_experts)\.w(?:13|2)|"
        r"ple\.(?:key_proj|value_proj))\.weight$"
    )
    return OptimizersContainer.Config(
        optimizers=[
            # PLE lookup table: Adam, no weight decay.
            Adam.Config(
                pattern=r"\.ngram_embedding\.weight$",
                lr=lr,
                betas=(0.9, 0.95),
                weight_decay=0.0,
            ),
            AscendDistMuon.Config(
                pattern=muon_pattern,  # pyrefly: ignore[unexpected-keyword]
                compute_sharding_by_fqn=compute_sharding_by_fqn,  # pyrefly: ignore[unexpected-keyword]
                bucket_configs=tuple(buckets),  # pyrefly: ignore[unexpected-keyword]
                lr=lr,  # pyrefly: ignore[unexpected-keyword]
                weight_decay=0.1,  # pyrefly: ignore[unexpected-keyword]
                momentum=0.95,  # pyrefly: ignore[unexpected-keyword]
                nesterov=True,  # pyrefly: ignore[unexpected-keyword]
                ns_coefficients=_POLAR_EXPRESS_COEFFICIENTS,
                ns_steps=8,  # pyrefly: ignore[unexpected-keyword]
                eps=1e-14,  # pyrefly: ignore[unexpected-keyword]
                adjust_lr_fn="match_rms_adamw",
            ),
            # Embeddings, LM head, GR, router, gates, decay/beta, norms,
            # convolutions and the vision encoder stay on AdamW.
            AdamW.Config(pattern=r".*", lr=lr, betas=(0.9, 0.95)),
        ],
    )


def apply_npu_adapter(config: Trainer.Config) -> None:
    """Use the Ascend recurrent kernel and keep the short runs self-contained."""
    config.override = replace(config.override, imports=list(config.override.imports))
    add_override(config, npu_gated_delta_net)
    config.checkpointer = None
    config.metrics = replace(config.metrics, loggers=[])


def qwen38_flash_next_debugmodel_npu() -> Trainer.Config:
    """Ten-step text-only training on one NPU."""
    config = qwen38_flash_next_debugmodel()
    apply_npu_adapter(config)
    return config


def qwen38_flash_next_debugmodel_mm_npu() -> Trainer.Config:
    """Ten-step multimodal training on two NPUs (EP2)."""
    config = qwen38_flash_next_debugmodel_mm()
    apply_npu_adapter(config)
    return config
