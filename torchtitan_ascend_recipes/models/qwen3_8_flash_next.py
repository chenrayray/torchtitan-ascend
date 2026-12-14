# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# Adapted from TorchTitan training recipes. See LICENSE-BSD-3-Clause.

"""Qwen3.8-Flash-Next NPU debug recipes (text and multimodal).

The optimizer follows the Qwen3.8-Flash-Next technical report section 3.1:
DistMuon for matrix projections, AdamW for embeddings/norms/gates/etc., and
Adam without weight decay for the PLE lookup table. TorchTitan 0.4.0 keeps the
GDN projections separate (``in_proj_q/k/v/z/a/b``), so the DistMuon grouping is
adapted from the upstream Flash-Next PR.
"""

from dataclasses import replace
from typing import Any, cast

import torch
from torch.distributed.tensor import Shard

from torchtitan.components.data import ConcatThenSplitPackingConfig, GrainDataLoader
from torchtitan.components.data.collators import TextCollator
from torchtitan.components.data.multimodal.mm_collator import MultiModalCollator
from torchtitan.components.data.multimodal.mm_datasets import (
    MM_DATASETS,
    VisionProcessor,
)
from torchtitan.components.data.text_datasets import DATASETS
from torchtitan.components.loss import ChunkedLossWrapper, CrossEntropyLoss
from torchtitan.components.optim import (
    Adam,
    AdamW,
    LRSchedulersContainer,
    Optim,
    OptimizersContainer,
)
from torchtitan.components.tokenizer import MultiModalTokenizer
from torchtitan.config import DebugConfig, OverrideConfig, TrainingConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.flex_shard import (
    BlockShard,
    BucketConfig,
    ComputeLayout,
    Owned,
)
from torchtitan.distributed.parallelism_context import MeshAxisName
from torchtitan.models.common.attention.gdn import GDN
from torchtitan.models.common.config_utils import decoder_vocab_size
from torchtitan.models.qwen3_8 import QWEN3_8_SPECIAL_TOKENS
from torchtitan.observability.metrics import MetricsProcessor
from torchtitan.trainer import Trainer

from torchtitan_ascend.config import override_target
from torchtitan_ascend.models.qwen3_8_flash_next import build_model_config
from torchtitan_ascend.models.qwen3_8_flash_next.attention import (
    QSAAttention,
    QSAIndexerLoss,
)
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
    """Build the report's optimizer assignment with a v0.4.0 GDN layout."""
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


def _multimodal_collator_config(dataset_config) -> MultiModalCollator.Config:
    processor_config = dataset_config.processor
    assert isinstance(processor_config, VisionProcessor.Config)
    return replace(
        MultiModalCollator.Config(build_mrope_positions=True),
        patch_size=processor_config.patch_size,
        temporal_patch_size=processor_config.temporal_patch_size,
        spatial_merge_size=processor_config.spatial_merge_size,
    )


def qwen38_flash_next_debugmodel_npu() -> Trainer.Config:
    """Ten-step text-only Flash-Next debug training on one NPU."""
    parallelism = ParallelismConfig()
    model = build_model_config(
        "debugmodel",
        seq_len=64,
        parallelism=parallelism,
        indexer_loss=cast(Any, QSAIndexerLoss.Config)(coeff=1.0, reduce_mesh="loss"),
    )
    model.local_compile_regions = []
    optimizer = make_dist_muon_optimizer(model, parallelism=parallelism, lr=8e-4)
    return Trainer.Config(
        model=model,
        parallelism=parallelism,
        override=OverrideConfig(imports=[override_target(npu_gated_delta_net)]),
        hf_assets_path="./tests/assets/tokenizer",
        loss=ChunkedLossWrapper.Config(
            loss_fn=CrossEntropyLoss.Config(
                global_vocab_size=decoder_vocab_size(model)
            ),
        ),
        dataloader=GrainDataLoader.Config(
            dataset=ConcatThenSplitPackingConfig(dataset=DATASETS["c4_test"]),
            collator=TextCollator.Config(),
            shuffle=False,
        ),
        optim=Optim.Config(
            optimizer=optimizer,
            lr_scheduler=LRSchedulersContainer.Config(
                warmup_steps=2,
                decay_ratio=0.8,
                decay_type="linear",
                min_lr_factor=0.0,
            ),
        ),
        training=TrainingConfig(
            num_tokens_per_microbatch_per_dp_rank=128,
            max_context_length=model.max_context_length,
            steps=10,
            disable_cuda_graphs=True,
        ),
        checkpointer=None,
        activation_remat=None,
        metrics=MetricsProcessor.Config(log_freq=1),
        debug=DebugConfig(seed=42, deterministic=True),
    )


def qwen38_flash_next_debugmodel_mm_npu() -> Trainer.Config:
    """Ten-step multimodal Flash-Next debug training on two NPUs (EP2)."""
    parallelism = ParallelismConfig(expert_parallel_degree=2)
    model = build_model_config(
        "debugmodel_mm",
        seq_len=1024,
        parallelism=parallelism,
        indexer_loss=cast(Any, QSAIndexerLoss.Config)(coeff=1.0, reduce_mesh="loss"),
    )
    model.local_compile_regions = []
    dataset = MM_DATASETS["cc12m-test"]
    return Trainer.Config(
        model=model,
        parallelism=parallelism,
        override=OverrideConfig(imports=[override_target(npu_gated_delta_net)]),
        hf_assets_path="./tests/assets/tokenizer",
        tokenizer=MultiModalTokenizer.Config(**QWEN3_8_SPECIAL_TOKENS),
        loss=ChunkedLossWrapper.Config(
            loss_fn=CrossEntropyLoss.Config(
                global_vocab_size=decoder_vocab_size(model)
            ),
        ),
        dataloader=GrainDataLoader.Config(
            dataset=dataset,
            collator=_multimodal_collator_config(dataset),
            streaming_shuffle_buffer_size=128,
        ),
        optim=Optim.Config(
            optimizer=make_dist_muon_optimizer(model, parallelism=parallelism, lr=5e-3),
            lr_scheduler=LRSchedulersContainer.Config(
                warmup_steps=2,
                decay_ratio=0.8,
                decay_type="linear",
                min_lr_factor=0.0,
            ),
        ),
        training=TrainingConfig(
            num_tokens_per_microbatch_per_dp_rank=1024,
            max_context_length=model.max_context_length,
            steps=10,
            disable_cuda_graphs=True,
        ),
        checkpointer=None,
        activation_remat=None,
        metrics=MetricsProcessor.Config(log_freq=1),
        debug=DebugConfig(seed=42, deterministic=True),
    )
