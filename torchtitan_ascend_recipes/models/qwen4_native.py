# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Qwen4-35B-A3B recipe on the local Flash-Next port.

``qwen4_35b_a3b`` trains the released geometry on the C4 test split through
the standard TorchTitan data path with the Flash-Next optimizer policy. It is
launched through ``torchtitan_ascend.train`` with
``MODULE=torchtitan_ascend_recipes.models.qwen4_native``.
"""

from typing import Any, cast

from torchtitan.components.data import ConcatThenSplitPackingConfig, GrainDataLoader
from torchtitan.components.data.collators import TextCollator
from torchtitan.components.data.text_datasets import DATASETS
from torchtitan.components.loss import ChunkedLossWrapper, CrossEntropyLoss
from torchtitan.components.optim import LRSchedulersContainer, Optim
from torchtitan.config import DebugConfig, TrainingConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.activation_remat import FullActivationRematConfig
from torchtitan.observability.metrics import MetricsProcessor
from torchtitan.trainer import Trainer

from torchtitan_ascend.config import override_target
from torchtitan_ascend.models.qwen3_8_flash_next.attention import QSAIndexerLoss
from torchtitan_ascend.models.qwen4_native import build_model_config, enable_qsa_fusion
from torchtitan_ascend.overrides.common.attention.gdn import npu_gated_delta_net
from torchtitan_ascend.overrides.qwen4_native import (
    host_vp_ngram_embedding,
    npu_host_ple_optimizer,
)


def apply_npu_adapter(config: Trainer.Config) -> None:
    """Install the default Ascend overrides for Qwen4."""
    config.override.imports = [
        *config.override.imports,
        override_target(npu_gated_delta_net),
        override_target(host_vp_ngram_embedding),
    ]


def qwen4_35b_a3b(
    *,
    seq_len: int = 4096,
    tokens_per_microbatch: int | None = None,
    steps: int = 10,
    lr: float = 1e-5,
    hf_assets_path: str = "./assets/hf/Qwen4-35B-A3B",
) -> Trainer.Config:
    """Train the released 35B-A3B geometry on C4-test with FSDP2 and EP8.

    Shape: 40 layers (10 QSA + 30 GDN), hidden 2,048, 256 experts top-8,
    hyper-connection rank 256, 10M-base PLE table padded to 512 rows. The
    optimizer is the Flash-Next policy (DistMuon for matrix projections,
    host-resident sparse Adam for the PLE table, AdamW for the rest).
    """
    if tokens_per_microbatch is None:
        tokens_per_microbatch = 2 * seq_len
    parallelism = ParallelismConfig(
        data_parallel_shard_degree=8,
        expert_parallel_degree=8,
        enable_sequence_parallel=False,
    )
    model = build_model_config(
        "35B-A3B",
        seq_len=seq_len,
        parallelism=parallelism,
        indexer_loss=cast(Any, QSAIndexerLoss.Config)(coeff=1.0, reduce_mesh="loss"),
    )
    model.local_compile_regions = []
    enable_qsa_fusion(model)
    optimizer = npu_host_ple_optimizer(model, parallelism, lr)
    config = Trainer.Config(
        model=model,
        parallelism=parallelism,
        hf_assets_path=hf_assets_path,
        loss=ChunkedLossWrapper.Config(
            loss_fn=CrossEntropyLoss.Config(global_vocab_size=model.vocab_size),
        ),
        dataloader=GrainDataLoader.Config(
            dataset=ConcatThenSplitPackingConfig(dataset=DATASETS["c4_test"]),
            collator=TextCollator.Config(),
            shuffle=False,
        ),
        optim=Optim.Config(
            optimizer=optimizer,
            lr_scheduler=LRSchedulersContainer.Config(
                warmup_steps=5,
                decay_ratio=0.8,
                decay_type="linear",
                min_lr_factor=0.0,
            ),
        ),
        training=TrainingConfig(
            dtype="float32",
            mixed_precision_param="bfloat16",
            mixed_precision_reduce="float32",
            num_tokens_per_microbatch_per_dp_rank=tokens_per_microbatch,
            max_context_length=model.max_context_length,
            steps=steps,
            disable_cuda_graphs=True,
        ),
        checkpointer=None,
        activation_remat=FullActivationRematConfig(),
        metrics=MetricsProcessor.Config(log_freq=1),
        debug=DebugConfig(seed=42, deterministic=False),
    )
    apply_npu_adapter(config)
    return config
