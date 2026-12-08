# SPDX-License-Identifier: Apache-2.0 AND BSD-3-Clause
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# The TorchTitan recipe portions use the BSD-3-Clause license.
# See LICENSE-BSD-3-Clause and Third_Party_Open_Source_Software_Notice.

"""Qwen4 LoRA on pre-rendered text SFT data."""

import json
import os
from pathlib import Path

from torchtitan.components.checkpointer import CheckpointManager
from torchtitan.components.data import (
    GrainDataLoader,
    HuggingFaceRandomAccessSource,
    SingleDatasetConfig,
)
from torchtitan.components.data.collators import TextCollator
from torchtitan.components.loss import ChunkedLossWrapper, CrossEntropyLoss
from torchtitan.components.optim import (
    AdamW,
    LRSchedulersContainer,
    Optim,
    OptimizersContainer,
)
from torchtitan.config import OverrideConfig, TrainingConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.observability.metrics import MetricsProcessor
from torchtitan.trainer import Trainer

from torchtitan_ascend.models.qwen4.data import Qwen4AssistantTokens, Qwen4Tokenizer
from torchtitan_ascend.models.qwen4.model import (
    Qwen4ActivationRematConfig,
    Qwen4TextModel,
)


def _training_recipe(
    *, debug_fixture: bool, context_length: int = 2048
) -> Trainer.Config:
    weights = Path(os.environ["QWEN4_BF16_WEIGHTS"])
    data = os.environ["QWEN4_SFT_TOKEN_DATA"]
    vocab_size = json.loads((weights / "config.json").read_text())["text_config"][
        "vocab_size"
    ]
    context = 64 if debug_fixture else context_length
    sequences_per_step = int(os.environ.get("WORLD_SIZE", "1")) if debug_fixture else 8
    return Trainer.Config(
        model=Qwen4TextModel.Config(
            weights_path=str(weights),
            context_length=context,
            rank=8,
            alpha=16.0,
            debug_fixture=debug_fixture,
            ple_vocab_shard=not debug_fixture,
        ),
        hf_assets_path=str(weights),
        tokenizer=Qwen4Tokenizer.Config(),
        loss=ChunkedLossWrapper.Config(
            loss_fn=CrossEntropyLoss.Config(global_vocab_size=vocab_size)
        ),
        dataloader=GrainDataLoader.Config(
            dataset=SingleDatasetConfig(
                source=HuggingFaceRandomAccessSource.Config(
                    path="json",
                    split="train",
                    load_dataset_kwargs={"data_files": data},
                ),
                processor=Qwen4AssistantTokens.Config(
                    context_length=context, vocab_size=vocab_size
                ),
            ),
            collator=TextCollator.Config(),
            shuffle=False,
        ),
        optim=Optim.Config(
            optimizer=OptimizersContainer.Config(
                optimizers=[
                    AdamW.Config(
                        pattern=r".*\.lora_[ab]\.weight",
                        lr=5e-5,
                        foreach=False,
                        fused=False,
                    ),
                ],
            ),
            lr_scheduler=LRSchedulersContainer.Config(
                warmup_steps=0, decay_ratio=0.0, min_lr_factor=1.0
            ),
        ),
        training=TrainingConfig(
            dtype="bfloat16",
            mixed_precision_param="bfloat16",
            mixed_precision_reduce="float32",
            num_tokens_per_microbatch_per_dp_rank=context,
            num_tokens_per_train_step=context * sequences_per_step,
            max_context_length=context,
            steps=2 if debug_fixture else 250,
            disable_cuda_graphs=True,
        ),
        parallelism=ParallelismConfig(data_parallel_shard_degree=-1),
        activation_remat=None,
        checkpointer=CheckpointManager.Config(
            initial_load_path=str(weights),
            initial_load_in_hf=True,
            interval=1 if debug_fixture else 20,
            last_save_model_only=False,
        ),
        metrics=MetricsProcessor.Config(log_freq=1),
    )


def qwen4_fp8_source_lora_sft() -> Trainer.Config:
    """Run one epoch of 2,000 samples from the pinned FP8-source checkpoint."""
    context = int(os.environ.get("QWEN4_SFT_CONTEXT_LENGTH", "2048"))
    if not 1 <= context <= 2048:
        raise ValueError("QWEN4_SFT_CONTEXT_LENGTH must be between 1 and 2048")
    config = _training_recipe(debug_fixture=False, context_length=context)
    config.checkpointer.keep_latest_k = 2
    config.metrics.enable_tensorboard = True
    config.metrics.save_for_all_ranks = True
    return config


def qwen4_fp8_source_lora_semeval() -> Trainer.Config:
    """Run the pinned SemEval LoRA recipe or resume at a selected milestone."""
    steps = int(os.environ.get("QWEN4_SFT_STOP_STEP", "99"))
    if steps not in (24, 60, 99):
        raise ValueError("QWEN4_SFT_STOP_STEP must be 24, 60, or 99")
    config = _training_recipe(debug_fixture=False, context_length=256)
    config.training.steps = steps
    config.debug.seed = 20261206
    config.optim.optimizer.optimizers[0].lr = 3e-5
    config.checkpointer.keep_latest_k = 2
    config.metrics.enable_tensorboard = True
    config.metrics.save_for_all_ranks = True
    return config


def qwen4_fp8_source_lora_probe() -> Trainer.Config:
    """Measure two real-weight training steps without writing a full checkpoint."""
    return _weight_probe(context=128, steps=2)


def qwen4_fp8_source_lora_probe_2k() -> Trainer.Config:
    """Measure the formal recipe's 2,048-token working set on separate inputs."""
    return _weight_probe(context=2048, steps=1)


def _weight_probe(*, context: int, steps: int) -> Trainer.Config:
    config = _training_recipe(debug_fixture=False, context_length=context)
    config.training.num_tokens_per_train_step = context * int(
        os.environ.get("WORLD_SIZE", "1")
    )
    config.training.steps = steps
    config.checkpointer.load_only = True
    config.metrics.enable_tensorboard = True
    config.metrics.save_for_all_ranks = True
    return config


def qwen4_fp8_source_lora_sft_one_npu() -> Trainer.Config:
    """Run the same samples with CPU PLE and grouped frozen experts on one 950DT."""
    config = _training_recipe(debug_fixture=False)
    config.model.ple_cpu_offload = True
    config.model.ple_vocab_shard = False
    config.model.trim_right_padding = True
    config.parallelism.data_parallel_shard_degree = 1
    config.activation_remat = Qwen4ActivationRematConfig()
    config.override = OverrideConfig(
        imports=[
            "torchtitan_ascend.overrides.qwen4.frozen_experts.npu_qwen4_frozen_experts"
        ]
    )
    return config


def qwen4_debug_lora_sft() -> Trainer.Config:
    """Exercise the same text and checkpoint interfaces on a small fixture."""
    return _training_recipe(debug_fixture=True)
