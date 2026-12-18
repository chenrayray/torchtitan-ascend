# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# TorchTitan portions retain BSD-3-Clause (see LICENSE).

"""Shared Hy4 Flash debug recipe with explicit GPU and Ascend entry points."""

from torchtitan.components.data import ConcatThenSplitPackingConfig, GrainDataLoader
from torchtitan.components.data.text_datasets import DATASETS
from torchtitan.components.loss import ChunkedLossWrapper, CrossEntropyLoss
from torchtitan.components.optim import (
    AdamW,
    LRSchedulersContainer,
    Optim,
    OptimizersContainer,
)
from torchtitan.config import DebugConfig, TrainingConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.common.config_utils import decoder_vocab_size
from torchtitan.observability.metrics import MetricsProcessor
from torchtitan.trainer import Trainer

from torchtitan_ascend.config.override_utils import add_override
from torchtitan_ascend.models.hy4_flash import build_model_config


def npu_changes(config: Trainer.Config) -> None:
    """Activate existing Ascend kernels. Pending validation on Ascend hardware."""
    from torchtitan_ascend.overrides.common.activation.swiglu import npu_fused_swiglu
    from torchtitan_ascend.overrides.common.linear.grouped_linear import (
        npu_grouped_linear,
    )
    from torchtitan_ascend.overrides.common.norm import npu_rmsnorm
    from torchtitan_ascend.overrides.common.rope import npu_real_cache_rope

    for override_fn in (
        npu_real_cache_rope,
        npu_rmsnorm,
        npu_fused_swiglu,
        npu_grouped_linear,
    ):
        add_override(config, override_fn)


def _debug_config(*, tp: int = 1, ep: int = 1) -> Trainer.Config:
    parallelism = ParallelismConfig(
        tensor_parallel_degree=tp,
        expert_parallel_degree=ep,
        enable_sequence_parallel=(tp > 1),
    )
    model = build_model_config("debugmodel", parallelism=parallelism)
    return Trainer.Config(
        model=model,
        hf_assets_path="./tests/assets/tokenizer",
        loss=ChunkedLossWrapper.Config(
            loss_fn=CrossEntropyLoss.Config(
                global_vocab_size=decoder_vocab_size(model),
            ),
        ),
        dataloader=GrainDataLoader.Config(
            dataset=ConcatThenSplitPackingConfig(dataset=DATASETS["c4_test"]),
            shuffle=False,
        ),
        optim=Optim.Config(
            optimizer=OptimizersContainer.Config(
                optimizers=[AdamW.Config(pattern=r".*", lr=3e-4)],
            ),
            lr_scheduler=LRSchedulersContainer.Config(
                warmup_steps=2,
                decay_ratio=0.8,
                decay_type="linear",
                min_lr_factor=0.0,
            ),
        ),
        training=TrainingConfig(
            num_tokens_per_microbatch_per_dp_rank=2048,
            max_context_length=model.max_context_length,
            steps=10,
            disable_cuda_graphs=True,
        ),
        parallelism=parallelism,
        checkpointer=None,
        activation_remat=None,
        metrics=MetricsProcessor.Config(log_freq=1),
        debug=DebugConfig(seed=42, deterministic=True),
    )


def hy4_flash_debugmodel(*, tp: int = 1, ep: int = 1) -> Trainer.Config:
    """GPU entry point; does not import or activate any NPU override."""
    return _debug_config(tp=tp, ep=ep)


def hy4_flash_debugmodel_npu(*, tp: int = 1, ep: int = 1) -> Trainer.Config:
    """Ascend entry point. All overrides are pending on-device validation."""
    config = _debug_config(tp=tp, ep=ep)
    npu_changes(config)
    return config


__all__ = [
    "hy4_flash_debugmodel",
    "hy4_flash_debugmodel_npu",
    "npu_changes",
]
