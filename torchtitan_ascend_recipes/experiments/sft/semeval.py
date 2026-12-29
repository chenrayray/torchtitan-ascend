# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# The TorchTitan recipe portions use the BSD-3-Clause license.
# See LICENSE and Third_Party_Open_Source_Software_Notice.

"""Qwen4 LoRA and quantized full-parameter SFT on SemEval."""

import os
from pathlib import Path

from torchtitan.components.optim import (
    AdamW,
    LRSchedulersContainer,
    OptimizersContainer,
)
from torchtitan.config import derive
from torchtitan.trainer import Trainer

from torchtitan_ascend.experiments.sft.qwen4.checkpoint import digest
from torchtitan_ascend.experiments.sft.qwen4.model import Qwen4ActivationRematConfig
from torchtitan_ascend_recipes.experiments.sft.qwen4 import build_qwen4_sft_config


def qwen4_fp8_source_lora_semeval() -> Trainer.Config:
    """Run the pinned SemEval LoRA recipe or resume at a selected milestone."""
    steps = int(os.environ.get("QWEN4_SFT_STOP_STEP", "99"))
    if steps not in (24, 60, 99):
        raise ValueError("QWEN4_SFT_STOP_STEP must be 24, 60, or 99")
    config = build_qwen4_sft_config(debug_fixture=False, context_length=256)
    config.training.steps = steps
    config.debug.seed = 20261206
    config.optim.optimizer.optimizers[0].lr = 3e-5
    config.checkpointer.keep_latest_k = 2
    config.metrics.enable_tensorboard = True
    config.metrics.save_for_all_ranks = True
    return config


def _quantized_sft_recipe(
    mode, default_steps, *, bf16_backward: bool = False
) -> Trainer.Config:
    from torchtitan_ascend.experiments.sft.qwen4.overrides.quantized_sft import (
        AscendQwen4QuantizedSFT,
    )

    data = Path(os.environ["QWEN4_SFT_TOKEN_DATA"])
    expected = "8fa34d6c65993285eb59d5164cea64b2efdbcc5ca91a2b1cd4dd303f14ea72f4"
    if digest(data) != expected:
        raise ValueError("Quantized Qwen4 SFT expects the pinned SemEval training file")
    steps = int(os.environ.get("QWEN4_SFT_STOP_STEP", str(default_steps)))
    if not 1 <= steps <= default_steps:
        raise ValueError(f"QWEN4_SFT_STOP_STEP must be in [1, {default_steps}]")
    config = build_qwen4_sft_config(debug_fixture=False, context_length=160)
    config.model = derive(
        config.model,
        AscendQwen4QuantizedSFT.Config,
        mode=mode,
        bf16_backward=bf16_backward,
        vq4_experts_path=os.environ["QWEN4_VQ4_EXPERTS"] if mode == "vq4" else "",
    )
    config.training.steps = steps
    config.precision.dtype = "float32"
    config.activation_remat = Qwen4ActivationRematConfig()
    config.optim.max_norm = float("inf")
    optimizer = {
        "foreach": False,
        "fused": False,
        "weight_decay": 0.01,
    }
    if mode == "vq4":
        patterns = [
            (r".*\.mlp\.experts\.(gate_up_proj|down_proj)", 2e-4),
            (r"^(?!.*\.mlp\.experts\.).+$", 3e-6),
        ]
    else:
        patterns = [(r".*", 3e-6)]
    config.optim.optimizer = OptimizersContainer.Config(
        optimizers=[
            AdamW.Config(pattern=pattern, lr=lr, **optimizer)
            for pattern, lr in patterns
        ]
    )
    config.optim.lr_scheduler = LRSchedulersContainer.Config(
        warmup_steps=8, total_steps=default_steps, decay_ratio=0.0, min_lr_factor=1.0
    )
    config.checkpointer.interval = 8
    config.checkpointer.keep_latest_k = 2
    return config


def qwen4_35b_a3b_mxfp4_semeval_sft() -> Trainer.Config:
    """Train all parameters with native MXFP4 expert forwards for 99 updates."""
    return _quantized_sft_recipe("mxfp4", 99)


def qwen4_35b_a3b_vq4_semeval_sft() -> Trainer.Config:
    """Train all parameters against the fixed VQ4 expert grid for 64 updates."""
    return _quantized_sft_recipe("vq4", 64)


def apply_qwen4_optimizer_swap(config: Trainer.Config) -> None:
    """Use the existing HyperParallel state swap for memory-limited devices."""
    from torchtitan_ascend.config.override_utils import add_override
    from torchtitan_ascend.overrides.hyper_parallel.optim import (
        hyper_parallel_optimizers_container,
        HyperParallelSwapOptimizerConfig,
    )

    add_override(
        config,
        hyper_parallel_optimizers_container,
        kwargs={
            "swap": HyperParallelSwapOptimizerConfig(
                swap_times=16, min_numel=1024, packed_swap=True
            )
        },
    )


def _mxfp8_sft(*, bf16_backward: bool) -> Trainer.Config:
    config = _quantized_sft_recipe("mxfp8", 99, bf16_backward=bf16_backward)
    config.debug.seed = 139
    swap = os.environ.get("QWEN4_MXFP8_OPTIMIZER_SWAP", "0")
    if swap not in ("0", "1"):
        raise ValueError("QWEN4_MXFP8_OPTIMIZER_SWAP must be 0 or 1")
    if swap == "1":
        apply_qwen4_optimizer_swap(config)
    return config


def qwen4_35b_a3b_mxfp8_semeval_sft() -> Trainer.Config:
    """Use native MXFP8 for the routed forward, input and weight gradients."""
    return _mxfp8_sft(bf16_backward=False)


def qwen4_35b_a3b_mxfp8_bf16_backward_semeval_sft() -> Trainer.Config:
    """Keep the MXFP8 forward fixed and use BF16 for both backward products."""
    return _mxfp8_sft(bf16_backward=True)
