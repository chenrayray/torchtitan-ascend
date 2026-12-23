# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# Source: TorchTitan 45e33cd4, torchtitan_recipes/rl/alphabet_sort.py. See LICENSE.
"""Compose the upstream alphabet-sort task with Ascend RL services."""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from functools import partial
from pathlib import Path


def _require_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise ValueError(f"Required environment variable {name} is not set")
    return value


def _parse_npu_devices(raw: str) -> tuple[int, ...]:
    parts = [item.strip() for item in raw.split(",") if item.strip()]
    if not parts:
        raise ValueError("TITANRL_NPU_DEVICES must list comma-separated NPU IDs")
    return tuple(int(part) for part in parts)


def build_ascend_rl_config(
    trainer_devices: tuple[int, ...],
    generator_devices: tuple[tuple[int, ...], ...],
    *,
    hf_assets_path: str,
    dump_folder: str,
    seq_len: int,
    steps: int = 3,
    architecture: str = "AscendTorchTitanQwen3",
    metadata_from_policy: bool = False,
):
    """Build an Ascend RL controller config from explicit paths and device groups."""
    if seq_len <= 0 or seq_len % 8:
        raise ValueError("seq_len must be a positive multiple of 8")
    if not hf_assets_path or not dump_folder:
        raise ValueError("hf_assets_path and dump_folder must be non-empty paths")
    if not trainer_devices or not generator_devices:
        raise ValueError("trainer_devices and generator_devices must be non-empty")

    from torchtitan.components.checkpointer import CheckpointManager
    from torchtitan.components.optim import LRSchedulersContainer
    from torchtitan.rl.generator.types import SamplingConfig
    from torchtitan_recipes.rl.alphabet_sort import rl_grpo_qwen3_0_6b_varlen

    from torchtitan_ascend.experiments.rl.actors.monarch import AscendMonarchActorSystem
    from torchtitan_ascend.experiments.rl.generator.vllm.engine import AscendVLLMEngine

    config = rl_grpo_qwen3_0_6b_varlen(seq_len=seq_len)
    config.hf_assets_path = hf_assets_path
    config.dump_folder = dump_folder
    config.num_generators = len(generator_devices)
    config.actor_system = AscendMonarchActorSystem.Config(
        trainer_devices=trainer_devices, generator_devices=generator_devices
    )
    config.generator_router.hot_swap = False
    loop = config.async_loop
    loop.target_offpolicy_steps = 0
    loop.windowed_fifo_batches = 1
    loop.num_training_steps = steps
    loop.num_prompts_per_train_step = 2
    loop.validation.steps = 2
    config.rollouter.worker_pool_size = 1
    for dataset in _datasets(config):
        dataset.max_turns = 2
        dataset.max_names_per_turn = 3
    config.metrics.enable_wandb = False
    trainer, generator = config.trainer, config.generator
    trainer.training.steps = steps
    trainer.training.num_tokens_per_microbatch_per_dp_rank = seq_len
    trainer.optim.optimizer.optimizers[0].weight_decay = 0.0
    trainer.optim.lr_scheduler = LRSchedulersContainer.Config(
        warmup_steps=0, min_lr_factor=1.0
    )
    trainer.checkpointer = CheckpointManager.Config(
        initial_load_in_hf=True, load_only=True
    )
    trainer.debug.seed = 100
    for role in (trainer, generator):
        role.debug.enable_structured_logging = True
    generator.engine = AscendVLLMEngine.Config(
        model_architecture=architecture,
        model_wrapper="torchtitan_ascend.experiments.rl.generator.vllm.model_wrapper:AscendTorchTitanModel",
        kv_cache_memory_bytes=512 << 20,
        metadata_from_policy=metadata_from_policy,
    )
    generator.sampling = SamplingConfig(
        temperature=1.0, max_tokens=min(128, seq_len // 2), seed=100
    )
    generator.reset_kv_cache_on_model_state_dict_load = True
    generator.gpu_memory_limit = 0.25
    return config


def _datasets(config):
    rollout = config.rollouter
    return rollout.training_dataloader.dataset, rollout.validation_dataset


def _configure_text_reward(config, *, dataset_path: str):
    from torchtitan_ascend.experiments.rl.examples.alphabet_sort.rubric import (
        AlphabetSortTextReward,
    )

    for dataset in _datasets(config):
        dataset.hf_dataset = dataset_path
        dataset.max_turns = 1
    config.rollouter.worker.rubric.reward_fns = [AlphabetSortTextReward.Config()]
    config.generator.sampling.max_tokens = 24
    config.rollout_recorder.log_tensors = True
    config.rollout_recorder.log_logprobs = True


def set_rl_policy_models(config, build_policy: Callable, *, dp: int = 1) -> None:
    """Configure synchronized trainer and generator policy models for RL."""
    from torchtitan.config.parallelism import ParallelismConfig
    from torchtitan.rl.generator.parallelism import InferenceParallelismConfig

    trainer, generator = config.trainer, config.generator
    seq_len = trainer.training.max_context_length
    trainer.parallelism = ParallelismConfig(
        data_parallel_shard_degree=dp, expert_parallel_degree=dp
    )
    generator.parallelism = InferenceParallelismConfig(
        data_parallel_degree=dp, expert_parallel_degree=dp
    )
    trainer.model = build_policy(seq_len, trainer.parallelism)
    generator.model = build_policy(seq_len, generator.parallelism.to_training())
    trainer.loss.loss_fn.global_vocab_size = trainer.model.vocab_size


def _build_qwen3_policy(seq_len, parallelism, *, flavor="0.6B", num_layers=None):
    from torchtitan.config.transform import LMHeadFP32OutputConverter
    from torchtitan.models.qwen3 import build_model_config

    model = build_model_config(
        flavor,
        seq_len=seq_len,
        attn_backend="varlen",
        parallelism=parallelism,
        converters=[LMHeadFP32OutputConverter.Config()],
    )
    if num_layers is not None:
        if not 1 <= num_layers <= len(model.layers):
            raise ValueError(f"Invalid layer count {num_layers} for Qwen3 {flavor}")
        model.layers = model.layers[:num_layers]
    if flavor == "30B-A3B":
        from torchtitan.config import apply_overrides, OverrideConfig

        from torchtitan_ascend.config import override_target
        from torchtitan_ascend.overrides.common.linear.grouped_linear import (
            npu_grouped_linear,
        )

        apply_overrides(
            OverrideConfig(imports=[override_target(npu_grouped_linear)]), model
        )
    model.local_compile_regions = []
    return model


def _qwen3_moe_checkpoint_options(hf_config):
    """Check that a full or reduced BF16 checkpoint uses the 30B-A3B geometry."""
    expected = {
        "model_type": "qwen3_moe",
        "hidden_size": 2048,
        "vocab_size": 151936,
        "num_attention_heads": 32,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "num_experts": 128,
        "num_experts_per_tok": 8,
        "moe_intermediate_size": 768,
        "decoder_sparse_step": 1,
        "tie_word_embeddings": False,
    }
    for key, value in expected.items():
        if hf_config.get(key) != value:
            raise ValueError(f"Qwen3-30B-A3B requires {key}={value}")
    if hf_config.get("quantization_config") or hf_config.get("mlp_only_layers"):
        raise ValueError("Expected an unquantized, all-MoE Qwen3-30B-A3B checkpoint")
    return {"flavor": "30B-A3B", "num_layers": hf_config["num_hidden_layers"]}


def _qwen3_config(
    trainer_devices,
    generator_devices,
    *,
    hf_assets_path: str,
    dump_folder: str,
    seq_len: int,
    **options,
):
    config = build_ascend_rl_config(
        trainer_devices,
        generator_devices,
        hf_assets_path=hf_assets_path,
        dump_folder=dump_folder,
        seq_len=seq_len,
    )
    set_rl_policy_models(
        config, partial(_build_qwen3_policy, **options), dp=len(trainer_devices)
    )
    config.generator.debug.seed = 100
    config.metrics.enable_tensorboard = True
    return config


def rl_grpo_qwen3_0_6b_ascend():
    """Use the first NPU for training and one generator replica per remaining NPU."""
    trainer, *generators = _parse_npu_devices(_require_env("TITANRL_NPU_DEVICES"))
    if not generators:
        raise ValueError(
            "TITANRL_NPU_DEVICES needs a trainer and at least one generator"
        )
    config = _qwen3_config(
        (trainer,),
        tuple((device,) for device in generators),
        hf_assets_path=_require_env("TITANRL_HF_ASSETS"),
        dump_folder=_require_env("TITANRL_OUTPUT"),
        seq_len=512,
    )
    if dataset_path := os.environ.get("TITANRL_DATASET"):
        for dataset in _datasets(config):
            dataset.hf_dataset = dataset_path
    if os.environ.get("TITANRL_PROFILE") == "1":
        from torchtitan_ascend.overrides.profiler import npu_profiler

        config.trainer.profiler = npu_profiler(
            config.trainer.profiler, enable_profiling=True, start_step=0, end_step=1
        )
    return config


def rl_grpo_qwen3_moe_ep2_ascend():
    """Run the reduced Qwen3-30B-A3B checkpoint with trainer and generator EP2."""
    devices = _parse_npu_devices(_require_env("TITANRL_NPU_DEVICES"))
    if len(devices) != 4:
        raise ValueError("Specify two trainer NPUs followed by two generator NPUs")
    hf_assets_path = _require_env("TITANRL_HF_ASSETS")
    hf_config = Path(hf_assets_path, "config.json")
    options = _qwen3_moe_checkpoint_options(json.loads(hf_config.read_text()))
    config = _qwen3_config(
        devices[:2],
        (devices[2:],),
        hf_assets_path=hf_assets_path,
        dump_folder=_require_env("TITANRL_OUTPUT"),
        seq_len=256,
        **options,
    )
    _configure_text_reward(config, dataset_path=_require_env("TITANRL_DATASET"))
    return config


def rl_grpo_kimi_k3_debug_ascend():
    """Run one text-only GRPO step with the Kimi K3 debug policy."""
    from torchtitan.config import apply_overrides, OverrideConfig
    from torchtitan.config.transform import LMHeadFP32OutputConverter
    from torchtitan.models.kimi_k3.flavors import build_model_config

    from torchtitan_ascend.config import override_target
    from torchtitan_ascend.overrides.common.attention.kda import npu_kda

    def policy_config(seq_len, parallelism):
        model = build_model_config(
            "debugmodel",
            seq_len=seq_len,
            parallelism=parallelism,
            converters=[LMHeadFP32OutputConverter.Config()],
        )
        model.vision_encoder = None
        model.local_compile_regions = []
        return model

    devices = _parse_npu_devices(_require_env("TITANRL_NPU_DEVICES"))
    if len(devices) != 2:
        raise ValueError("Specify one trainer NPU followed by one generator NPU")
    trainer, generator = devices
    config = build_ascend_rl_config(
        (trainer,),
        ((generator,),),
        hf_assets_path=_require_env("TITANRL_HF_ASSETS"),
        dump_folder=_require_env("TITANRL_OUTPUT"),
        seq_len=512,
        steps=1,
        architecture="AscendTorchTitanKimiK3",
        metadata_from_policy=True,
    )
    set_rl_policy_models(config, policy_config)
    trainer_cfg = config.trainer
    trainer_cfg.checkpointer = None
    apply_overrides(
        OverrideConfig(imports=[override_target(npu_kda)]), trainer_cfg.model
    )
    _configure_text_reward(config, dataset_path=_require_env("TITANRL_DATASET"))
    return config


__all__ = [
    "build_ascend_rl_config",
    "rl_grpo_kimi_k3_debug_ascend",
    "rl_grpo_qwen3_0_6b_ascend",
    "rl_grpo_qwen3_moe_ep2_ascend",
    "set_rl_policy_models",
]
