# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# Source: TorchTitan 45e33cd4, torchtitan_recipes/rl/dapo_math.py. See LICENSE.
"""Single-node synchronous Qwen4 GRPO with native vLLM-Ascend rollout."""

import os
from copy import deepcopy

from torchtitan.components.checkpointer import CheckpointManager
from torchtitan.components.loss import ChunkedLossWrapper
from torchtitan.components.optim import (
    Adam,
    AdamW,
    LRSchedulersContainer,
    Optim,
    OptimizersContainer,
)
from torchtitan.config import CommConfig, DebugConfig, derive, TrainingConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.activation_remat import FullActivationRematConfig
from torchtitan.models.common import HiMidLoLinear
from torchtitan.models.common.attention.gdn import GDN
from torchtitan.models.common.norm import GatedRMSNorm
from torchtitan.models.common.param_init import skip_param_init
from torchtitan.rl.controller.controller import (
    AsyncLoopConfig,
    Controller,
    ValidationConfig,
)
from torchtitan.rl.examples.dapo_math import DapoMathEnv
from torchtitan.rl.generator.generator import Generator
from torchtitan.rl.generator.parallelism import InferenceParallelismConfig
from torchtitan.rl.generator.types import SamplingConfig
from torchtitan.rl.observability.metrics import MetricsProcessor
from torchtitan.rl.rollout.advantage import AdvantageEstimator
from torchtitan.rl.rollout.data import IterableRLDataLoader
from torchtitan.rl.rollout.rollouter import Rollouter, RolloutWorker
from torchtitan.rl.rollout.rubric import Rubric
from torchtitan.rl.rollout.token_env import TokenEnv
from torchtitan.rl.trainer.batcher import Batcher
from torchtitan.rl.trainer.losses import GRPOLoss
from torchtitan.rl.trainer.trainer import Trainer
from torchtitan.rl.trainer.training_sample_builder import TrainingSampleBuilder

from torchtitan_ascend.config import override_target
from torchtitan_ascend.experiments.rl.actors.qwen4 import Qwen4ActorSystem
from torchtitan_ascend.experiments.rl.examples.dapo import (
    BoxedInteger,
    CompatTokenizer,
    CONTEXT,
    DapoJSONL,
    HOLDOUT,
    MathChatConfig,
    RESPONSE_LIMIT,
)
from torchtitan_ascend.experiments.rl.generator.vllm.qwen4 import Qwen4VLLMEngine
from torchtitan_ascend.experiments.rl.qwen4_native.consistent import (
    align_model,
    AscendTextPolicy,
)
from torchtitan_ascend.experiments.rl.trainer.losses.grpo import AscendExactGRPO
from torchtitan_ascend.models.qwen4_native import build_model_config, enable_qsa_fusion
from torchtitan_ascend.overrides.common.activation.swiglu import npu_fused_swiglu
from torchtitan_ascend.overrides.qwen4_native import HostVocabAdam
from torchtitan_ascend_recipes.models.qwen4_native import apply_npu_adapter
from torchtitan_ascend_recipes.rl.common import apply_ascend_rl


def _policy(parallelism: ParallelismConfig) -> AscendTextPolicy.Config:
    model = build_model_config(
        "35B-A3B", seq_len=CONTEXT, parallelism=parallelism, indexer_loss=None
    )
    model.local_compile_regions = []
    enable_qsa_fusion(model)
    # HF/DCP or TorchStore supplies these tensors before the first forward.
    # Avoid CPU DTensor rejection sampling and all-gathers on the large weights.
    model.lm_head.param_init = {"weight": skip_param_init}
    model.tok_embeddings.param_init = {"weight": skip_param_init}
    model.lm_head = derive(model.lm_head, HiMidLoLinear.Config)
    for layer in model.layers:
        experts = layer.feed_forward.routed_experts
        for projection in (experts.w13, experts.w2):
            projection.param_init = {"weight": skip_param_init}
        if isinstance(layer.attention, GDN.Config):
            layer.attention.norm = derive(layer.attention.norm, GatedRMSNorm.Config)
    return derive(model, AscendTextPolicy.Config)


def _dapo_math_rollouter(path: str) -> Rollouter.Config:
    return Rollouter.Config(
        training_dataloader=IterableRLDataLoader.Config(
            dataset=DapoJSONL.Config(path=path)
        ),
        validation_dataset=DapoJSONL.Config(path=path, validation=True),
        worker=RolloutWorker.Config(
            message_env=DapoMathEnv.Config(),
            token_env=TokenEnv.Config(max_rollout_tokens=CONTEXT),
            rubric=Rubric.Config(reward_fns=[BoxedInteger.Config()]),
            advantage=AdvantageEstimator.Config(should_std_normalize=True),
        ),
    )


def _policy_optim() -> Optim.Config:
    return Optim.Config(
        optimizer=OptimizersContainer.Config(
            optimizers=[
                derive(
                    Adam.Config(
                        pattern=r"\.ngram_embedding\.weight$",
                        lr=1e-6,
                        weight_decay=0,
                        betas=(0.9, 0.95),
                    ),
                    HostVocabAdam.Config,
                ),
                AdamW.Config(
                    pattern=".*",
                    lr=1e-6,
                    weight_decay=0,
                    betas=(0.9, 0.95),
                    fused=False,
                    foreach=False,
                ),
            ]
        ),
        lr_scheduler=LRSchedulersContainer.Config(warmup_steps=0, min_lr_factor=1.0),
    )


def _qwen4_dapo_math_config(
    *,
    num_steps: int,
    num_prompts: int,
    num_samples_per_prompt: int,
    num_validation_prompts: int,
) -> Controller.Config:
    trainer_devices = (0, 1, 2, 3)
    generator_devices = (4, 5, 6, 7)
    hf_assets_path = os.environ["TITANRL_HF_ASSETS"]
    parallelism = ParallelismConfig(
        data_parallel_shard_degree=len(trainer_devices),
        expert_parallel_degree=len(trainer_devices),
        enable_sequence_parallel=False,
    )
    # TorchStore uses the source layout. Only the trainer needs the aligned
    # operators, and vLLM handles TP partitioning of the generator's weights.
    generator_model = _policy(parallelism)
    trainer_model = align_model(deepcopy(generator_model))
    config = Controller.Config(
        hf_assets_path=hf_assets_path,
        dump_folder=os.environ["TITANRL_OUTPUT"],
        actor_system=Qwen4ActorSystem.Config(
            trainer_devices=trainer_devices, generator_devices=(generator_devices,)
        ),
        num_generators=1,
        async_loop=AsyncLoopConfig(
            num_training_steps=num_steps,
            num_prompts_per_train_step=num_prompts,
            num_samples_per_prompt=num_samples_per_prompt,
            validation=ValidationConfig(steps=num_validation_prompts),
            batcher=Batcher.Config(
                max_num_documents=1,
                per_sample_pad_multiple=CONTEXT,
                training_sample_builder=TrainingSampleBuilder.Config(
                    drop_zero_std_reward_groups=False
                ),
            ),
        ),
        rollouter=_dapo_math_rollouter(os.environ["TITANRL_DATASET"]),
        renderer=MathChatConfig(),
        tokenizer=CompatTokenizer.Config(),
        metrics=MetricsProcessor.Config(enable_tensorboard=True),
        trainer=Trainer.Config(
            model=trainer_model,
            parallelism=parallelism,
            # DCP can leave earlier ranks waiting for large PLE shards on NFS.
            comm=CommConfig(init_timeout_seconds=5400, train_timeout_seconds=5400),
            debug=DebugConfig(distinct_seed_mesh_axes=["dp_shard"]),
            activation_remat=FullActivationRematConfig(),
            training=TrainingConfig(
                steps=num_steps,
                max_context_length=CONTEXT,
                num_tokens_per_microbatch_per_dp_rank=CONTEXT,
                dtype="float32",
                mixed_precision_param="bfloat16",
                mixed_precision_reduce="float32",
                disable_cuda_graphs=True,
                enable_cpu_offload=True,
            ),
            optim=_policy_optim(),
            checkpointer=CheckpointManager.Config(
                initial_load_path=hf_assets_path,
                initial_load_in_hf=True,
                load_only=True,
            ),
            loss=ChunkedLossWrapper.Config(
                num_chunks=8,
                loss_fn=derive(
                    GRPOLoss.Config(
                        global_vocab_size=trainer_model.vocab_size, clip_eps=0.2
                    ),
                    AscendExactGRPO.Config,
                ),
            ),
        ),
        generator=Generator.Config(
            model=generator_model,
            model_dtype="bfloat16",
            parallelism=InferenceParallelismConfig(
                tensor_parallel_degree=len(generator_devices)
            ),
            engine=Qwen4VLLMEngine.Config(),
            checkpointer=None,
            debug=DebugConfig(seed=100),
            gpu_memory_limit=0.5,
            max_num_batched_tokens=8192,
            sampling=SamplingConfig(
                temperature=1.0, max_tokens=RESPONSE_LIMIT, seed=100
            ),
        ),
    )
    apply_ascend_rl(config)
    apply_npu_adapter(config)
    config.override.imports.append(override_target(npu_fused_swiglu))
    return config


def rl_grpo_qwen4_35b_a3b_dapo_math() -> Controller.Config:
    """Train Qwen4-35B-A3B on DAPO-Math for 60 synchronous GRPO steps."""
    return _qwen4_dapo_math_config(
        num_steps=60,
        num_prompts=16,
        num_samples_per_prompt=5,
        num_validation_prompts=HOLDOUT,
    )


def rl_grpo_qwen4_35b_a3b_dapo_math_smoke() -> Controller.Config:
    """Run two Qwen4-35B-A3B GRPO steps to check scoring after a policy update."""
    return _qwen4_dapo_math_config(
        num_steps=2,
        num_prompts=2,
        num_samples_per_prompt=4,
        num_validation_prompts=2,
    )
