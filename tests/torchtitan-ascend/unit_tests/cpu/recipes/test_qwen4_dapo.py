# SPDX-License-Identifier: BSD-3-Clause
"""Load the Qwen4 DAPO-Math recipes without starting any actors."""

import pytest
from torchtitan.config import ConfigLoader


@pytest.mark.parametrize(
    ("name", "steps", "prompts", "samples", "num_validation_prompts"),
    [
        ("rl_grpo_qwen4_35b_a3b_dapo_math", 60, 16, 5, 30),
        ("rl_grpo_qwen4_35b_a3b_dapo_math_smoke", 2, 2, 4, 2),
    ],
)
def test_qwen4_dapo_math(
    monkeypatch, name, steps, prompts, samples, num_validation_prompts
):
    pytest.importorskip("monarch")
    pytest.importorskip("vllm")
    pytest.importorskip("torch_npu")
    from torchtitan.rl.controller.controller import Controller
    from torchtitan.rl.examples.dapo_math import DapoMathSample

    from torchtitan_ascend.experiments.rl.actors.qwen4 import Qwen4ActorSystem
    from torchtitan_ascend.experiments.rl.examples import dapo
    from torchtitan_ascend.experiments.rl.qwen4_native.consistent import AscendTP4MoE
    from torchtitan_ascend.experiments.rl.trainer.losses.grpo import AscendExactGRPO

    monkeypatch.setenv("TITANRL_HF_ASSETS", "/weights")
    monkeypatch.setenv("TITANRL_DATASET", "/dapo.jsonl")
    monkeypatch.setenv("TITANRL_OUTPUT", "/output")
    config = ConfigLoader().load(
        ["--module", "torchtitan_ascend_recipes.rl.qwen4_dapo", "--config", name]
    )
    assert isinstance(config, Controller.Config)
    assert isinstance(config.actor_system, Qwen4ActorSystem.Config)
    assert config.actor_system.trainer_devices == (0, 1, 2, 3)
    assert config.actor_system.generator_devices == ((4, 5, 6, 7),)
    loop = config.async_loop
    assert loop.num_training_steps == config.trainer.training.steps == steps
    assert loop.num_prompts_per_train_step == prompts
    assert loop.num_samples_per_prompt == samples
    assert loop.target_offpolicy_steps == 0
    assert loop.windowed_fifo_batches == 1
    assert not config.generator_router.hot_swap
    assert loop.batcher.max_num_documents == 1
    assert loop.batcher.per_sample_pad_multiple == 3072
    assert not loop.batcher.training_sample_builder.drop_zero_std_reward_groups
    dataset = config.rollouter.training_dataloader.dataset
    assert isinstance(dataset, dapo.DapoJSONL.Config)
    assert dataset.path == "/dapo.jsonl" and not dataset.validation
    assert loop.validation.steps == num_validation_prompts
    train = [DapoMathSample(prompt="train", ground_truth="1")]
    held = [
        DapoMathSample(prompt=str(i), ground_truth=str(i)) for i in range(dapo.HOLDOUT)
    ]
    monkeypatch.setattr(dapo, "read_splits", lambda path, assets: (train, held))
    rollouter = config.rollouter.build()
    for _ in range(2):
        assert (
            rollouter.get_validation_samples(loop.validation.steps)
            == held[:num_validation_prompts]
        )
    assert rollouter.get_training_sample() == (0, train[0])
    assert isinstance(config.trainer.loss.loss_fn, AscendExactGRPO.Config)
    assert config.trainer.checkpointer.initial_load_path == config.hf_assets_path
    assert config.generator.reset_kv_cache_on_model_state_dict_load
    assert config.generator.parallelism.tensor_parallel_degree == 4
    assert isinstance(config.trainer.model.layers[0].feed_forward, AscendTP4MoE.Config)
    assert not isinstance(
        config.generator.model.layers[0].feed_forward, AscendTP4MoE.Config
    )
