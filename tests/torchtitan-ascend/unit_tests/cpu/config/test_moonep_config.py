# SPDX-License-Identifier: BSD-3-Clause
"""MoonEP topology validation before and after automatic DP resolution."""

from dataclasses import replace

import pytest

from torchtitan_ascend import setup

setup()

from torchtitan.config.parallelism import ParallelismConfig

from torchtitan_ascend.overrides.moonep.training import _topology_tokens


@pytest.mark.parametrize("dp_shard", [-1, 2])
def test_auto_and_explicit_dp_have_the_same_token_capacity(dp_shard):
    parallelism = ParallelismConfig(
        data_parallel_shard_degree=dp_shard,
        context_parallel_degree=2,
        expert_parallel_degree=4,
    )
    assert _topology_tokens(parallelism, 2049) == 1025


@pytest.mark.parametrize("dp_shard", [4, 8])
def test_expert_fsdp_does_not_partition_tokens(dp_shard):
    parallelism = ParallelismConfig(
        data_parallel_shard_degree=dp_shard, expert_parallel_degree=2
    )
    assert _topology_tokens(parallelism, 2048) == 2048


def test_fractional_expert_fsdp_is_rejected():
    parallelism = ParallelismConfig(
        data_parallel_shard_degree=3, expert_parallel_degree=2
    )
    with pytest.raises(ValueError, match="divisible by EP"):
        _topology_tokens(parallelism, 2048)


@pytest.mark.parametrize(
    "schedule",
    [
        "1F1B",
        "Interleaved1F1B",
        "GPipe",
    ],
)
@pytest.mark.parametrize("tp,cp", [(1, 1), (1, 2), (1, 4), (2, 1), (2, 2)])
@pytest.mark.parametrize("replicate", [1, 2])
@pytest.mark.parametrize("enable_sp", [False, True])
def test_parallel_recipe_composition(tp, cp, replicate, enable_sp, schedule):
    from torchtitan.components.optim import AdamW, OptimizersContainer
    from torchtitan.config import apply_overrides
    from torchtitan.models.common.attention.kda import KDA

    from torchtitan_ascend.overrides.common.linear.grouped_linear import (
        AscendGroupedLinear,
    )
    from torchtitan_ascend.overrides.moonep.experts import MoonEPRoutedExperts
    from torchtitan_ascend_recipes.models.kimi_k3 import (
        apply_cp_transform,
        kimi_k3_7b_moonep,
    )

    config = kimi_k3_7b_moonep(
        parallelism=ParallelismConfig(
            data_parallel_shard_degree=8,
            expert_parallel_degree=8,
            data_parallel_replicate_degree=replicate,
            enable_sequence_parallel=enable_sp,
            pipeline_parallel_degree=2,
            pipeline_parallel_schedule=schedule,
            num_pp_microbatches=8,
        )
    )
    if tp > 1:
        config.optim.optimizer = OptimizersContainer.Config(
            optimizers=[AdamW.Config(pattern=".*", lr=1e-5)]
        )
    config.parallelism = replace(
        config.parallelism,
        data_parallel_shard_degree=8 // (tp * cp),
        tensor_parallel_degree=tp,
        context_parallel_degree=cp,
    )
    if cp > 1:
        config = apply_cp_transform(config)
    apply_overrides(config.override, config)
    config.__post_init__()
    assert config.dist_moe_runtime is not None
    experts = list(config.model.traverse(MoonEPRoutedExperts.Config))
    assert len(experts) == 12
    assert all(
        type(expert.w13) is type(expert.w2) is AscendGroupedLinear.Config
        for _, expert, *_ in experts
    )
    assert all(
        expert.token_dispatcher.num_max_tokens_per_rank == 2048 // (tp * cp)
        for _, expert, *_ in experts
    )
    assert config.parallelism.data_parallel_replicate_degree == replicate
    assert config.parallelism.pipeline_parallel_degree == 2
    assert config.parallelism.pipeline_parallel_schedule == schedule
    assert config.parallelism.enable_sequence_parallel is enable_sp
    if tp > 1:
        assert isinstance(config.optim.optimizer.optimizers[0], AdamW.Config)
    if cp > 1:
        assert all(
            type(layer.attention.inner_attention).__qualname__
            == "AscendUlyssesInnerKDA.Config"
            for layer in config.model.layers
            if isinstance(layer.attention, KDA.Config)
        )


def test_tp_distmuon_is_rejected():
    from torchtitan_ascend_recipes.models.kimi_k3 import kimi_k3_7b_moonep

    config = kimi_k3_7b_moonep(
        parallelism=ParallelismConfig(
            data_parallel_shard_degree=4,
            expert_parallel_degree=4,
        )
    )
    config.parallelism.data_parallel_shard_degree = 2
    config.parallelism.tensor_parallel_degree = 2
    with pytest.raises(ValueError, match="TP with DistMuon"):
        config.__post_init__()


@pytest.mark.parametrize("virtual_stages_per_rank", [2, 4, 6])
def test_virtual_pipeline_splits_keep_experts_in_every_stage(virtual_stages_per_rank):
    from torchtitan.distributed.pipeline_parallel import (
        _generate_llm_fqn_per_model_part,
    )
    from torchtitan.models.common.moe import RoutedExperts

    from torchtitan_ascend_recipes.models.kimi_k3 import kimi_k3_debugmodel_npu

    model = kimi_k3_debugmodel_npu().model
    num_stages = 2 * virtual_stages_per_rank
    parts = _generate_llm_fqn_per_model_part(num_stages, len(model.layers), 0, 0)
    assert len(parts) == num_stages
    expert_layers = {
        f"layers.{index}"
        for index, layer in enumerate(model.layers)
        if list(layer.traverse(RoutedExperts.Config))
    }
    assert all(expert_layers.intersection(part) for part in parts)


@pytest.mark.parametrize(
    "schedule", ["DualPipeV", "ZBVZeroBubble", "InterleavedZeroBubble"]
)
def test_reject_split_backward(schedule):
    from torchtitan_ascend_recipes.models.kimi_k3 import kimi_k3_7b_moonep

    config = kimi_k3_7b_moonep()
    config.parallelism.pipeline_parallel_degree = 2
    config.parallelism.pipeline_parallel_schedule = schedule
    with pytest.raises(ValueError, match="full backward"):
        config.__post_init__()


def test_moonep_recipe_lists_experts_override_once():
    from torchtitan_ascend.config.override_utils import override_target
    from torchtitan_ascend.overrides.moonep.experts import npu_moonep
    from torchtitan_ascend_recipes.models.kimi_k3 import kimi_k3_7b_moonep

    config = kimi_k3_7b_moonep()
    targets = [
        entry if isinstance(entry, str) else entry[0]
        for entry in config.override.imports
    ]
    assert targets.count(override_target(npu_moonep)) == 1
