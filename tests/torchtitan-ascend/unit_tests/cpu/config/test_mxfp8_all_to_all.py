# SPDX-License-Identifier: BSD-3-Clause
"""Check MXFP8 EP transport independently of the model and expert compute."""

import sys
from types import SimpleNamespace

import pytest
from torchtitan.config.override import apply_overrides
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.common.moe import RoutedExperts
from torchtitan.models.common.moe.token_dispatcher import AllToAllTokenDispatcher
from torchtitan_recipes.tests.models.qwen3 import qwen3_moe_debug

from torchtitan_ascend.config.override_utils import add_override
from torchtitan_ascend.overrides.common.moe.token_dispatcher import (
    AscendAllToAllTokenDispatcher,
    npu_token_dispatcher,
)
from torchtitan_ascend_recipes.models import deepseek_v4_1


@pytest.mark.parametrize("model", ["qwen3", "deepseek_v4_1_stripped"])
@pytest.mark.parametrize("fused_permute", [False, True])
def test_mxfp8_all_to_all_override(monkeypatch, model, fused_permute):
    monkeypatch.setitem(sys.modules, "torchao_ascend", None)
    if model == "qwen3":
        config = qwen3_moe_debug(
            parallelism=ParallelismConfig(expert_parallel_degree=2)
        )
    else:
        monkeypatch.setattr(deepseek_v4_1, "npu_changes", lambda config: None)
        config = deepseek_v4_1.deepseek_v4_1_stripped_npu_mxfp8(ep=4)

    original = {
        name: (experts.token_dispatcher, experts.w13, experts.w2)
        for name, experts, *_ in config.model.traverse(RoutedExperts.Config)
    }
    assert original
    add_override(
        config,
        npu_token_dispatcher,
        kwargs={"fused_permute": fused_permute, "mxfp8_all_to_all": True},
    )
    apply_overrides(config.override, config)
    for name, experts, *_ in config.model.traverse(RoutedExperts.Config):
        dispatcher, w13, w2 = original.pop(name)
        assert type(dispatcher) is AllToAllTokenDispatcher.Config
        updated = experts.token_dispatcher
        assert type(updated) is AscendAllToAllTokenDispatcher.Config
        assert updated.fused_permute is fused_permute
        assert updated.mxfp8_all_to_all
        assert (updated.num_experts, updated.top_k) == (
            dispatcher.num_experts,
            dispatcher.top_k,
        )
        assert experts.w13 is w13 and experts.w2 is w2
    assert not original


def test_token_dispatcher_defaults():
    config = npu_token_dispatcher(
        AllToAllTokenDispatcher.Config(num_experts=4, top_k=2)
    )
    assert config.fused_permute
    assert not config.mxfp8_all_to_all


def test_mxfp8_all_to_all_requires_ep(monkeypatch):
    from torchtitan_ascend.overrides.quantization import mxfp8_all_to_all

    monkeypatch.setattr(mxfp8_all_to_all, "MXFP8AllToAll", object)
    dispatcher = npu_token_dispatcher(
        AllToAllTokenDispatcher.Config(num_experts=4, top_k=2),
        mxfp8_all_to_all=True,
    ).build()
    with pytest.raises(ValueError, match="expert_parallel_degree > 1"):
        dispatcher._parallelize(SimpleNamespace(ep_enabled=False))
