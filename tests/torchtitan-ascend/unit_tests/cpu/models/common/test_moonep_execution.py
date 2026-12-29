# SPDX-License-Identifier: BSD-3-Clause
"""MoonEP execution owns communication resources after model initialization."""

from types import SimpleNamespace
from unittest.mock import call, Mock

import pytest
import torch
from torch.distributed.pipelining.schedules import BACKWARD_WEIGHT

from torchtitan_ascend import setup

setup()

from torchtitan_ascend.overrides.moonep import experts as moonep_experts, training
from torchtitan_ascend.overrides.moonep.experts import (
    MoonEPRoutedExperts,
    MoonEPTokenDispatcher,
)


@pytest.fixture
def layers(monkeypatch):
    group = Mock()
    monkeypatch.setattr(moonep_experts, "spmd_mesh_group", lambda axis: group)
    factory = Mock()
    monkeypatch.setattr(training, "MoonEPRuntime", factory)
    experts = []
    for _ in range(2):
        expert = object.__new__(MoonEPRoutedExperts)
        torch.nn.Module.__init__(expert)
        expert.token_dispatcher = MoonEPTokenDispatcher.Config(
            num_experts=4, top_k=2, hidden_dim=8, num_max_tokens_per_rank=16
        ).build()
        expert.w13 = SimpleNamespace(in_features=8, out_features=12)
        expert.w2 = SimpleNamespace(
            in_features=12, out_features=8, weight=Mock(device=Mock(type="npu"))
        )
        expert._init_self_buffers()
        experts.append(expert)
    factory.assert_not_called()
    assert all(expert.token_dispatcher.ep_group is group for expert in experts)
    return experts, factory


def test_execution_binds_each_local_expert_once_and_detaches_on_close(layers):
    (first, second), factory = layers
    runtime = factory.return_value
    runtime.bind.side_effect = lambda *modules: modules
    execution = training.MoonEPExecution.Config().build(
        model_parts=[first, torch.nn.ModuleList([first, second])], pp_schedule=None
    )
    factory.assert_called_once()
    assert runtime.method_calls == [
        call.allocate(((24, 8), (8, 12))),
        call.bind(first.w13, first.w2),
        call.bind(second.w13, second.w2),
        call.start(),
    ]
    for expert in (first, second):
        assert expert.token_dispatcher.runtime is runtime
        assert expert.weight_projections == (expert.w13, expert.w2)
    execution.close()
    execution.close()
    runtime.close.assert_called_once()
    for expert in (first, second):
        assert expert.token_dispatcher.runtime is None
        assert not expert.weight_projections


def test_execution_rejects_bad_schedule_and_shapes_before_allocation(layers):
    experts, factory = layers
    config = training.MoonEPExecution.Config()
    action = SimpleNamespace(computation_type=BACKWARD_WEIGHT)
    schedule = SimpleNamespace(pipeline_order={0: [None, action]})
    with pytest.raises(ValueError, match="full backward"):
        config.build(model_parts=experts, pp_schedule=schedule)
    experts[1].w13.out_features += 1
    with pytest.raises(ValueError, match="share shapes"):
        config.build(model_parts=experts, pp_schedule=None)
    factory.assert_not_called()


@pytest.mark.parametrize("failure", ["allocate", "bind", "start"])
def test_execution_rolls_back_partial_build(layers, failure):
    experts, factory = layers
    runtime = factory.return_value
    if failure == "allocate":
        runtime.allocate.side_effect = RuntimeError("allocate")
    elif failure == "bind":
        runtime.bind.side_effect = [(1, 2), RuntimeError("bind")]
    else:
        runtime.start.side_effect = RuntimeError("start")
    with pytest.raises(RuntimeError, match=failure):
        training.MoonEPExecution.Config().build(model_parts=experts, pp_schedule=None)
    runtime.close.assert_called_once()
    if failure == "allocate":
        runtime.bind.assert_not_called()
    if failure != "start":
        runtime.start.assert_not_called()
    for expert in experts:
        assert expert.token_dispatcher.runtime is None
        assert not expert.weight_projections
