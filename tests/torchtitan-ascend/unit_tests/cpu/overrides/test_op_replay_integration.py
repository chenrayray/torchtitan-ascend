# SPDX-License-Identifier: BSD-3-Clause
"""CPU assembly and ownership contracts; Turbo resources are test doubles."""

import sys
from types import SimpleNamespace
from unittest.mock import call, Mock

import pytest
import torch
from torchtitan.training_engine import TrainingEngine

from torchtitan_ascend.overrides.memory.op_replay_checkpoint import (
    TurboOpReplayRematConfig,
)
from torchtitan_ascend.overrides.memory.op_replay_training import (
    TurboOpReplayTrainingEngine,
)


@pytest.fixture
def turbo_calls(monkeypatch):
    events = Mock()
    modules = {
        "fsdp_turbo.memory.recompute.recompute": SimpleNamespace(
            recompute_modules=events.recompute
        ),
        "fsdp_turbo.memory.op_replay.op_replay": SimpleNamespace(
            OpReplayScope=SimpleNamespace(
                from_config=lambda cfg: SimpleNamespace(
                    cache_ops=set()
                    if cfg.cache_ops == []
                    else {torch.ops.aten.relu.default}
                )
            ),
            build_op_replay_context_fn=events.context,
        ),
        "fsdp_turbo.memory.swap.quantizer": SimpleNamespace(
            QUANTIZERS=dict(int8_pertoken=None, fp8_blockwise=None),
            Fp8BlockwiseQuantizer=SimpleNamespace(
                name="fp8_blockwise",
                DEFAULT_BLOCK_SIZE=128,
                SUPPORTED_BLOCK_SIZES=(64, 128, 192, 256),
            ),
        ),
        "fsdp_turbo.ops.quantize": SimpleNamespace(
            fp8_payload_quant_supported=lambda: True
        ),
    }
    for module_name, module in modules.items():
        monkeypatch.setitem(sys.modules, module_name, module)
    return events


@pytest.mark.parametrize(
    "enabled,cache_ops",
    [(False, None), (True, None), (True, []), (True, ["aten.relu.default"])],
    ids=["disabled", "default", "empty", "explicit"],
)
def test_checkpoint_assembly(turbo_calls, enabled, cache_ops):
    model, get_replay_cache = torch.nn.Identity(), Mock()
    plan = SimpleNamespace(
        apply_modules=["unmatched.{*}.forward"],
        flatten_inputs=True,
        swap_inputs=False,
        early_stop=False,
    )
    scope = SimpleNamespace(
        name="zone",
        apply_modules=["outside.*"],
        cache_ops=cache_ops,
        save_rng=False,
        quantizer="fp8_blockwise",
        fp8_block_size=64,
    )
    scopes = (scope,) if enabled else ()
    remat = TurboOpReplayRematConfig(
        recompute_plan=plan,
        op_replay_scopes=scopes,
        get_replay_cache=get_replay_cache,
    )
    remat.apply(model)
    args, kwargs = turbo_calls.recompute.call_args
    assert args == (model, plan) and args[1] is plan
    assert kwargs["context_fn_factory"](model) is (
        turbo_calls.context.return_value if scopes else None
    )
    assert kwargs["reject_nested"] is bool(scopes)
    if scopes:
        get_replay_cache.assert_called_once_with()
        assert [entry[0] for entry in turbo_calls.mock_calls] == [
            "context",
            "recompute",
        ]
        assert turbo_calls.context.call_args.args[0] is model
        assert turbo_calls.context.call_args.args[1][0] is scope
        assert (
            turbo_calls.context.call_args.kwargs["op_cache"]
            is get_replay_cache.return_value
        )
    else:
        get_replay_cache.assert_not_called()
        turbo_calls.context.assert_not_called()


@pytest.mark.parametrize(
    "field,value",
    [("save_rng", "false"), ("quantizer", "unknown"), ("fp8_block_size", 0)],
)
def test_invalid_scope_options_fail_before_cache_creation(turbo_calls, field, value):
    scope = SimpleNamespace(
        name=None,
        apply_modules=["outside.*"],
        save_rng=True,
        quantizer=None,
        fp8_block_size=128,
        cache_ops=[],
    )
    setattr(scope, field, value)
    get_replay_cache = Mock()
    remat = TurboOpReplayRematConfig(
        recompute_plan=SimpleNamespace(apply_modules=["0"]),
        op_replay_scopes=(scope,),
        get_replay_cache=get_replay_cache,
    )
    with pytest.raises(ValueError, match=field):
        remat.apply(torch.nn.Identity())
    get_replay_cache.assert_not_called()


def test_model_initialization_restores_config_on_error(monkeypatch):
    engine = object.__new__(TurboOpReplayTrainingEngine)
    engine.device = SimpleNamespace(type="npu")
    engine.model_config = SimpleNamespace(
        local_compile_regions=[], traverse=lambda _: iter(())
    )
    original = engine.config = SimpleNamespace(
        activation_remat=None,
        recompute_plan=SimpleNamespace(apply_modules=["0"], swap_inputs=False),
        op_replay_scopes=(),
    )

    def fail_initialization(self, **kwargs):
        assert self.config is not original
        assert isinstance(self.config.activation_remat, TurboOpReplayRematConfig)
        assert kwargs == dict(hf_assets_path="assets", create_seed_checkpoint=False)
        raise RuntimeError("initialization failed")

    monkeypatch.setattr(TrainingEngine, "_initialize_model", fail_initialization)
    with pytest.raises(RuntimeError, match="initialization failed"):
        engine._initialize_model(hf_assets_path="assets")
    assert engine.config is original and original.activation_remat is None


def test_step_and_exceptional_close_release_cache(monkeypatch):
    engine = object.__new__(TurboOpReplayTrainingEngine)
    device = engine.device = torch.device("cpu")
    engine.num_completed_steps = 2
    events = Mock()
    cache = SimpleNamespace(clear=events.clear, release_empty_slabs=events.release)
    manager = SimpleNamespace(get_cache=Mock(return_value=cache), step_end=events.end)
    engine._swap_manager = manager
    grad_norm = events.optim_step.return_value = torch.tensor(3.0)
    monkeypatch.setattr(TrainingEngine, "optim_step", events.optim_step)
    assert engine.optim_step() is grad_norm
    assert events.mock_calls == [call.optim_step(), call.end()]

    events.reset_mock()
    monkeypatch.setattr(
        TrainingEngine, "close", Mock(side_effect=RuntimeError("close failed"))
    )
    monkeypatch.setattr(torch.accelerator, "synchronize", events.synchronize)
    with pytest.raises(RuntimeError, match="close failed"):
        engine.close()
    assert events.mock_calls == [call.clear(), call.synchronize(device), call.release()]
    assert engine._swap_manager is None
