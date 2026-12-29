# SPDX-License-Identifier: BSD-3-Clause
"""Exercise recipe composition and real Turbo checkpointing on CPU."""

from types import SimpleNamespace
from unittest.mock import call, Mock, patch

import pytest
import torch
from torchtitan.config import apply_overrides
from torchtitan.config.loader import ConfigLoader
from torchtitan.models.base.module import Module
from torchtitan.models.common.activation import Sigmoid
from torchtitan.models.common.linear.hi_mid_lo_linear import HiMidLoLinear
from torchtitan.models.common.moe import QuantileBalancedTopKRouter
from torchtitan.trainer import Trainer
from torchtitan_recipes.tests.models.qwen3 import qwen3_moe_debug

from torchtitan_ascend.overrides.memory.op_replay_checkpoint import (
    TurboOpReplayRematConfig,
)
from torchtitan_ascend_recipes.models.op_replay import apply_op_replay


@pytest.fixture
def turbo(monkeypatch):
    pytest.importorskip("fsdp_turbo")
    from fsdp_turbo import fsdp_turbo_config

    monkeypatch.setattr(
        "torchtitan_ascend.overrides.memory.op_replay_checkpoint.get_device_name",
        lambda: "npu",
    )
    return fsdp_turbo_config


def _recipe():
    recipe = qwen3_moe_debug()
    recipe.activation_remat = None
    recipe.model.local_compile.regions = []
    recipe.training.disable_accelerator_graphs = True
    recipe.optim.enable_accelerator_graph = False
    return recipe


def test_cli_override_and_launch_options_stay_on_the_derived_recipe(turbo):
    from torchtitan_ascend.overrides.common.rope import AscendCosSinRoPE

    base = _recipe()
    imports, backend = list(base.override.imports), base.comm.backend
    config = apply_op_replay(
        base, recompute_plan=turbo.RecomputePlanConfig(apply_modules=["layers.0"])
    )
    args = (
        "--module test --config replay --comm-backend fake "
        "--override torchtitan_ascend.overrides.common.rope.npu_rotary_cossin"
    )
    with patch.object(ConfigLoader, "_load_config", return_value=config), patch.object(
        ConfigLoader, "_validate_assets_path"
    ):
        loaded = ConfigLoader().load(args.split())
    apply_overrides(loaded.override, loaded)
    assert loaded.comm.backend == "fake"
    assert isinstance(loaded.model.layers[0].attention.rope, AscendCosSinRoPE.Config)
    assert base.comm.backend == backend and base.override.imports == imports
    assert base.activation_remat is None


def test_pipeline_matches_once_across_local_and_remote_stages(turbo):
    plan = turbo.RecomputePlanConfig(apply_modules=["a", "b.forward", "remote"])
    policy = TurboOpReplayRematConfig(recompute_plan=plan, pipeline_parallel=True)
    stages = [
        torch.nn.ModuleDict({name: torch.nn.Identity()}) for name in ("a", "b", "other")
    ]
    for stage in stages:
        policy.apply(stage)
    with patch("torchtitan.distributed.utils.dist_sum_tensor") as reduce:
        reduce.side_effect = lambda flags, mesh: flags + torch.tensor([0, 0, 1])
        policy.validate_pipeline_targets(Mock(), device=torch.device("cpu"))
        reduce.side_effect = lambda flags, mesh: flags
        with pytest.raises(RuntimeError, match="remote"):
            policy.validate_pipeline_targets(Mock(), device=torch.device("cpu"))


@pytest.mark.parametrize(
    "targets,scope,rate,error",
    [
        ([], {}, 0.0, "recompute"),
        (["0"], {"save_rng": "false"}, 0.0, "save_rng"),
        (["0"], {"quantizer": "unknown"}, 0.0, "quantizer"),
        (["0"], {"fp8_block_size": 0}, 0.0, "fp8_block_size"),
        (["0"], {}, 2.0, "keep_rate"),
    ],
)
def test_invalid_settings_fail_before_cache_creation(
    targets, scope, rate, error, turbo
):
    get_cache = Mock()
    policy = TurboOpReplayRematConfig(
        recompute_plan=turbo.RecomputePlanConfig(apply_modules=targets),
        op_replay_scopes=(turbo.OpReplayScopeConfig(apply_modules=["0"], **scope),),
        swap_plan=turbo.SwapPlanConfig(keep_rate=rate),
        get_replay_cache=get_cache,
        pipeline_parallel=True,
    )
    with pytest.raises(ValueError, match=error):
        policy.apply(torch.nn.Sequential(torch.nn.Identity()))
    get_cache.assert_not_called()


def test_moe_checkpoint_keeps_routing_decisions(turbo):
    router = QuantileBalancedTopKRouter.Config(
        num_experts=4,
        gate=HiMidLoLinear.Config(in_features=4, out_features=4),
        score_func=Sigmoid.Config(),
        top_k=1,
        num_bins=8,
    ).build()
    model = Module()
    model.router = router
    policy = TurboOpReplayRematConfig(
        recompute_plan=turbo.RecomputePlanConfig(apply_modules=["router"]),
    )
    policy.apply(model)
    x = torch.randn(3, 4, requires_grad=True)
    with patch.object(
        router, "_select_experts", wraps=router._select_experts
    ) as select:
        scores, _, _ = router(x, torch.zeros(4))
        scores.sum().backward()
    assert select.call_count == 1
    assert router.tokens_per_expert_E.sum() == 3
    assert router.quantile_balancer.required_bias_histogram_EB.sum() == 12
    assert x.grad is not None


def test_replay_preserves_moonep_recipe(turbo):
    from torchtitan.models.common.moe import RoutedExperts

    from torchtitan_ascend.overrides.moonep.experts import MoonEPRoutedExperts
    from torchtitan_ascend.overrides.moonep.training import MoonEPExecution
    from torchtitan_ascend_recipes.models.kimi_k3 import kimi_k3_7b_moonep

    recipe = kimi_k3_7b_moonep()
    recipe.activation_remat = None
    recipe.model.local_compile.regions = []
    recipe.optim.enable_accelerator_graph = False
    _, expert, *_ = next(iter(recipe.model.traverse(RoutedExperts.Config)))
    dispatcher = expert.token_dispatcher
    config = apply_op_replay(
        recipe, recompute_plan=turbo.RecomputePlanConfig(apply_modules=["layers.0"])
    )
    apply_overrides(config.override, config)
    assert issubclass(type(config)._owner, type(recipe)._owner)
    assert type(config)._owner.engine_cls is type(recipe)._owner.engine_cls
    assert isinstance(config.dist_moe_runtime, MoonEPExecution.Config)
    assert list(config.model.traverse(MoonEPRoutedExperts.Config))
    assert expert.token_dispatcher is dispatcher


@pytest.mark.parametrize("target", ["layer", "layer.forward", "layer.compute"])
@pytest.mark.parametrize("selected", ["retained", "ordinary"])
def test_replay_restores_only_the_selected_subtree(target, selected, turbo):
    import torch_remat as remat

    class Layer(Module):
        def compute(self, x):
            h = self.activation(x)
            y = remat.region(torch.sin, "retained", recompute=False)(h)
            remat.recompute_needs_tensor(y)
            return {"retained": y, "ordinary": h.cos(), "metadata": None}

        def forward(self, x):
            return self.compute(x)

    model, cache = Module(), Mock()
    model.layer, model.sibling = Layer(), Module()
    model.layer.activation = torch.nn.SiLU()
    model.layer._remat_save_patterns = ("*.linear",)
    cache.put.side_effect = lambda tensor, **kwargs: tensor
    cache.pop.side_effect = lambda tensor: tensor
    scope = turbo.OpReplayScopeConfig(
        apply_modules=["layer.activation"],
        cache_ops=["aten.silu.default"],
        save_rng=False,
    )
    policy = TurboOpReplayRematConfig(
        recompute_plan=turbo.RecomputePlanConfig(apply_modules=[target]),
        op_replay_scopes=(scope,),
        get_replay_cache=lambda: cache,
    )
    x = torch.tensor([0.5], requires_grad=True)
    expected = torch.autograd.grad(model.layer(x)[selected].sum(), x)[0]
    policy.apply(model)
    policy.apply(model.layer)
    assert model.layer._remat_module_fqn == "layer"
    assert not model.layer.remat_should_recompute("linear")
    assert model.sibling._remat_module_fqn == ""
    model.layer(x)[selected].sum().backward()
    torch.testing.assert_close(x.grad, expected)
    cache.put.assert_called_once()
    cache.pop.assert_called_once()


@pytest.mark.parametrize("enabled,host", [(False, False), (True, False), (True, True)])
def test_streams_are_shared_but_only_host_vp_requests_gloo(
    enabled, host, monkeypatch, turbo
):
    from torchtitan_ascend.patches.distributed import host_cpu_backend
    from torchtitan_ascend_recipes.models.hy4_flash import hy4_flash_debugmodel
    from torchtitan_ascend_recipes.models.vocab_parallel import apply_vocab_parallel

    init = Mock()
    monkeypatch.setattr(host_cpu_backend, "_enable_host_streams", init)
    monkeypatch.setattr(
        torch.distributed, "get_backend_config", lambda: "cpu:gloo,npu:hccl"
    )
    scope = turbo.OpReplayScopeConfig(apply_modules=["layers.0"], cache_ops=[])
    config = apply_op_replay(
        hy4_flash_debugmodel(),
        recompute_plan=turbo.RecomputePlanConfig(apply_modules=["layers.0"]),
        op_replay_scopes=(scope,) if enabled else (),
    )

    def select_device(engine):
        assert host_cpu_backend.needs_host_gloo(engine.config.comm) is host
        engine.device = SimpleNamespace(type="npu")

    if host:
        config = apply_vocab_parallel(
            config, vocab_parallel_size=2, vp_plan={"host_by_cpu": True}
        )
        apply_overrides(config.override, config)
    wrap = host_cpu_backend._init_runtime_with_host_cpu_backend.__wrapped__
    wrap(select_device)(SimpleNamespace(config=config, model_config=config.model))
    assert not host_cpu_backend.needs_host_gloo(config.comm)
    assert init.call_count == int(enabled or host)


def test_replay_composes_with_recipe_and_releases_on_failure(monkeypatch, turbo):
    events = Mock()
    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.ones(1))], lr=0.1)
    optimizer.register_step_post_hook(lambda *_: events.existing())
    manager = Mock(step_end=events.step_end)
    manager.get_cache.return_value = Mock(
        clear=events.clear, release_empty_slabs=events.release
    )
    monkeypatch.setattr(
        "fsdp_turbo.memory.swap.swap_manager.SwapManager", Mock(return_value=manager)
    )
    monkeypatch.setattr(torch.accelerator, "synchronize", events.synchronize)

    fail = False

    def initialize(self, config):
        self.engine = Mock()
        self.engine.optim.optimizers = optimizer
        config.activation_remat.apply(torch.nn.Sequential(torch.nn.Identity()))
        if fail:
            raise RuntimeError("init failed")

    monkeypatch.setattr(Trainer, "__init__", initialize)
    monkeypatch.setattr(
        Trainer, "close", Mock(side_effect=RuntimeError("close failed"))
    )
    config = apply_op_replay(
        _recipe(),
        recompute_plan=turbo.RecomputePlanConfig(apply_modules=["0"]),
        op_replay_scopes=(
            turbo.OpReplayScopeConfig(apply_modules=["0"], cache_ops=[]),
        ),
    )
    trainer = config.build()
    with pytest.raises(ValueError, match="activation_remat"):
        apply_op_replay(config, recompute_plan=config.activation_remat.recompute_plan)
    optimizer.step()
    assert events.mock_calls == [call.existing(), call.step_end()]
    events.reset_mock()
    with pytest.raises(RuntimeError, match="close failed"):
        trainer.close()
    optimizer.step()
    cleanup = [call.clear(), call.synchronize(), call.release()]
    assert events.mock_calls == [*cleanup, call.existing()]

    events.reset_mock()
    fail = True
    with pytest.raises(RuntimeError, match="init failed"):
        config.build()
    assert events.mock_calls == cleanup
