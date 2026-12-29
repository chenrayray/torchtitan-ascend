# SPDX-License-Identifier: BSD-3-Clause
"""CPU config and dense-reference contracts, not native quantization validation."""

import copy
import sys
from dataclasses import dataclass, replace
from functools import partial
from importlib import import_module
from types import ModuleType
from unittest.mock import Mock, patch

import pytest
import torch
from torchtitan.config import derive
from torchtitan.config.transform import apply_transforms
from torchtitan.models.base.module import Module
from torchtitan.models.base.sharding import ShardingConfig
from torchtitan.models.common.linear import GroupedLinear
from torchtitan.models.common.moe import RoutedExperts
from torchtitan.models.common.moe.token_dispatcher import LocalTokenDispatcher

from torchtitan_ascend.overrides.moonep.experts import MoonEPRoutedExperts
from torchtitan_ascend.overrides.quantization import w4a8
from torchtitan_ascend.overrides.quantization.w4a8 import (
    backend as w4a8_backend,
    grouped as w4a8_grouped,
)
from torchtitan_ascend_recipes.models.kimi_k3 import (
    kimi_k3_debugmodel_npu,
    kimi_k3_debugmodel_w4a8_npu,
)

PATTERNS = [
    "layers.*.feed_forward.routed_experts.w13",
    "layers.*.feed_forward.routed_experts.w2",
]


def experts_config():
    initializer = {"weight": partial(torch.nn.init.normal_, std=0.02)}
    return RoutedExperts.Config(
        w13=GroupedLinear.Config(
            group_size=3,
            in_features=64,
            out_features=128,
            num_linears=2,
            param_init=initializer,
        ),
        w2=GroupedLinear.Config(
            group_size=3,
            in_features=128,
            out_features=64,
            param_init=initializer,
        ),
        token_dispatcher=LocalTokenDispatcher.Config(num_experts=3, top_k=2),
    )


def dense_backend(*, x, weight, group_list, block_size):
    assert weight.dtype == torch.bfloat16
    assert group_list.dtype in (torch.int32, torch.int64) and block_size == 32
    starts = [0, *group_list.tolist()]
    return torch.cat(
        [x[starts[i] : starts[i + 1]] @ weight[i] for i in range(weight.shape[0])]
    )


def test_kimi_recipe_and_selection_are_isolated_and_device_free():
    with patch.object(
        w4a8_grouped, "load_w4a8_backend", side_effect=AssertionError("backend")
    ), patch.object(
        w4a8_grouped, "require_device", side_effect=AssertionError("device")
    ):
        baseline = kimi_k3_debugmodel_npu()
        qat = kimi_k3_debugmodel_w4a8_npu()
        targets = list(qat.model.traverse(w4a8.W4A8GroupedLinear.Config))
        native = list(baseline.model.traverse(GroupedLinear.Config))
        assert len(targets) == len(native) > 0
        assert all(type(c) is GroupedLinear.Config for _, c, _, _ in native)
        assert {fqn for fqn, *_ in targets} == {fqn for fqn, *_ in native}
        assert type(qat.model.layers[0].feed_forward) is type(
            baseline.model.layers[0].feed_forward
        )
        assert not list(
            qat.model.layers[0].feed_forward.traverse(w4a8.W4A8GroupedLinear.Config)
        )
        selected = apply_transforms(
            baseline,
            [
                w4a8.W4A8QATTransform(
                    include=[PATTERNS[0]],
                    exclude=["layers.1.feed_forward.routed_experts.w13"],
                )
            ],
        )
        selected_targets = list(selected.model.traverse(w4a8.W4A8GroupedLinear.Config))
        assert len(selected_targets) == len(targets) // 2 - 1
        assert all(fqn.endswith(".w13") for fqn, *_ in selected_targets)
        assert not list(baseline.model.traverse(w4a8.W4A8GroupedLinear.Config))
        selected.model.layers[1].feed_forward.routed_experts.w13.param_init.clear()
        assert baseline.model.layers[1].feed_forward.routed_experts.w13.param_init


def test_invalid_selection_and_dimensions_fail_without_mutation():
    config = experts_config()
    for transform in [
        w4a8.W4A8QATTransform(include=[]),
        w4a8.W4A8QATTransform(include=["typo"]),
        w4a8.W4A8QATTransform(include=["w13"], exclude=["w13"]),
        w4a8.W4A8QATTransform(include=["token_dispatcher"]),
    ]:
        with pytest.raises(ValueError):
            transform.transform(config)
        assert type(config.w13) is GroupedLinear.Config
    invalid = replace(
        config,
        w13=replace(config.w13, out_features=32),
        w2=replace(config.w2, in_features=32),
    )
    with pytest.raises(ValueError, match="aligned to 64"):
        w4a8.W4A8QATTransform(include=["w13", "w2"]).transform(invalid)
    assert type(invalid.w13) is GroupedLinear.Config


@pytest.fixture
def mc2_experts():
    parent = import_module("torchtitan_ascend.overrides.common.moe")
    overrides = import_module("torchtitan.config.override")
    target = "torchtitan_ascend.overrides.common.moe.mc2_routed_experts.npu_mc2_routed_experts"
    # Match the profiler CPU fixture: restore module state and override registration.
    with pytest.MonkeyPatch.context() as mp, patch.dict(overrides._REGISTRY):
        overrides._REGISTRY.pop(target, None)
        mp.setitem(sys.modules, "torch_npu", ModuleType("torch_npu"))
        for name in ("mc2_gmm", "permute", "mc2_routed_experts"):
            module_name = f"torchtitan_ascend.overrides.common.moe.{name}"
            mp.setitem(sys.modules, module_name, None)
            del sys.modules[module_name]
            mp.setattr(parent, name, None, raising=False)
        yield import_module(
            "torchtitan_ascend.overrides.common.moe.mc2_routed_experts"
        ).AscendMC2RoutedExperts


@pytest.mark.parametrize("backend", ["mc2", "moonep"])
def test_fused_experts_reject_both_transform_orders(backend, mc2_experts):
    special = mc2_experts if backend == "mc2" else MoonEPRoutedExperts
    source = experts_config()
    transform = w4a8.W4A8QATTransform(include=["w13", "w2"])
    with pytest.raises(ValueError, match="plain RoutedExperts"):
        transform.transform(derive(source, special.Config))
    converted = transform.transform(copy.deepcopy(source))
    message = "plain GroupedLinear" if backend == "mc2" else "cannot use W4A8 QAT"
    with pytest.raises(ValueError, match=message):
        derive(converted, special.Config)


def test_shared_expert_parent_is_rejected():
    @dataclass(kw_only=True, slots=True)
    class SharedConfig(Module.Config):
        experts: list[RoutedExperts.Config]

    shared = experts_config()
    root = SharedConfig(experts=[shared, shared])
    with pytest.raises(ValueError, match="unshared parent config"):
        w4a8.W4A8QATTransform(include=["experts.0.w13"]).transform(root)
    assert type(shared.w13) is GroupedLinear.Config


def test_shared_projection_config_is_split_per_selected_path():
    @dataclass(kw_only=True, slots=True)
    class ExpertsPair(Module.Config):
        first: RoutedExperts.Config
        second: RoutedExperts.Config

    for patterns, selected in [
        (["first.w2"], (True, False)),
        (["first.w2", "second.w2"], (True, True)),
    ]:
        first = experts_config()
        second = replace(first, w13=replace(first.w13))
        assert first.w2 is second.w2
        root = ExpertsPair(first=first, second=second)
        w4a8.W4A8QATTransform(include=patterns).transform(root)
        assert type(first.w2) is (
            w4a8.W4A8GroupedLinear.Config if selected[0] else GroupedLinear.Config
        )
        assert type(second.w2) is (
            w4a8.W4A8GroupedLinear.Config if selected[1] else GroupedLinear.Config
        )
        assert first.w2 is not second.w2


def test_public_backend_is_loaded_and_registered_once():
    with patch(
        "torchtitan_ascend.device.get_device_name", return_value="Ascend910B"
    ), patch.object(w4a8_grouped, "load_w4a8_backend") as loader:
        with pytest.raises(RuntimeError, match="Ascend950"):
            w4a8.W4A8GroupedLinear.Config(
                group_size=3, in_features=64, out_features=64
            ).build()
        loader.assert_not_called()
    public = ModuleType("torchao.w4a8")
    public.w4a8_grouped_mm = Mock()
    public.W4A8GMMFunction = type("W4A8GMMFunction", (torch.autograd.Function,), {})
    w4a8_backend.load_w4a8_backend.cache_clear()
    try:
        with patch.dict(
            sys.modules,
            {
                "torchao": ModuleType("torchao"),
                "torchao.w4a8": public,
                "torchao_ascend": ModuleType("torchao_ascend"),
            },
        ), patch.object(
            w4a8_backend.spmd, "register_local_autograd_function"
        ) as register:
            assert w4a8_backend.load_w4a8_backend() is public.w4a8_grouped_mm
            assert w4a8_backend.load_w4a8_backend() is public.w4a8_grouped_mm
            register.assert_called_once_with(public.W4A8GMMFunction)
    finally:
        w4a8_backend.load_w4a8_backend.cache_clear()


@pytest.mark.parametrize(
    "inputs,outputs,num_linears,rows",
    [
        (64, 128, 2, 5),
        (64, 64, 1, 0),
    ],
)
@pytest.mark.parametrize("weight_dtype", [torch.float32, torch.bfloat16])
def test_projection_layout_initialization_checkpoint_and_gradients(
    inputs, outputs, num_linears, rows, weight_dtype
):
    config = GroupedLinear.Config(
        group_size=3,
        in_features=inputs,
        out_features=outputs,
        num_linears=num_linears,
        param_init={"weight": partial(torch.nn.init.normal_, std=0.02)},
        sharding_config=ShardingConfig(local_spmd=True),
    )
    native = config.build().to(dtype=weight_dtype)
    with patch.object(w4a8_grouped, "require_device") as device, patch.object(
        w4a8_grouped, "load_w4a8_backend", return_value=dense_backend
    ) as loader:
        module = (
            derive(config, w4a8.W4A8GroupedLinear.Config).build().to(dtype=weight_dtype)
        )
        device.assert_called_once_with("Ascend950", feature="W4A8 QAT")
        loader.assert_called_once()
    torch.manual_seed(7)
    native.init_states()
    torch.manual_seed(7)
    module.init_states()
    assert set(module.state_dict()) == set(native.state_dict()) == {"weight"}
    torch.testing.assert_close(module.weight, native.weight, rtol=0, atol=0)
    module.load_state_dict(native.state_dict(), strict=True)
    module.configure_remat_regions(["*.grouped_mm"])
    assert module.remat_region_name("grouped_mm") == native.remat_region_name(
        "grouped_mm"
    )
    assert module._sharding_config.local_spmd
    reference_weight = module.weight.detach().clone().requires_grad_()
    x = torch.randn(rows, inputs, dtype=torch.bfloat16, requires_grad=True)
    reference_x = x.detach().clone().requires_grad_()
    offsets = torch.tensor([2, 2, rows] if rows else [0, 0, 0], dtype=torch.int32)
    with (
        patch.object(
            w4a8_grouped, "load_w4a8_backend", side_effect=AssertionError("hot load")
        ),
        patch.object(
            w4a8_grouped, "require_device", side_effect=AssertionError("hot device")
        ),
        patch.object(module, "_w4a8_grouped_mm", wraps=dense_backend) as backend,
    ):
        actual = module(x, offsets)
    assert backend.call_count == int(rows > 0)
    if rows:
        assert backend.call_args.kwargs["group_list"] is offsets
        backend_weight = backend.call_args.kwargs["weight"]
        assert not backend_weight.is_contiguous()
        if weight_dtype == torch.bfloat16:
            assert backend_weight.data_ptr() == module.weight.data_ptr()
    flat = reference_weight.flatten(1, -2).bfloat16()
    split = 2 if rows else 0
    expected = torch.cat(
        [
            reference_x[:split] @ flat[0].T,
            reference_x[split:split] @ flat[1].T,
            reference_x[split:] @ flat[2].T,
        ]
    ).reshape_as(actual)
    probe = torch.randn_like(actual)
    (actual * probe).sum().backward()
    (expected * probe).sum().backward()
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(x.grad, reference_x.grad)
    torch.testing.assert_close(module.weight.grad, reference_weight.grad)


def test_native_routed_forward_passes_cumulative_offsets_to_both_projections():
    source = experts_config()
    with patch.object(
        RoutedExperts.Config,
        "__post_init__",
        autospec=True,
        side_effect=RoutedExperts.Config.__post_init__,
    ) as validate:
        config = w4a8.W4A8QATTransform(include=["w13", "w2"]).transform(source)
    validate.assert_called_once_with(source)
    calls = []

    def backend(**kwargs):
        calls.append(kwargs["group_list"].clone())
        return dense_backend(**kwargs)

    with patch.object(w4a8_grouped, "require_device"), patch.object(
        w4a8_grouped, "load_w4a8_backend", return_value=backend
    ):
        module = config.build()
    module.init_states()
    x = torch.randn(2, 64, dtype=torch.bfloat16, requires_grad=True)
    scores = torch.full((2, 2), 0.5, requires_grad=True)
    ids = torch.tensor([[0, 2], [2, 0]])
    routing_map = torch.zeros(2, 3, dtype=torch.bool).scatter_(1, ids, True)
    output = module(x, scores, ids, routing_map)
    assert len(calls) == 2
    for offsets in calls:
        torch.testing.assert_close(offsets, torch.tensor([2, 2, 4], dtype=torch.int32))
    output.float().sum().backward()
    assert x.grad is not None and scores.grad is not None
    assert all(p.grad is not None for p in module.parameters())


@pytest.mark.parametrize(
    "physical_eio", [False, True], ids=["native_eoi", "physical_eio"]
)
def test_grouped_mm_uses_local_expert_count_from_sharded_weight(physical_eio):
    backend = Mock(wraps=dense_backend)
    config = GroupedLinear.Config(group_size=64, in_features=64, out_features=64)
    with (
        patch.object(w4a8_grouped, "require_device"),
        patch.object(w4a8_grouped, "load_w4a8_backend", return_value=backend),
    ):
        module = derive(config, w4a8.W4A8GroupedLinear.Config).build()

    x = torch.randn(5, 64, dtype=torch.bfloat16)
    local_weight = torch.randn(32, 64, 64, dtype=torch.bfloat16)
    if physical_eio:
        local_weight = local_weight.transpose(1, 2).contiguous().transpose(1, 2)
    offsets = torch.tensor([2, 2] + [5] * 30, dtype=torch.int32)
    output = module._grouped_mm(input_RI=x, weight_EOI=local_weight, offsets_E=offsets)
    operand = backend.call_args.kwargs["weight"]
    assert operand.data_ptr() == local_weight.data_ptr()
    assert operand.stride() == local_weight.transpose(1, 2).stride()
    assert operand.is_contiguous() == physical_eio
    torch.testing.assert_close(
        output, torch.cat([x[:2] @ local_weight[0].T, x[2:] @ local_weight[2].T])
    )
    with pytest.raises(ValueError, match="end-offset per expert"):
        module._grouped_mm(input_RI=x, weight_EOI=local_weight, offsets_E=offsets[:-1])
    assert backend.call_count == 1
