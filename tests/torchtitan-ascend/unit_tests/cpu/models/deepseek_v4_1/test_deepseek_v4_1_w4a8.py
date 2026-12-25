# SPDX-License-Identifier: BSD-3-Clause
"""DeepSeek W4A8 recipe contracts without native quantization kernels."""

from unittest.mock import patch

import pytest
from torchtitan.components.optim import AdamW
from torchtitan.config import apply_overrides, OverrideConfig
from torchtitan.models.common.linear import GroupedLinear, Linear
from torchtitan.models.common.moe import RoutedExperts
from torchtitan.models.common.moe.token_dispatcher import AllToAllTokenDispatcher

from torchtitan_ascend.config import override_target
from torchtitan_ascend.device import get_device_name
from torchtitan_ascend.overrides.common.linear.grouped_linear import npu_grouped_linear
from torchtitan_ascend.overrides.quantization import w4a8
from torchtitan_ascend.overrides.quantization.w4a8 import grouped as w4a8_grouped
from torchtitan_ascend_recipes.models import deepseek_v4_1 as recipes


@pytest.mark.parametrize(
    "flavor,num_layers,num_experts",
    [("debugmodel", 40, 16), ("stripped", 3, 4)],
)
def test_recipe_quantizes_only_native_routed_projections(
    monkeypatch, flavor, num_layers, num_experts
):
    tp, ep = 2, 2
    # Operator activation requires torch_npu. Keep the actual model builders
    # and transforms, then exercise the ordinary grouped-linear override.
    monkeypatch.setattr(recipes, "npu_changes", lambda config: None)
    baseline_factory = getattr(recipes, f"deepseek_v4_1_{flavor}_npu")
    quantized_factory = getattr(recipes, f"deepseek_v4_1_{flavor}_npu_w4a8")
    device_cache = get_device_name.cache_info()
    with (
        patch.object(
            w4a8_grouped, "load_w4a8_backend", side_effect=AssertionError("backend")
        ),
        patch.object(
            w4a8_grouped, "require_device", side_effect=AssertionError("device")
        ),
    ):
        baseline = baseline_factory(tp=tp, ep=ep, muon=False)
        config = quantized_factory(tp=tp, ep=ep)
        apply_overrides(
            OverrideConfig(imports=[override_target(npu_grouped_linear)]), config
        )

    expected = {
        f"layers.{index}.feed_forward.routed_experts.{projection}"
        for index in range(num_layers)
        for projection in ("w13", "w2")
    }
    assert {
        name for name, *_ in config.model.traverse(w4a8.W4A8GroupedLinear.Config)
    } == expected
    assert not list(baseline.model.traverse(w4a8.W4A8GroupedLinear.Config))
    assert config.parallelism == baseline.parallelism
    assert config.training == baseline.training
    assert config.debug == baseline.debug
    assert config.optim == baseline.optim
    assert config.dataloader == baseline.dataloader
    assert config.loss == baseline.loss
    assert [type(optimizer) for optimizer in config.optim.optimizer.optimizers] == [
        AdamW.Config
    ]
    assert get_device_name.cache_info() == device_cache

    for projection_type in (Linear.Config, GroupedLinear.Config):
        original = {
            name: projection
            for name, projection, *_ in baseline.model.traverse(projection_type)
        }
        for name, projection, *_ in config.model.traverse(projection_type):
            source = original.pop(name)
            assert projection.in_features == source.in_features
            assert projection.out_features == source.out_features
            assert projection.num_linears == source.num_linears
            assert projection.sharding_config == source.sharding_config
            if name in expected:
                assert type(source) is GroupedLinear.Config
                assert type(projection) is w4a8.W4A8GroupedLinear.Config
                assert projection.group_size == source.group_size == num_experts
                assert projection.param_init.keys() == source.param_init.keys()
            else:
                assert type(projection) is type(source)
                assert projection.bias == source.bias
                assert projection.inplace_wgrad_accum == source.inplace_wgrad_accum
        assert not original

    for layer, source_layer in zip(config.model.layers, baseline.model.layers):
        experts = layer.feed_forward.routed_experts
        source = source_layer.feed_forward.routed_experts
        assert type(experts) is type(source) is RoutedExperts.Config
        assert type(experts.token_dispatcher) is AllToAllTokenDispatcher.Config
        assert experts.token_dispatcher == source.token_dispatcher
        assert experts.activation_fn == source.activation_fn
        assert experts.output_postprocess == source.output_postprocess
        assert experts.sharding_config == source.sharding_config
