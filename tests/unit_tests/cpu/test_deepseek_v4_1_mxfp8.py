# SPDX-License-Identifier: Apache-2.0
"""Quantization scope and native parameter contracts without NPU kernels."""

import sys

import pytest
from torchtitan.config.override import apply_overrides
from torchtitan.models.common.linear import GroupedLinear, Linear

from torchtitan_ascend.device import get_device_name
from torchtitan_ascend.overrides.common.linear.grouped_linear import AscendGroupedLinear
from torchtitan_ascend.overrides.quantization.mxfp8_grouped import (
    AscendMXFP8GroupedLinear,
)
from torchtitan_ascend.overrides.quantization.mxfp8_linear import AscendMXFP8Linear
from torchtitan_ascend_recipes.models import deepseek_v4_1 as recipes


@pytest.mark.parametrize("experts_in_mxfp8", [False, True])
@pytest.mark.parametrize("tp,ep", [(1, 1), (2, 2)])
@pytest.mark.parametrize("flavor,num_layers", [("debugmodel", 40), ("stripped", 3)])
def test_recipe_precision_scope(
    monkeypatch, experts_in_mxfp8, tp, ep, flavor, num_layers
):
    # Only operator activation is omitted. Exercise the real recipes, config
    # transform and BF16 expert override; this test does not build NPU modules.
    monkeypatch.setattr(recipes, "npu_changes", lambda config: None)
    monkeypatch.setitem(sys.modules, "torchao_ascend", None)
    device_cache = get_device_name.cache_info()
    factory = getattr(recipes, f"deepseek_v4_1_{flavor}_npu")
    quantized_factory = getattr(recipes, f"deepseek_v4_1_{flavor}_npu_mxfp8")
    # Match the AdamW optimizer selected explicitly by both MXFP8 recipes.
    baseline = factory(tp=tp, ep=ep, muon=False)
    config = quantized_factory(tp=tp, ep=ep, experts_in_mxfp8=experts_in_mxfp8)
    apply_overrides(config.override, config)

    dense = {
        f"layers.{index}.attention.{projection}"
        for index in range(num_layers)
        for projection in ("wq_a", "wq_b", "wkv", "wo_b")
    }
    experts = {
        f"layers.{index}.feed_forward.routed_experts.{projection}"
        for index in range(num_layers)
        for projection in ("w13", "w2")
    }
    assert {
        name for name, *_ in config.model.traverse(AscendMXFP8Linear.Config)
    } == dense
    assert {
        name for name, *_ in config.model.traverse(AscendMXFP8GroupedLinear.Config)
    } == (experts if experts_in_mxfp8 else set())
    assert {name for name, *_ in config.model.traverse(AscendGroupedLinear.Config)} == (
        set() if experts_in_mxfp8 else experts
    )

    assert config.parallelism == baseline.parallelism
    assert config.training == baseline.training
    assert config.debug == baseline.debug
    assert config.optim == baseline.optim
    assert config.dataloader == baseline.dataloader
    assert config.loss == baseline.loss
    assert get_device_name.cache_info() == device_cache
    assert not list(baseline.model.traverse(AscendMXFP8Linear.Config))
    assert not list(baseline.model.traverse(AscendMXFP8GroupedLinear.Config))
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
            if name not in dense | experts:
                assert type(projection) is type(source)
                if isinstance(projection, Linear.Config):
                    assert projection.bias == source.bias
                    assert projection.inplace_wgrad_accum == source.inplace_wgrad_accum
        assert not original


def test_stripped_context_length(monkeypatch):
    monkeypatch.setattr(recipes, "npu_changes", lambda config: None)
    config = recipes.deepseek_v4_1_stripped_npu_mxfp8(seq_len=512)
    assert config.model.max_context_length == config.training.max_context_length == 512
    with pytest.raises(ValueError, match="exceeds max context length"):
        recipes.deepseek_v4_1_stripped_npu_mxfp8(seq_len=8192)
