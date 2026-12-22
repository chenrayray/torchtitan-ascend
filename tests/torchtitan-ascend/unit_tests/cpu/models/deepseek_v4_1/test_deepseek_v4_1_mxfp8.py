# SPDX-License-Identifier: BSD-3-Clause
"""Quantization scope and native parameter contracts without NPU kernels."""

import sys

import pytest
import torch
from torchtitan.config.override import apply_overrides
from torchtitan.config.transform import apply_transforms, LoRATransform
from torchtitan.models.common.linear import GroupedLinear, Linear

from torchtitan_ascend.config.override_utils import add_override
from torchtitan_ascend.device import get_device_name
from torchtitan_ascend.overrides.common.linear.grouped_linear import AscendGroupedLinear
from torchtitan_ascend.overrides.deepseek_v4_1.mhc_pre import (
    ascendc_mhc_pre,
    AscendHcPre,
)
from torchtitan_ascend.overrides.quantization.hif8 import (
    AscendHIF8GroupedLinear,
    AscendHIF8Linear,
    HIF8Config,
)
from torchtitan_ascend.overrides.quantization.mxfp8 import linear as mxfp8_linear
from torchtitan_ascend.overrides.quantization.mxfp8.grouped import (
    AscendMXFP8GroupedLinear,
)
from torchtitan_ascend.overrides.quantization.mxfp8.linear import AscendMXFP8Linear
from torchtitan_ascend_recipes.models import deepseek_v4_1 as recipes


@pytest.mark.parametrize(
    "precision,dense_type,grouped_type",
    [
        ("mxfp8", AscendMXFP8Linear.Config, AscendMXFP8GroupedLinear.Config),
        ("hif8", AscendHIF8Linear.Config, AscendHIF8GroupedLinear.Config),
    ],
)
@pytest.mark.parametrize("experts_quantized", [False, True])
@pytest.mark.parametrize("tp,ep", [(1, 1), (2, 2)])
@pytest.mark.parametrize("flavor,num_layers", [("debugmodel", 40), ("stripped", 3)])
def test_recipe_precision_scope(
    monkeypatch,
    precision,
    dense_type,
    grouped_type,
    experts_quantized,
    tp,
    ep,
    flavor,
    num_layers,
):
    # Only operator activation is omitted. Exercise the real recipes, config
    # transform and BF16 expert override; this test does not build NPU modules.
    monkeypatch.setattr(recipes, "npu_changes", lambda config: None)
    monkeypatch.setitem(sys.modules, "torchao_ascend", None)
    device_cache = get_device_name.cache_info()
    factory = getattr(recipes, f"deepseek_v4_1_{flavor}_npu")
    quantized_factory = getattr(recipes, f"deepseek_v4_1_{flavor}_npu_{precision}")
    # Match the AdamW optimizer selected explicitly by the quantized recipes.
    baseline = factory(tp=tp, ep=ep, muon=False)
    config = quantized_factory(
        tp=tp, ep=ep, **{f"experts_in_{precision}": experts_quantized}
    )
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
    assert {name for name, *_ in config.model.traverse(dense_type)} == dense
    assert {name for name, *_ in config.model.traverse(grouped_type)} == (
        experts if experts_quantized else set()
    )
    assert {name for name, *_ in config.model.traverse(AscendGroupedLinear.Config)} == (
        set() if experts_quantized else experts
    )

    assert config.parallelism == baseline.parallelism
    assert config.training == baseline.training
    assert config.debug == baseline.debug
    assert config.optim == baseline.optim
    assert config.dataloader == baseline.dataloader
    assert config.loss == baseline.loss
    assert get_device_name.cache_info() == device_cache
    assert not list(baseline.model.traverse(dense_type))
    assert not list(baseline.model.traverse(grouped_type))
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


def test_lora_freeze_survives_mhc_override(monkeypatch):
    # Keep the real mHC override, without activating unrelated device kernels.
    monkeypatch.setattr(
        recipes, "npu_changes", lambda cfg: add_override(cfg, ascendc_mhc_pre)
    )
    config = recipes.deepseek_v4_1_stripped_npu_mxfp8(experts_in_mxfp8=False)
    target = "layers.0.attention.wo_b"
    adapter = apply_transforms(
        config, [LoRATransform(rank=16, alpha=24.0, target_modules=[target])]
    )

    apply_overrides(config.override, config)
    assert isinstance(config.model.layers[0].hc_attn_pre, AscendHcPre.Config)
    apply_overrides(adapter.override, adapter)
    assert not list(adapter.model.traverse(AscendHcPre.Config))

    monkeypatch.setattr(mxfp8_linear, "require_device", lambda *args, **kwargs: None)
    monkeypatch.setattr(mxfp8_linear, "_load_mxfp8_mm", lambda: None)
    with torch.device("meta"):
        model = adapter.model.build()
    assert {name for name, p in model.named_parameters() if p.requires_grad} == {
        f"{target}.lora_a.weight",
        f"{target}.lora_b.weight",
    }


@pytest.mark.parametrize("precision", ["mxfp8", "hif8"])
def test_stripped_context_length(monkeypatch, precision):
    monkeypatch.setattr(recipes, "npu_changes", lambda config: None)
    factory = getattr(recipes, f"deepseek_v4_1_stripped_npu_{precision}")
    config = factory(seq_len=512)
    assert config.model.max_context_length == config.training.max_context_length == 512
    with pytest.raises(ValueError, match="exceeds max context length"):
        factory(seq_len=8192)


@pytest.mark.parametrize(
    "factory",
    [
        recipes.deepseek_v4_1_debugmodel_npu_hif8,
        recipes.deepseek_v4_1_stripped_npu_hif8,
    ],
)
@pytest.mark.parametrize("quantization", ["mxfp8", None])
def test_hif8_recipe_rejects_invalid_policy(factory, quantization):
    with pytest.raises(ValueError, match="quantization must be an HIF8Config"):
        factory(quantization=quantization)


def test_hif8_recipe_preserves_explicit_ranges(monkeypatch):
    monkeypatch.setattr(recipes, "npu_changes", lambda config: None)
    policy = HIF8Config(
        input_dst_type_max=32.0, weight_dst_type_max=None, grad_dst_type_max=128.0
    )
    config = recipes.deepseek_v4_1_stripped_npu_hif8(quantization=policy)
    for config_type in (AscendHIF8Linear.Config, AscendHIF8GroupedLinear.Config):
        projections = list(config.model.traverse(config_type))
        assert projections
        assert all(
            projection.quantization == policy for _, projection, *_ in projections
        )
