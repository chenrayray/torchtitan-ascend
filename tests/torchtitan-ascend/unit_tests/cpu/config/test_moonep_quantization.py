# SPDX-License-Identifier: BSD-3-Clause
"""Exercise the Kimi projection transforms before the MoonEP override."""

import json
from dataclasses import replace

import pytest
from torchtitan.config import apply_overrides
from torchtitan.config.override import parse_cli_imports
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.common.linear import GroupedLinear, Linear
from torchtitan.models.common.moe import RoutedExperts
from torchtitan.models.common.moe.token_dispatcher import AllToAllTokenDispatcher

from torchtitan_ascend.config.override_utils import add_override, override_target
from torchtitan_ascend.overrides.deepep import expert_hidden_dim, npu_deepep
from torchtitan_ascend.overrides.moonep.experts import MoonEPRoutedExperts
from torchtitan_ascend.overrides.quantization import W4A8GroupedLinear
from torchtitan_ascend.overrides.quantization.hif8 import (
    AscendHIF8GroupedLinear,
    AscendHIF8Linear,
)
from torchtitan_ascend.overrides.quantization.mxfp8.grouped import (
    AscendMXFP8GroupedLinear,
)
from torchtitan_ascend.overrides.quantization.mxfp8.linear import AscendMXFP8Linear
from torchtitan_ascend_recipes.models import kimi_k3, kimi_k3_1


def _native_config(recipe):
    ep = 8 if recipe is kimi_k3_1.kimi_k3_1_23B_npu else 2
    return recipe(
        parallelism=ParallelismConfig(
            expert_parallel_degree=ep,
            data_parallel_shard_degree=ep,
            enable_sequence_parallel=False,
        )
    )


@pytest.mark.parametrize(
    "recipe, count",
    [
        (kimi_k3.kimi_k3_7b_npu, 12),
        (kimi_k3_1.kimi_k3_1_23B_npu, 7),
    ],
)
@pytest.mark.parametrize(
    "precision, grouped, dense",
    [
        ("mxfp8", AscendMXFP8GroupedLinear, AscendMXFP8Linear),
        ("hifloat8", AscendHIF8GroupedLinear, AscendHIF8Linear),
        ("w4a8", W4A8GroupedLinear, None),
    ],
)
def test_projection_scope(recipe, count, precision, grouped, dense):
    native = _native_config(recipe)
    config = kimi_k3.apply_moonep(
        native, expert_precision=precision, dense=dense is not None
    )
    if recipe is kimi_k3_1.kimi_k3_1_23B_npu:
        kimi_k3_1.apply_npu_fusion(config)
    apply_overrides(config.override, config)
    experts = list(config.model.traverse(MoonEPRoutedExperts.Config))
    assert len(experts) == count
    for _, expert, *_ in experts:
        assert type(expert.w13) is type(expert.w2) is grouped.Config
        assert expert.token_dispatcher.expert_precision == precision
    selected = {"layers.0.feed_forward.w13", "layers.0.feed_forward.w2"} | {
        f"layers.{index}.feed_forward.shared_experts.{field}"
        for index in range(1, count + 1)
        for field in ("w13", "w2")
    }
    if recipe is kimi_k3_1.kimi_k3_1_23B_npu:
        selected.update({"layers.3.attention.wo", "layers.7.attention.wo"})
    if dense is not None:
        assert {n for n, *_ in config.model.traverse(dense.Config)} == selected
    else:
        selected.clear()
    for cls in (Linear.Config, GroupedLinear.Config):
        original = {n: cfg for n, cfg, *_ in native.model.traverse(cls)}
        actual = {n: cfg for n, cfg, *_ in config.model.traverse(cls)}
        assert actual.keys() == original.keys()
        for name, cfg in actual.items():
            assert cfg.sharding_config == original[name].sharding_config
            if cls is Linear.Config and name not in selected:
                assert type(cfg) is type(original[name])


def test_moonep_rejects_inconsistent_projections():
    native = _native_config(kimi_k3.kimi_k3_7b_npu)
    config = kimi_k3.apply_moonep(native, expert_precision="mxfp8")
    _, expert, *_ = next(config.model.traverse(RoutedExperts.Config))
    _, plain, *_ = next(native.model.traverse(RoutedExperts.Config))
    expert.w2 = plain.w2
    with pytest.raises(ValueError, match="both w13 and w2"):
        apply_overrides(config.override, config)
    with pytest.raises(ValueError, match="expert_precision"):
        kimi_k3.apply_moonep(native, expert_precision="fp16")


@pytest.mark.parametrize(
    "recipe", [kimi_k3.kimi_k3_7b_npu, kimi_k3_1.kimi_k3_1_23B_npu]
)
def test_moonep_rejects_w4a8_dense_and_shared_experts(recipe):
    native = _native_config(recipe)
    with pytest.raises(ValueError, match="shared experts.*dense=False"):
        kimi_k3.apply_moonep(native, expert_precision="w4a8", dense=True)


@pytest.mark.parametrize("precision", ["bf16", "mxfp8", "hifloat8", "w4a8"])
@pytest.mark.parametrize("source", ["recipe", "cli"])
def test_moonep_conflicts_with_deepep(precision, source):
    config = _native_config(kimi_k3_1.kimi_k3_1_23B_npu)
    training = config.training
    kwargs = {
        "num_max_tokens_per_rank": training.num_tokens_per_microbatch_per_dp_rank,
        "hidden_dim": expert_hidden_dim(config.model),
    }
    if source == "recipe":
        add_override(config, npu_deepep, kwargs=kwargs)
    config = kimi_k3.apply_moonep(
        config, expert_precision=precision, dense=precision != "w4a8"
    )
    if source == "cli":
        token = f"{override_target(npu_deepep)}={json.dumps(kwargs)}"
        config.override.imports.extend(parse_cli_imports([token]))

    # Config.build() revalidates the combined recipe and CLI options.
    config = replace(config)
    with pytest.raises(ValueError, match="Nested overrides") as exc:
        apply_overrides(config.override, config)
    assert "npu_moonep" in str(exc.value) and "npu_deepep" in str(exc.value)
    _, expert, *_ = next(config.model.traverse(RoutedExperts.Config))
    assert type(expert.token_dispatcher) is AllToAllTokenDispatcher.Config


def test_moonep_uses_revalidated_options():
    config = kimi_k3.apply_moonep(
        _native_config(kimi_k3.kimi_k3_7b_npu), expert_precision="mxfp8"
    )
    settings = replace(config.moonep, tokens_per_rank=4096, trace=True)
    updated = replace(config, moonep=settings)
    assert updated.override.imports != config.override.imports
    apply_overrides(updated.override, updated)
    _, expert, *_ = next(updated.model.traverse(MoonEPRoutedExperts.Config))
    assert expert.token_dispatcher.num_max_tokens_per_rank == 4096
    assert expert.token_dispatcher.trace
    assert expert.token_dispatcher.expert_precision == "mxfp8"
