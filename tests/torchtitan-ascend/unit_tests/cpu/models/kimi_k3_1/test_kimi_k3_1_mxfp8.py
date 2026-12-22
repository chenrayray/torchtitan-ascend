# SPDX-License-Identifier: BSD-3-Clause

import sys

import pytest
from torchtitan import training_engine
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.common.linear import GroupedLinear, Linear
from torchtitan.models.common.moe.token_dispatcher import AllToAllTokenDispatcher

from torchtitan.observability.metrics import compute_training_performance_metrics
from torchtitan.quantization import utils as quantization_utils

from torchtitan_ascend import setup
from torchtitan_ascend.overrides.common.linear.grouped_linear import AscendGroupedLinear
from torchtitan_ascend.overrides.quantization.mxfp8 import MXFP8LinearTransform
from torchtitan_ascend.overrides.quantization.mxfp8.grouped import (
    AscendMXFP8GroupedLinear,
)
from torchtitan_ascend.overrides.quantization.mxfp8.linear import AscendMXFP8Linear
from torchtitan_ascend_recipes.models.kimi_k3_1 import (
    apply_mxfp8,
    kimi_k3_1_23B_mxfp8_dense_npu,
    kimi_k3_1_23B_mxfp8_moe_npu,
    kimi_k3_1_23B_mxfp8_npu,
    kimi_k3_1_23B_npu,
    kimi_k3_1_23B_w4a8_npu,
    kimi_k3_1_pro_npu,
)


DENSE = {
    "layers.0.feed_forward.w13",
    "layers.0.feed_forward.w2",
    "layers.3.attention.wo",
    "layers.7.attention.wo",
} | {
    f"layers.{index}.feed_forward.shared_experts.{projection}"
    for index in range(1, 8)
    for projection in ("w13", "w2")
}
GROUPED = {
    f"layers.{index}.feed_forward.routed_experts.{projection}"
    for index in range(1, 8)
    for projection in ("w13", "w2")
}


@pytest.mark.parametrize(
    "factory, dense, grouped",
    [
        (kimi_k3_1_23B_mxfp8_dense_npu, DENSE, set()),
        (kimi_k3_1_23B_mxfp8_moe_npu, set(), GROUPED),
        (kimi_k3_1_23B_mxfp8_npu, DENSE, GROUPED),
    ],
)
def test_recipe_scope_without_plugin(factory, dense, grouped, monkeypatch):
    parallelism = ParallelismConfig(
        data_parallel_shard_degree=8,
        expert_parallel_degree=8,
        enable_sequence_parallel=False,
    )
    monkeypatch.setitem(sys.modules, "torchao_ascend", None)
    config = factory()
    baseline = kimi_k3_1_23B_npu(seq_len=2304, parallelism=parallelism)
    assert config.parallelism == parallelism
    assert config.training.dtype == baseline.training.dtype == "bfloat16"
    assert config.training.num_tokens_per_microbatch_per_dp_rank == 2304
    assert type(config.activation_remat) is type(baseline.activation_remat)
    assert {
        name for name, *_ in config.model.traverse(AscendMXFP8Linear.Config)
    } == dense
    assert {
        name for name, *_ in config.model.traverse(AscendMXFP8GroupedLinear.Config)
    } == grouped
    assert not list(baseline.model.traverse(AscendMXFP8Linear.Config))
    assert not list(baseline.model.traverse(AscendMXFP8GroupedLinear.Config))

    for config_type in (Linear.Config, GroupedLinear.Config):
        original_projections = {
            name: node for name, node, *_ in baseline.model.traverse(config_type)
        }
        for name, node, *_ in config.model.traverse(config_type):
            original = original_projections.pop(name)
            assert node.in_features == original.in_features
            assert node.out_features == original.out_features
            assert node.num_linears == original.num_linears
            assert node.sharding_config == original.sharding_config
            if not grouped and name in GROUPED:
                assert type(node) is AscendGroupedLinear.Config
            elif name not in dense | grouped:
                assert type(node) is type(original)
        assert not original_projections
    for _, dispatcher, *_ in config.model.traverse(AllToAllTokenDispatcher.Config):
        assert type(dispatcher) is AllToAllTokenDispatcher.Config
        assert dispatcher.num_experts == 64


def test_apply_mxfp8_uses_the_full_pro_decoder():
    baseline = kimi_k3_1_pro_npu(seq_len=4096)
    config = apply_mxfp8(baseline, dense=True, moe=True)
    assert config.parallelism == baseline.parallelism
    assert config.training.max_context_length == 4096
    dense = {name for name, *_ in config.model.traverse(AscendMXFP8Linear.Config)}
    grouped = {
        name for name, *_ in config.model.traverse(AscendMXFP8GroupedLinear.Config)
    }
    # Pro has 92 MoE blocks after its dense block and ends with a DSA block.
    assert len(dense) == 2 + 92 * 2 + 24
    assert len(grouped) == 92 * 2
    assert "layers.92.attention.wo" in dense
    assert "layers.92.feed_forward.shared_experts.w13" in dense
    assert "layers.92.feed_forward.routed_experts.w2" in grouped
    assert not list(baseline.model.traverse(AscendMXFP8Linear.Config))
    assert not list(baseline.model.traverse(AscendMXFP8GroupedLinear.Config))


@pytest.mark.parametrize(
    ("factory", "quantized"),
    [
        (kimi_k3_1_23B_npu, False),
        (kimi_k3_1_23B_mxfp8_dense_npu, True),
        (kimi_k3_1_23B_mxfp8_moe_npu, True),
        (kimi_k3_1_23B_mxfp8_npu, True),
        (kimi_k3_1_23B_w4a8_npu, True),
    ],
)
def test_recipe_quantization_omits_numeric_mfu(factory, quantized, monkeypatch):
    setup()
    monkeypatch.setitem(sys.modules, "torchao_ascend", None)
    assert training_engine.has_quantization is quantization_utils.has_quantization
    has_quantization = training_engine.has_quantization(factory().model)
    assert has_quantization is quantized

    performance = compute_training_performance_metrics(
        num_tokens=32,
        elapsed_time=1.0,
        non_data_parallel_size=2,
        num_flops_per_token=10**12,
        gpu_peak_flops=486e12,
        has_quantization=has_quantization,
    )
    assert performance["tokens_per_second"] == 16.0
    assert performance["tflops"] == 16.0
    if quantized:
        assert "mfu_percent" not in performance
    else:
        assert performance["mfu_percent"] == pytest.approx(100 * 16 / 486)


def test_transform_rejects_wrong_projection_kind_without_partial_mutation():
    model = kimi_k3_1_23B_npu(seq_len=2304).model
    expert = "layers.1.feed_forward.routed_experts.w2"
    transform = MXFP8LinearTransform(
        fqns=frozenset({"layers.0.feed_forward.w2", expert})
    )
    with pytest.raises(ValueError, match=expert):
        transform.transform(model)
    assert not list(model.traverse(AscendMXFP8Linear.Config))
