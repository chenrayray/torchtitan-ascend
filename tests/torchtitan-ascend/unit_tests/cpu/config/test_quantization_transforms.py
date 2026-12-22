# SPDX-License-Identifier: BSD-3-Clause
"""Compose Ascend projections with TorchTitan's LoRA and Async TP transforms."""

from copy import deepcopy

import pytest
from torchtitan.config.transform import (
    apply_transforms,
    AsyncTensorParallelTransform,
    LoRATransform,
    transform_model_config_,
)
from torchtitan.models.base.module import Module
from torchtitan.models.common.feed_forward import DenseFeedForward
from torchtitan.models.common.linear import (
    ColumnParallelLinear,
    GroupedLinear,
    Linear,
    RowParallelLinear,
)
from torchtitan.models.common.linear.async_linear import (
    AsyncColumnParallelLinear,
    AsyncRowParallelLinear,
)
from torchtitan.models.common.lora import get_lora_grouped_linear, get_lora_linear

from torchtitan_ascend.overrides.quantization import (
    HIF8Config,
    HIF8GroupedLinearTransform,
    HIF8LinearTransform,
    MXFP8GroupedLinearTransform,
    MXFP8LinearTransform,
    W4A8GroupedLinear,
    W4A8QATTransform,
)
from torchtitan_ascend.overrides.quantization.hif8 import (
    AscendHIF8GroupedLinear,
    AscendHIF8Linear,
)
from torchtitan_ascend.overrides.quantization.mxfp8.grouped import (
    AscendMXFP8GroupedLinear,
)
from torchtitan_ascend.overrides.quantization.mxfp8.linear import AscendMXFP8Linear
from torchtitan_ascend_recipes.models.kimi_k3_1 import kimi_k3_1_23B_npu

DENSE = "layers.0.feed_forward.w2"
GROUPED = "layers.1.feed_forward.routed_experts.w2"


@pytest.fixture(scope="module")
def source():
    return kimi_k3_1_23B_npu(seq_len=2304)


def projection(config, name):
    return next(
        node
        for fqn, node, *_ in config.model.traverse(Module.Config, recurse=True)
        if fqn == name
    )


def assert_lora_targets(result, quantized, target, frozen, lora):
    base = projection(quantized, target)
    factory = (
        get_lora_grouped_linear
        if isinstance(base, GroupedLinear.Config)
        else get_lora_linear
    )
    adapter = projection(result, target)
    assert type(adapter) is factory(base._owner).Config
    assert (adapter.rank, adapter.alpha) == (lora.rank, lora.alpha)

    original = projection(quantized, frozen)
    frozen_config = projection(result, frozen)
    assert frozen_config._owner is original._owner
    assert type(frozen_config).build is not type(original).build


@pytest.mark.parametrize(
    "quantize,name,implementation",
    [
        (MXFP8LinearTransform(fqns=frozenset({DENSE})), DENSE, AscendMXFP8Linear),
        (HIF8LinearTransform(fqns=frozenset({DENSE})), DENSE, AscendHIF8Linear),
        (
            MXFP8GroupedLinearTransform(fqns=frozenset({GROUPED})),
            GROUPED,
            AscendMXFP8GroupedLinear,
        ),
        (
            HIF8GroupedLinearTransform(fqns=frozenset({GROUPED})),
            GROUPED,
            AscendHIF8GroupedLinear,
        ),
        (W4A8QATTransform(include=[GROUPED]), GROUPED, W4A8GroupedLinear),
    ],
)
@pytest.mark.parametrize("adapt_selected", [True, False])
def test_quantization_and_lora(source, quantize, name, implementation, adapt_selected):
    other = GROUPED if name == DENSE else DENSE
    target, frozen = (name, other) if adapt_selected else (other, name)
    lora = LoRATransform(rank=16, alpha=24.0, target_modules=[target])
    original = projection(source, name)
    quantized = apply_transforms(source, [quantize])
    base = projection(quantized, name)
    assert isinstance(base, implementation.Config)
    assert issubclass(base._owner, original._owner)
    assert type(projection(quantized, other)) is type(projection(source, other))

    expected = apply_transforms(quantized, [lora])
    assert_lora_targets(expected, quantized, target, frozen, lora)
    for transforms in ([lora, quantize], [quantize, lora]):
        result = apply_transforms(source, transforms)
        assert_lora_targets(result, quantized, target, frozen, lora)
        actual = projection(result, name)
        assert type(actual) is type(projection(expected, name))
        assert actual.sharding_config == original.sharding_config

    adapted = apply_transforms(source, [lora])
    with pytest.raises(ValueError, match=rf"{name}: .*apply_transforms"):
        apply_transforms(adapted, [quantize])
    assert projection(source, name) is original
    assert type(original) is original._owner.Config


@pytest.mark.parametrize(
    "transform,implementation",
    [
        (MXFP8GroupedLinearTransform, AscendMXFP8GroupedLinear),
        (HIF8GroupedLinearTransform, AscendHIF8GroupedLinear),
        (W4A8QATTransform, W4A8GroupedLinear),
    ],
)
@pytest.mark.parametrize("quantize_both", [False, True])
def test_shared_expert_projection_is_split_before_lora(
    source, transform, implementation, quantize_both
):
    config = deepcopy(source)
    other = "layers.2.feed_forward.routed_experts.w2"
    layers = config.model.layers
    layers[2].feed_forward.routed_experts.w2 = layers[1].feed_forward.routed_experts.w2
    lora = LoRATransform(rank=16, alpha=24.0, target_modules=[GROUPED])
    with pytest.raises(ValueError, match="inconsistent LoRA decisions"):
        apply_transforms(config, [lora])

    selected = [GROUPED, other] if quantize_both else [GROUPED]
    quantize = (
        transform(include=selected)
        if transform is W4A8QATTransform
        else transform(fqns=selected)
    )
    quantized = apply_transforms(config, [quantize])
    first, second = projection(quantized, GROUPED), projection(quantized, other)
    assert first is not second
    assert type(first) is implementation.Config
    assert type(second) is (
        implementation.Config if quantize_both else GroupedLinear.Config
    )
    for transforms in ([lora, quantize], [quantize, lora]):
        result = apply_transforms(config, transforms)
        assert_lora_targets(result, quantized, GROUPED, other, lora)
    assert projection(config, GROUPED) is projection(config, other)


@pytest.mark.parametrize("transform", [MXFP8LinearTransform, HIF8LinearTransform])
def test_frozen_tp_projection_rejected_before_mutation(source, transform):
    model = apply_transforms(source, [LoRATransform(target_modules=[GROUPED])]).model
    ff = model.layers[0].feed_forward
    native = source.model.layers[0].feed_forward
    assert type(native.w13) is ColumnParallelLinear.Config
    assert type(native.w2) is RowParallelLinear.Config
    # A valid first selection must remain intact when the next one is frozen.
    ff.w13 = native.w13
    quantize = transform(fqns=frozenset({"w13", "w2"}))
    with pytest.raises(ValueError, match="w2: .*apply_transforms"):
        quantize.transform(ff)
    assert ff.w13 is native.w13


@pytest.fixture
def async_tp():
    return AsyncTensorParallelTransform(
        enable_sequence_parallel=True, disable_inplace_wgrad_accum=True
    )


@pytest.mark.parametrize("linear", [MXFP8LinearTransform, HIF8LinearTransform])
def test_dense_conflict_precedes_any_replacement(source, async_tp, linear):
    dense = linear(fqns=frozenset({DENSE}))
    grouped = MXFP8GroupedLinearTransform(fqns=frozenset({GROUPED}))
    for pair in ([dense, async_tp], [async_tp, dense]):
        model = deepcopy(source.model)
        ff = model.layers[0].feed_forward
        experts = model.layers[1].feed_forward.routed_experts
        original = ff.w13, ff.w2, experts.w2
        with pytest.raises(ValueError, match="cannot be combined"):
            transform_model_config_(model, [grouped, *pair])
        assert ff.w13 is original[0]
        assert ff.w2 is original[1]
        assert experts.w2 is original[2]

    # Conflict detection depends on the transform types, even without TP layers.
    plain = DenseFeedForward.Config(
        w13=Linear.Config(in_features=64, out_features=64, num_linears=2),
        w2=Linear.Config(in_features=64, out_features=64),
    )
    with pytest.raises(ValueError, match="cannot be combined"):
        transform_model_config_(plain, [linear(fqns=frozenset({"w2"})), async_tp])


@pytest.mark.parametrize(
    "linear,grouped,dense_type,grouped_type",
    [
        (
            MXFP8LinearTransform,
            MXFP8GroupedLinearTransform,
            AscendMXFP8Linear.Config,
            AscendMXFP8GroupedLinear.Config,
        ),
        (
            HIF8LinearTransform,
            HIF8GroupedLinearTransform,
            AscendHIF8Linear.Config,
            AscendHIF8GroupedLinear.Config,
        ),
    ],
)
def test_list_selects_only_named_projections(
    source, linear, grouped, dense_type, grouped_type
):
    result = apply_transforms(
        source, [linear(fqns=[DENSE, DENSE]), grouped(fqns=[GROUPED])]
    )
    assert [name for name, *_ in result.model.traverse(dense_type)] == [DENSE]
    assert [name for name, *_ in result.model.traverse(grouped_type)] == [GROUPED]


@pytest.mark.parametrize(
    "fqns", [frozenset(), frozenset({DENSE, "missing"}), [], [DENSE, "w2"]]
)
def test_invalid_selection_is_rejected_before_replacement(source, fqns):
    model = deepcopy(source.model)
    ff = model.layers[0].feed_forward
    original = ff.w2
    with pytest.raises(ValueError, match="at least one projection|not found"):
        MXFP8LinearTransform(fqns=fqns).transform(model)
    assert ff.w2 is original


@pytest.mark.parametrize("fqns", [DENSE, [DENSE, ""], iter([DENSE])])
def test_invalid_projection_names(source, fqns):
    with pytest.raises(ValueError, match="fqns"):
        apply_transforms(source, [MXFP8LinearTransform(fqns=fqns)])


def test_bad_second_selection_leaves_input_intact(source):
    dense = MXFP8LinearTransform(fqns=frozenset({DENSE}))
    grouped = MXFP8GroupedLinearTransform(fqns=frozenset({DENSE}))
    original = projection(source, DENSE)
    with pytest.raises(ValueError, match=DENSE):
        apply_transforms(source, [dense, grouped])
    assert projection(source, DENSE) is original


@pytest.mark.parametrize(
    "quantize,implementation",
    [
        (
            MXFP8GroupedLinearTransform(fqns=frozenset({GROUPED})),
            AscendMXFP8GroupedLinear,
        ),
        (
            HIF8GroupedLinearTransform(fqns=frozenset({GROUPED})),
            AscendHIF8GroupedLinear,
        ),
        (W4A8QATTransform(include=[GROUPED]), W4A8GroupedLinear),
    ],
)
def test_grouped_preserves_async_tp(source, async_tp, quantize, implementation):
    for transforms in ([async_tp, quantize], [quantize, async_tp]):
        result = apply_transforms(source, transforms)
        ff = result.model.layers[0].feed_forward
        assert ff.w13._owner is AsyncColumnParallelLinear
        assert ff.w2._owner is AsyncRowParallelLinear
        assert projection(result, GROUPED)._owner is implementation


def test_split_hif8_preserves_policy_and_lora(source):
    policy = HIF8Config(input_dst_type_max=12.0, weight_dst_type_max=None)
    dense = HIF8LinearTransform(fqns=frozenset({DENSE}), quantization=policy)
    grouped = HIF8GroupedLinearTransform(fqns=frozenset({GROUPED}), quantization=policy)
    lora = LoRATransform(rank=16, alpha=24.0, target_modules=[DENSE, GROUPED])
    result = apply_transforms(source, [lora, grouped, dense])
    for name in (DENSE, GROUPED):
        adapter = projection(result, name)
        assert adapter.quantization == policy
        assert (adapter.rank, adapter.alpha) == (16, 24.0)
