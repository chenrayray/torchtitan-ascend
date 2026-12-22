# SPDX-License-Identifier: BSD-3-Clause
"""HIF8 policy and TorchTitan projection boundaries without NPU kernels."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torchtitan.config.transform import LoRATransform, transform_model_config_
from torchtitan.models.common.feed_forward import DenseFeedForward
from torchtitan.models.common.linear import (
    ColumnParallelLinear,
    GroupedLinear,
    Linear,
    RowParallelLinear,
)
from torchtitan.models.common.moe import RoutedExperts
from torchtitan.models.common.moe.token_dispatcher import LocalTokenDispatcher

from torchtitan_ascend.overrides.quantization import hif8
from torchtitan_ascend.overrides.quantization.hif8 import (
    backend,
    grouped as hif8_grouped,
    linear as hif8_linear,
)


@pytest.fixture
def backend_calls(monkeypatch):
    calls = []

    def linear(input_RI, weight_OI, bias_O, *, config):
        calls.append((input_RI, weight_OI, bias_O, config))
        return F.linear(input_RI, weight_OI, bias_O).to(torch.bfloat16)

    def grouped(input_RI, weight_EOI, offsets_E, *, config, trans_b):
        calls.append((input_RI, weight_EOI, offsets_E, config, trans_b))
        if not input_RI.size(0):
            return (
                input_RI.new_empty((0, weight_EOI.size(1)))
                + input_RI.sum()
                + weight_EOI[:0].sum()
            ).to(torch.bfloat16)
        pieces = []
        start = 0
        for expert, end in enumerate(offsets_E.tolist()):
            pieces.append(F.linear(input_RI[start:end], weight_EOI[expert]))
            start = end
        return torch.cat(pieces).to(torch.bfloat16)

    for implementation in (hif8_linear, hif8_grouped):
        monkeypatch.setattr(
            implementation, "require_device", lambda *_args, **_kwargs: None
        )
    monkeypatch.setattr(
        backend,
        "_load_hif8_backend",
        lambda: (linear, grouped, SimpleNamespace, SimpleNamespace),
    )
    return calls


@pytest.mark.parametrize(
    "linear,num_linears",
    [(Linear, 1), (RowParallelLinear, 1), (ColumnParallelLinear, 2)],
)
def test_native_linear_layout_checkpoint_and_policy(backend_calls, linear, num_linears):
    source = linear.Config(
        in_features=8, out_features=4, num_linears=num_linears, bias=True
    )
    policy = hif8.HIF8Config(
        input_dst_type_max=32.0, weight_dst_type_max=None, grad_dst_type_max=128.0
    )
    converted = hif8.hif8_linear_config(source, quantization=policy)
    assert source.inplace_wgrad_accum and not converted.inplace_wgrad_accum
    assert converted.sharding_config is source.sharding_config
    assert converted.param_init is source.param_init
    native = source.build().to(dtype=torch.bfloat16)
    candidate = converted.build().to(dtype=torch.bfloat16)
    with torch.no_grad():
        native.weight.normal_()
        native.bias.normal_()
    candidate.load_state_dict(native.state_dict(), strict=True)
    assert type(candidate).forward is linear.forward
    input_RI = torch.randn(2, 3, 8, dtype=torch.bfloat16, requires_grad=True)
    output = candidate(input_RI)
    torch.testing.assert_close(output, native(input_RI).to(torch.bfloat16))
    assert output.dtype == torch.bfloat16
    assert output.shape == ((2, 3, 4) if num_linears == 1 else (2, 3, 2, 4))
    assert len(backend_calls) == 1
    observed_input, weight_OI, bias_O, config = backend_calls[0]
    assert observed_input is input_RI
    assert weight_OI.shape == (num_linears * 4, 8)
    assert weight_OI.data_ptr() == candidate.weight.data_ptr()
    assert bias_O.data_ptr() == candidate.bias.data_ptr()
    assert config.input_dst_type_max == 32.0
    assert config.weight_dst_type_max is None
    assert config.grad_dst_type_max == 128.0
    assert config.compute_dtype == torch.bfloat16
    output.sum().backward()
    assert input_RI.grad.shape == input_RI.shape
    assert candidate.weight.grad.shape == candidate.weight.shape
    assert candidate.bias.grad.shape == candidate.bias.shape


@pytest.mark.parametrize("num_rows,offsets", [(6, [2, 2, 6]), (0, [0, 0, 0])])
def test_grouped_forwards_original_operands_and_empty_rows(
    backend_calls, num_rows, offsets
):
    source = (
        GroupedLinear.Config(group_size=3, in_features=8, out_features=4, num_linears=2)
        .build()
        .to(dtype=torch.bfloat16)
    )
    with torch.no_grad():
        source.weight.normal_()
    candidate = (
        hif8.AscendHIF8GroupedLinear.Config(
            group_size=3, in_features=8, out_features=4, num_linears=2
        )
        .build()
        .to(dtype=torch.bfloat16)
    )
    candidate.load_state_dict(source.state_dict(), strict=True)
    input_RI = torch.randn(num_rows, 8, dtype=torch.bfloat16, requires_grad=True)
    offsets_E = torch.tensor(offsets, dtype=torch.int32)
    output_R2O = candidate(input_RI, offsets_E)
    assert output_R2O.shape == (num_rows, 2, 4)
    assert output_R2O.dtype == torch.bfloat16
    assert len(backend_calls) == 1
    observed_input, weight_EOI, observed_offsets, config, trans_b = backend_calls[0]
    assert observed_input is input_RI and observed_offsets is offsets_E
    assert trans_b is True
    assert weight_EOI.shape == (3, 8, 8)
    assert weight_EOI.data_ptr() == candidate.weight.data_ptr()
    assert (
        config.input_dst_type_max,
        config.weight_dst_type_max,
        config.grad_dst_type_max,
    ) == (15.0, 15.0, 224.0)
    assert config.compute_dtype == torch.bfloat16
    output_R2O.sum().backward()
    assert candidate.weight.grad.shape == candidate.weight.shape
    assert torch.count_nonzero(candidate.weight.grad[1]) == 0
    if not num_rows:
        assert torch.count_nonzero(candidate.weight.grad) == 0
        assert input_RI.grad.shape == input_RI.shape


@pytest.mark.parametrize(
    "field,value",
    [
        ("input_dst_type_max", 0.0),
        ("weight_dst_type_max", float("nan")),
        ("grad_dst_type_max", float("inf")),
        ("input_dst_type_max", True),
        ("grad_dst_type_max", -1.0),
        ("weight_dst_type_max", "invalid"),
    ],
)
def test_policy_rejects_invalid_ranges(field, value):
    with pytest.raises(ValueError, match=field):
        hif8.HIF8Config(**{field: value})


@pytest.mark.parametrize(
    "transform", [hif8.HIF8LinearTransform, hif8.HIF8GroupedLinearTransform]
)
@pytest.mark.parametrize("quantization", ["mxfp8", None])
def test_transform_rejects_invalid_policy(transform, quantization):
    with pytest.raises(ValueError, match="quantization must be an HIF8Config"):
        transform(fqns=["w2"], quantization=quantization)


def test_linear_rejects_inplace_weight_gradient_accumulation():
    with pytest.raises(ValueError, match="inplace_wgrad_accum"):
        hif8.AscendHIF8Linear.Config(
            in_features=8, out_features=4, inplace_wgrad_accum=True
        )


def test_transform_rejects_wrong_kind_without_partial_mutation():
    model = RoutedExperts.Config(
        w13=GroupedLinear.Config(
            group_size=2, in_features=8, out_features=4, num_linears=2
        ),
        w2=GroupedLinear.Config(group_size=2, in_features=4, out_features=8),
        token_dispatcher=LocalTokenDispatcher.Config(num_experts=2, top_k=1),
    )
    original_w13 = model.w13
    with pytest.raises(ValueError, match="token_dispatcher"):
        hif8.HIF8GroupedLinearTransform(
            fqns=frozenset({"w13", "token_dispatcher"})
        ).transform(model)
    assert model.w13 is original_w13
    assert type(model.w13) is GroupedLinear.Config


def test_lora_trains_only_adapters_on_quantized_projections(backend_calls):
    config = DenseFeedForward.Config(
        w13=Linear.Config(in_features=8, out_features=4, num_linears=2),
        w2=Linear.Config(in_features=4, out_features=8),
    )
    converted = transform_model_config_(
        config,
        [
            LoRATransform(target_modules=["w13"]),
            hif8.HIF8LinearTransform(fqns=frozenset({"w13", "w2"})),
        ],
    )
    module = converted.build()
    assert isinstance(module.w13, hif8.AscendHIF8Linear)
    assert isinstance(module.w2, hif8.AscendHIF8Linear)
    assert {name for name, p in module.named_parameters() if p.requires_grad} == {
        "w13.lora_a.weight",
        "w13.lora_b.weight",
    }
