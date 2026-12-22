# SPDX-License-Identifier: BSD-3-Clause
"""Native Linear shape and parameter contracts for the Ascend adapter."""

import pytest
import torch
import torch.nn.functional as F
from torchtitan.models.common.linear import (
    ColumnParallelLinear,
    Linear,
    RowParallelLinear,
)

from torchtitan_ascend.overrides.quantization.mxfp8 import linear as mxfp8_linear


@pytest.mark.parametrize(
    ("linear", "num_linears"),
    [(Linear, 1), (RowParallelLinear, 1), (ColumnParallelLinear, 2)],
)
def test_mxfp8_uses_native_forward_and_parameter_layout(
    monkeypatch, linear, num_linears
):
    source = linear.Config(
        in_features=64, out_features=32, num_linears=num_linears, bias=True
    )
    converted = mxfp8_linear.mxfp8_linear_config(source)
    assert source.inplace_wgrad_accum
    assert not converted.inplace_wgrad_accum
    assert converted.sharding_config is source.sharding_config
    assert converted.param_init is source.param_init

    operands = []

    def reference(input, *, weight):
        operands.append(weight)
        return F.linear(input, weight)

    monkeypatch.setattr(mxfp8_linear, "require_device", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(mxfp8_linear, "_load_mxfp8_mm", lambda: reference)
    native = source.build()
    candidate = converted.build()
    candidate.load_state_dict(native.state_dict())
    assert type(candidate).forward is linear.forward
    x = torch.randn(2, 3, 64, requires_grad=True)
    y = candidate(x)
    torch.testing.assert_close(y, native(x))
    assert y.shape == ((2, 3, 32) if num_linears == 1 else (2, 3, 2, 32))
    assert len(operands) == 1
    assert operands[0].shape == (num_linears * 32, 64)
    assert operands[0].data_ptr() == candidate.weight.data_ptr()
    y.sum().backward()
    assert candidate.weight.grad.shape == candidate.weight.shape


def test_mxfp8_rejects_unaligned_stacked_projections():
    config = Linear.Config(in_features=64, out_features=16, num_linears=2)
    with pytest.raises(ValueError, match="I/O aligned to 32"):
        mxfp8_linear.mxfp8_linear_config(config)


def test_mxfp8_rejects_inplace_weight_gradient_accumulation():
    with pytest.raises(ValueError, match="inplace_wgrad_accum"):
        mxfp8_linear.AscendMXFP8Linear.Config(
            in_features=64, out_features=64, inplace_wgrad_accum=True
        )
