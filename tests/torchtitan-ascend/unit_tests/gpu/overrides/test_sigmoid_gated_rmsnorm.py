# SPDX-License-Identifier: BSD-3-Clause
"""Check the Ascend Triton sigmoid-gated RMSNorm implementation."""

import pytest
import torch
from torchtitan.models.common import GatedRMSNorm, Sigmoid
from torchtitan.models.common.activation import SiLU

from torchtitan_ascend.overrides.common.sigmoid_gated_rmsnorm import npu_gated_rmsnorm


@pytest.mark.npu
@pytest.mark.usefixtures("ascend950")
@pytest.mark.parametrize("width, rows", [(128, 19), (193, 19), (7168, 3), (7169, 3)])
def test_ascend_sigmoid_gate_partial_tile_and_strided_inputs(width, rows):
    torch.manual_seed(713)
    config = GatedRMSNorm.Config(dim=width, eps=3e-4, activation_fn=Sigmoid.Config())
    model = npu_gated_rmsnorm(config).build().npu()
    torch.nn.init.normal_(model.weight)
    # Two strided views also exercise the final masked tile at width 128.
    pair = torch.randn(rows, 2, width, device="npu", dtype=torch.bfloat16)
    x, gate = (t.detach().requires_grad_() for t in pair.unbind(1))
    actual = model(x, gate)
    expected = (
        torch.nn.functional.rms_norm(x.float(), (width,), model.weight, config.eps)
        * gate.float().sigmoid()
    ).to(x.dtype)
    assert type(actual.grad_fn).__name__ == "SigmoidGatedRMSBackward"
    dy = torch.randn_like(actual)
    inputs = (x, gate, model.weight)
    torch.testing.assert_close(
        (actual, *torch.autograd.grad(actual, inputs, dy)),
        (expected, *torch.autograd.grad(expected, inputs, dy)),
        rtol=0.01,
        atol=0.002,
    )


def test_triton_gated_rmsnorm_rejects_other_activations():
    config = GatedRMSNorm.Config(dim=128, eps=1e-5, activation_fn=SiLU.Config())
    with pytest.raises(ValueError, match="requires sigmoid activation"):
        npu_gated_rmsnorm(config)


@pytest.mark.npu
@pytest.mark.usefixtures("ascend950")
def test_triton_gated_rmsnorm_rejects_unsupported_input_dtype():
    config = GatedRMSNorm.Config(dim=128, eps=1e-5, activation_fn=Sigmoid.Config())
    model = npu_gated_rmsnorm(config).build().npu()
    x = torch.empty(2, 128, device="npu", dtype=torch.float32)
    with pytest.raises(ValueError, match="requires BF16 input and gate"):
        model(x, x)
