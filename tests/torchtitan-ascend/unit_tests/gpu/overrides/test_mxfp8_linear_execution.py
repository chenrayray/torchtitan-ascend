# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from copy import deepcopy

import pytest
import torch
from torch.utils.checkpoint import checkpoint
from torchtitan.models.common.linear import Linear

from torchtitan_ascend.overrides.quantization.mxfp8.linear import mxfp8_linear_config


@pytest.fixture
def device(ascend950):
    return torch.device("npu", torch.npu.current_device())


@pytest.fixture
def linear(device):
    config = mxfp8_linear_config(
        Linear.Config(in_features=128, out_features=96, bias=False)
    )
    projection = config.build().to(device, torch.bfloat16)
    with torch.no_grad():
        projection.weight.normal_(std=0.05)
    return projection


@pytest.fixture
def activation(device, linear):
    return torch.randn(
        64,
        linear.in_features,
        dtype=torch.bfloat16,
        device=device,
        requires_grad=True,
    )


@pytest.mark.parametrize("execution_mode", ["compile", "activation_checkpoint"])
def test_mxfp8_linear_runs_outside_plain_eager(linear, activation, execution_mode):
    eager = deepcopy(linear)
    eager_activation = activation.detach().clone().requires_grad_()
    expected = eager(eager_activation)
    grad_output = torch.randn_like(expected)
    expected.backward(grad_output)

    if execution_mode == "compile":
        with torch._dynamo.config.patch(suppress_errors=False):
            output = torch.compile(linear, fullgraph=True)(activation)
            output.backward(grad_output)
    else:
        output = checkpoint(linear, activation, use_reentrant=False)
        output.backward(grad_output)

    assert output.shape == (64, linear.out_features)
    assert activation.grad is not None
    assert torch.isfinite(activation.grad).all()
    assert type(linear.weight.grad) is torch.Tensor
    assert torch.isfinite(linear.weight.grad).all()
    torch.testing.assert_close(output, expected, rtol=0, atol=0)
    torch.testing.assert_close(activation.grad, eager_activation.grad, rtol=0, atol=0)
    torch.testing.assert_close(linear.weight.grad, eager.weight.grad, rtol=0, atol=0)
