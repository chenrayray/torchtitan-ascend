# SPDX-License-Identifier: BSD-3-Clause
"""Check fused convolution/SiLU backward across packed document boundaries."""

import pytest
import torch

from torchtitan_ascend.models.common.linear_attention import causal_conv1d


@pytest.mark.npu
def test_fused_conv_silu_grad():
    torch.manual_seed(17)
    x = torch.randn(128, 256, dtype=torch.bfloat16).npu().requires_grad_()
    weight = (0.1 * torch.randn(256, 1, 4)).bfloat16().npu().requires_grad_()
    dy = torch.randn_like(x)
    offsets = [0, 37, 128]
    reference = causal_conv1d(x, weight, offsets)
    fused = causal_conv1d(x, weight, offsets, fused_silu_grad=True)
    torch.testing.assert_close(fused, reference, rtol=0, atol=0)
    ref_grads = torch.autograd.grad(reference, (x, weight), dy)
    grads = torch.autograd.grad(fused, (x, weight), dy)
    for grad, ref in zip(grads, ref_grads, strict=True):
        torch.testing.assert_close(grad, ref, atol=0.03125, rtol=0.02)
