# SPDX-License-Identifier: BSD-3-Clause
"""FP32 interleaved RoPE NPU operator seam and NPU numerical references."""

import pytest
import torch
from torch.testing import assert_close

from torchtitan.models.common.rope import ComplexRoPE

import torchtitan_ascend.overrides.rotary_mul as MODULE


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_interleaved_rope_and_gradients(monkeypatch, dtype):
    import torch_npu

    calls = []

    def fake(x, cos, sin, *, rotary_mode):
        calls.append((x.dtype, cos, sin, rotary_mode))
        even, odd = x[..., ::2], x[..., 1::2]
        rotated = torch.stack((-odd, even), dim=-1).flatten(-2)
        return x * cos + rotated * sin

    monkeypatch.setattr(torch_npu, "npu_rotary_mul", fake)
    torch.manual_seed(42)
    # Dyadic values make real and complex CPU multiplication exactly comparable.
    cache = torch.complex(
        torch.randint(-8, 9, (7, 1, 4)) / 8, torch.randint(-8, 9, (7, 1, 4)) / 8
    )
    inputs = [
        (torch.randint(-16, 17, (7, heads, 8)).to(dtype) / 16).requires_grad_()
        for heads in (4, 2)
    ]
    references = [x.detach().clone().requires_grad_() for x in inputs]
    actual = MODULE.rotary_mul(inputs[0], inputs[1], cache)
    expected = ComplexRoPE.apply_rotary_emb(*references, cache)
    for a, b in zip(actual, expected):
        assert_close(a, b, rtol=0, atol=0)
    grads = [torch.randint(-16, 17, x.shape).to(dtype) / 16 for x in actual]
    for a, b in zip(
        torch.autograd.grad(actual, inputs, grads),
        torch.autograd.grad(expected, references, grads),
    ):
        assert_close(a, b, rtol=0, atol=0)
    assert all(c[0] == torch.float32 and c[3] == "interleave" for c in calls)
    assert all(c[1].shape == (7, 1, 8) for c in calls)


@pytest.mark.npu
def test_vision_rope_npu_matches_reference():
    import torch_npu  # noqa: F401

    if not torch.npu.is_available():
        pytest.skip("requires an Ascend NPU")
    torch.npu.set_device(0)
    torch.manual_seed(42)
    cache = torch.polar(torch.ones(7, 1, 4), torch.randn(7, 1, 4))
    inputs = [
        torch.randn(7, heads, 8, dtype=torch.bfloat16, device="npu").requires_grad_()
        for heads in (4, 2)
    ]
    references = [x.detach().cpu().requires_grad_() for x in inputs]
    actual = MODULE.rotary_mul(inputs[0], inputs[1], cache.to("npu"))
    expected = ComplexRoPE.apply_rotary_emb(*references, cache)
    for got, want in zip(actual, expected):
        assert_close(got.cpu(), want, rtol=0.02, atol=0.02)
    grads = [torch.randn_like(x) for x in actual]
    for got, want in zip(
        torch.autograd.grad(actual, inputs, grads),
        torch.autograd.grad(expected, references, [x.cpu() for x in grads]),
    ):
        assert_close(got.cpu(), want, rtol=0.02, atol=0.02)
