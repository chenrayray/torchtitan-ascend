# SPDX-License-Identifier: BSD-3-Clause
"""Check TileKernels vision RoPE on shared Q/K views."""

import pytest
import torch
from torchtitan.models.common.rope import ComplexRoPE

from torchtitan_ascend.overrides.tile_rotary_mul import TileVisionRoPE


@pytest.mark.npu
@pytest.mark.usefixtures("tile_kernels")
@pytest.mark.parametrize(
    ("tokens", "heads", "width", "dtype", "with_key", "inverse"),
    [
        (3808, 12, 128, torch.bfloat16, True, True),
        (7, 4, 64, torch.float32, False, False),
    ],
)
def test_tile_interleaved_rope_and_gradients(
    tokens, heads, width, dtype, with_key, inverse
):
    torch.manual_seed(42)
    projection = torch.randn(tokens, 3, heads, width, device="npu", dtype=dtype)
    q, k = (v.detach().requires_grad_() for v in projection.unbind(1)[:2])
    original = projection.clone()
    angles = torch.randn(tokens, 1, width // 2)
    cache = torch.polar(torch.ones_like(angles), angles).npu()
    inputs = (q, k) if with_key else (q,)
    args = (q, k if with_key else None, cache)
    expected = ComplexRoPE.apply_rotary_emb(*args, inverse=inverse)
    actual = TileVisionRoPE.apply_rotary_emb(*args, inverse=inverse)
    if not with_key:
        actual, expected = (actual,), (expected,)
    grads = tuple(torch.randn_like(t) for t in actual)
    reference_grads = torch.autograd.grad(expected, inputs, grads)
    actual_grads = torch.autograd.grad(actual, inputs, grads)
    torch.testing.assert_close(actual, expected, rtol=0.01, atol=0.002)
    torch.testing.assert_close(actual_grads, reference_grads, rtol=0.01, atol=0.002)
    assert torch.equal(projection, original)
