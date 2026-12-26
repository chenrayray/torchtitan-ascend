# SPDX-License-Identifier: BSD-3-Clause
"""Check masked DSA outputs and gradients on NPU."""

import pytest
import torch


@pytest.mark.npu
def test_masked_dsa_outputs_and_gradients():
    from torchtitan_ascend.overrides.kimi_k3_1.masked_attention import masked_attention

    torch.manual_seed(11)
    t, h = 128, 8
    g = torch.randn(t, h, 128).bfloat16()
    # Two disjoint causal documents and an irregular per-query selection.
    pos = torch.arange(t)
    valid = (pos[:, None] >= pos) & ((pos[:, None] // 64) == (pos // 64))
    valid &= (pos % 3 != 1)[None, :] | torch.eye(t, dtype=torch.bool)
    inp = [torch.randn(t, h, d).bfloat16().requires_grad_() for d in (192, 192, 128)]
    q, k, v = (x.float() for x in inp)
    scale = 192**-0.5
    logits = torch.einsum("thd,shd->hts", q, k) * scale
    prob = logits.masked_fill(~valid, -torch.inf).softmax(-1)
    expected = torch.einsum("hts,shd->thd", prob, v)
    expected_grads = torch.autograd.grad(expected, inp, g.float())
    device_inp = [x.detach().unsqueeze(0).npu().requires_grad_() for x in inp]
    out, maximum, total = masked_attention(*device_inp, (~valid).npu(), scale)
    actual_grads = torch.autograd.grad(out, device_inp, g.unsqueeze(0).npu())
    for actual, ref in zip(
        [out, *actual_grads], [expected, *expected_grads], strict=True
    ):
        torch.testing.assert_close(
            actual[0].cpu().float(), ref.float(), atol=0.025, rtol=0.025
        )
    lse = maximum[0, :, :, 0] + total[0, :, :, 0].log()
    torch.testing.assert_close(
        lse.cpu(),
        logits.masked_fill(~valid, -torch.inf).logsumexp(-1),
        atol=0.012,
        rtol=0.005,
    )
