# SPDX-License-Identifier: BSD-3-Clause
"""Fusion-attention NPU operator seams and NPU numerical references."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch.testing import assert_close

import torchtitan_ascend.overrides.common.attention.fusion_attention as MODULE


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("value_dim", [4, 8])
def test_fusion_mask_and_mla_gradients(monkeypatch, causal, value_dim):
    import torch_npu

    segments = torch.tensor([0, 0, 0, 1, 1, 1, 1])

    def mask(b, h, q, k):
        visible = segments[q] == segments[k]
        return visible & (q >= k) if causal else visible

    calls = []

    def fake(q, k, v, **kwargs):
        calls.append(kwargs)
        return (
            F.scaled_dot_product_attention(
                q, k, v, attn_mask=~kwargs["atten_mask"], scale=kwargs["scale"]
            ),
        )

    monkeypatch.setattr(torch_npu, "npu_fusion_attention", fake)
    torch.manual_seed(42)
    inputs = [torch.randn(7, 2, d, requires_grad=True) for d in (8, 8, value_dim)]
    references = [x.detach().clone().requires_grad_() for x in inputs]
    output = MODULE.fusion_attention(
        inputs[0],
        inputs[1],
        inputs[2],
        SimpleNamespace(mask_mod=mask),
        scale=0.7,
        cpu_offload=False,
    )
    q, k, v = [x.transpose(0, 1).unsqueeze(0) for x in references]
    visible = mask(0, 0, torch.arange(7)[:, None], torch.arange(7)[None, :])
    expected = F.scaled_dot_product_attention(q, k, v, attn_mask=visible, scale=0.7)
    expected = expected.squeeze(0).transpose(0, 1)
    assert_close(output, expected)
    grad = torch.randn_like(output)
    for actual, reference in zip(
        torch.autograd.grad(output, inputs, grad),
        torch.autograd.grad(expected, references, grad),
    ):
        assert_close(actual, reference)
    assert calls[0]["input_layout"] == "BNSD"
    assert calls[0]["keep_prob"] == 1.0
    assert calls[0]["head_num"] == 2


@pytest.mark.parametrize("value_dim", [4, 8])
@pytest.mark.parametrize("requires_grad", [(True, True, True), (False, True, False)])
def test_offload_backward_matches_attention(monkeypatch, value_dim, requires_grad):
    import torch_npu

    forwards, backwards = [], []

    def forward(q, k, v, **kwargs):
        forwards.append(kwargs)
        output = F.scaled_dot_product_attention(
            q, k, v, attn_mask=~kwargs["atten_mask"], scale=kwargs["scale"]
        )
        return output, torch.ones(1), torch.full((1,), 2.0)

    def backward(q, k, v, grad, **kwargs):
        backwards.append(kwargs)
        assert torch.equal(kwargs["softmax_max"], torch.ones(1))
        assert torch.equal(kwargs["softmax_sum"], torch.full((1,), 2.0))
        with torch.enable_grad():
            inputs = [t.detach().requires_grad_() for t in (q, k, v)]
            output = F.scaled_dot_product_attention(
                *inputs, attn_mask=~kwargs["atten_mask"], scale=kwargs["scale_value"]
            )
            assert_close(kwargs["attention_in"], output)
            return torch.autograd.grad(output, inputs, grad)

    monkeypatch.setattr(torch_npu, "npu_fusion_attention", forward)
    monkeypatch.setattr(torch_npu, "npu_fusion_attention_grad", backward)
    inputs = [
        torch.randn(7, 2, d, requires_grad=r)
        for d, r in zip((8, 8, value_dim), requires_grad)
    ]
    references = [t.detach().clone().requires_grad_(t.requires_grad) for t in inputs]
    metadata = SimpleNamespace(mask_mod=lambda b, h, q, k: q >= k)
    actual = MODULE.fusion_attention(
        inputs[0], inputs[1], inputs[2], metadata, scale=0.7
    )
    expected = MODULE.fusion_attention(
        references[0],
        references[1],
        references[2],
        metadata,
        scale=0.7,
        cpu_offload=False,
    )
    assert_close(actual, expected)
    grad = torch.randn_like(actual)
    for _ in range(2):
        for a, b in zip(
            torch.autograd.grad(
                actual, [t for t in inputs if t.requires_grad], grad, retain_graph=True
            ),
            torch.autograd.grad(
                expected,
                [t for t in references if t.requires_grad],
                grad,
                retain_graph=True,
            ),
        ):
            assert_close(a, b)
    assert len(forwards) == 2
    assert len(backwards) == 2
    assert all(call["atten_mask"] is forwards[0]["atten_mask"] for call in backwards)


def test_offload_not_used_without_gradients(monkeypatch):
    import torch_npu

    def forward(q, k, v, **kwargs):
        return (v,)

    monkeypatch.setattr(torch_npu, "npu_fusion_attention", forward)
    metadata = SimpleNamespace(mask_mod=lambda b, h, q, k: q >= k)
    q = torch.randn(7, 2, 8, requires_grad=True)
    with torch.no_grad():
        assert MODULE.fusion_attention(q, q, q, metadata).shape == q.shape


@pytest.mark.npu
def test_fusion_attention_npu_matches_reference():
    import torch_npu  # noqa: F401

    if not torch.npu.is_available():
        pytest.skip("requires an Ascend NPU")
    torch.npu.set_device(0)
    torch.manual_seed(42)
    inputs = [
        torch.randn(7, 2, 8, dtype=torch.bfloat16, device="npu").requires_grad_()
        for _ in range(3)
    ]
    references = [x.detach().cpu().requires_grad_() for x in inputs]
    metadata = SimpleNamespace(mask_mod=lambda b, h, q, k: q >= k)
    actual = MODULE.fusion_attention(*inputs, metadata, cpu_offload=False)
    q, k, v = [x.transpose(0, 1).unsqueeze(0) for x in references]
    visible = torch.arange(7)[:, None] >= torch.arange(7)[None, :]
    expected = F.scaled_dot_product_attention(q, k, v, attn_mask=visible)
    expected = expected.squeeze(0).transpose(0, 1)
    assert_close(actual.cpu(), expected, rtol=0.02, atol=0.02)
    grad = torch.randn_like(actual)
    for got, want in zip(
        torch.autograd.grad(actual, inputs, grad),
        torch.autograd.grad(expected, references, grad.cpu()),
    ):
        assert_close(got.cpu(), want, rtol=0.02, atol=0.02)
