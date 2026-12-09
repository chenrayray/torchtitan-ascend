# SPDX-License-Identifier: Apache-2.0
"""CPU mask/API contracts; NPU accuracy requires the integration runs."""

from types import SimpleNamespace

import torch
from torch.nn.attention.flex_attention import create_block_mask, create_mask

import torchtitan_ascend.overrides.common.attention.fusion_attention as MODULE


def test_cpu_fallback_with_score_mod_and_lse(monkeypatch):
    def cpu_attention(
        q, k, v, *, score_mod, block_mask, scale, enable_gqa, return_aux, kernel_options
    ):
        assert score_mod is kwargs["score_mod"]
        assert block_mask is metadata
        assert not enable_gqa
        assert return_aux.lse
        scores = (q @ k.transpose(-2, -1)) * (
            q.shape[-1] ** -0.5 if scale is None else scale
        )
        b, h, qi, ki = torch.meshgrid(
            *[torch.arange(size) for size in scores.shape], indexing="ij"
        )
        scores = score_mod(scores, b, h, qi, ki)
        visible = create_mask(
            block_mask.mask_mod, *scores.shape[:2], *scores.shape[2:], device="cpu"
        )
        scores = scores.masked_fill(~visible, -float("inf"))
        return scores.softmax(-1) @ v, SimpleNamespace(lse=scores.logsumexp(-1))

    monkeypatch.setattr(MODULE.FlexInnerAttention, "_compiled_flex_attn", cpu_attention)
    base = MODULE.FlexInnerAttention(MODULE.FlexInnerAttention.Config())
    fused = MODULE.AscendFlexInnerAttention(MODULE.AscendFlexInnerAttention.Config())
    metadata = create_block_mask(lambda b, h, q, k: q >= k, 1, None, 7, 7, device="cpu")
    inputs = [torch.randn(7, 2, 8, requires_grad=True) for _ in range(3)]
    kwargs = dict(
        attention_metadata=metadata,
        score_mod=lambda score, b, h, q, k: score * 0.5,
        out_transform=lambda out, lse: out * lse.sigmoid().unsqueeze(-1),
    )
    actual, expected = fused(*inputs, **kwargs), base(*inputs, **kwargs)
    assert torch.equal(actual, expected)
    for a, b in zip(
        torch.autograd.grad(actual.sum(), inputs),
        torch.autograd.grad(expected.sum(), inputs),
    ):
        assert torch.equal(a, b)


def test_mask_cache_separates_documents_and_shapes(monkeypatch):
    calls = []
    original = MODULE.create_mask

    def create(*args, **kwargs):
        calls.append(args)
        return original(*args, **kwargs)

    monkeypatch.setattr(MODULE, "create_mask", create)
    q = torch.empty(7, 2, 8)
    metadata = SimpleNamespace(mask_mod=lambda b, h, q, k: q >= k)
    mask = MODULE._get_attn_mask(metadata, q, q)
    assert MODULE._get_attn_mask(metadata, q, q) is mask
    assert len(calls) == 1
    other = SimpleNamespace(mask_mod=lambda b, h, q, k: q == k)
    assert not torch.equal(MODULE._get_attn_mask(other, q, q), mask)
    assert MODULE._get_attn_mask(metadata, q[:4], q).shape == (1, 2, 4, 7)
    assert MODULE._get_attn_mask(metadata, q[:, :1], q).shape == (1, 1, 7, 7)
    metadata.mask_mod = other.mask_mod
    assert torch.equal(
        MODULE._get_attn_mask(metadata, q, q), MODULE._get_attn_mask(other, q, q)
    )
    assert len(calls) == 5


def test_mask_cache_released_with_metadata():
    import gc
    import weakref

    metadata = create_block_mask(lambda b, h, q, k: q >= k, 1, 2, 7, 7, device="cpu")
    q = torch.empty(7, 2, 8)
    mask_ref = weakref.ref(MODULE._get_attn_mask(metadata, q, q))
    assert mask_ref() is not None
    del metadata
    gc.collect()
    assert mask_ref() is None
