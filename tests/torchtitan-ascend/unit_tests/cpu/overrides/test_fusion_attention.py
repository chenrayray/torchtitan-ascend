# SPDX-License-Identifier: BSD-3-Clause
"""CPU mask/API contracts; NPU accuracy requires the integration runs."""

from types import SimpleNamespace

import pytest
import torch
from torch.nn.attention.flex_attention import create_block_mask

import torchtitan_ascend.overrides.common.attention.fusion_attention as MODULE


@pytest.mark.parametrize(
    "unsupported", ["dtype", "score_mod", "out_transform", "value_dim"]
)
def test_unsupported_flex_features_are_rejected_without_fallback(
    monkeypatch, unsupported
):
    def unexpected_fallback(*args, **kwargs):
        pytest.fail("Unsupported inputs must not fall back to FlexAttention")

    monkeypatch.setattr(MODULE.FlexInnerAttention, "forward", unexpected_fallback)
    fused = MODULE.AscendFlexInnerAttention(MODULE.AscendFlexInnerAttention.Config())
    inputs = [torch.randn(7, 2, 8, dtype=torch.bfloat16) for _ in range(3)]
    kwargs = {"attention_metadata": SimpleNamespace(mask_mod=lambda b, h, q, k: q >= k)}
    expected_error = {
        "dtype": "matching FP16 or BF16",
        "score_mod": "score_mod",
        "out_transform": "out_transform",
        "value_dim": "value_dim",
    }[unsupported]
    if unsupported == "dtype":
        inputs = [x.float() for x in inputs]
    elif unsupported == "score_mod":
        kwargs["score_mod"] = lambda score, b, h, q, k: score
    elif unsupported == "out_transform":
        kwargs["out_transform"] = lambda out, lse: out
    else:
        inputs[2] = torch.randn(7, 2, 16, dtype=torch.bfloat16)

    with pytest.raises(ValueError, match=expected_error):
        fused(*inputs, **kwargs)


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
