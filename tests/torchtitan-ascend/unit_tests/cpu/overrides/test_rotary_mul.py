# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for the vision-only FP32 interleaved RoPE route."""

import pytest
import torch

from torchtitan.models.common.rope import ComplexRoPE

import torchtitan_ascend.overrides.rotary_mul as MODULE


@pytest.mark.parametrize("inverse", [False, True])
@pytest.mark.parametrize("with_key", [False, True])
def test_vision_dispatch(monkeypatch, inverse, with_key):
    calls = []

    def rotary(query, key, cache, *, inverse):
        calls.append(inverse)
        return ComplexRoPE.apply_rotary_emb(query, key, cache, inverse=inverse)

    monkeypatch.setattr(MODULE, "rotary_mul", rotary)
    monkeypatch.setattr(MODULE.vision_encoder, "ComplexRoPE", ComplexRoPE)
    MODULE.enable_vision_rotary_mul()
    MODULE.enable_vision_rotary_mul()
    query = torch.randn(7, 2, 8, requires_grad=True)
    key = torch.randn_like(query, requires_grad=True) if with_key else None
    cache = torch.polar(torch.ones(7, 1, 4), torch.randn(7, 1, 4))
    actual = MODULE.vision_encoder.ComplexRoPE.apply_rotary_emb(
        query, key, cache, inverse=inverse
    )
    expected = ComplexRoPE.apply_rotary_emb(query, key, cache, inverse=inverse)
    if with_key:
        assert all(torch.equal(a, b) for a, b in zip(actual, expected))
    else:
        assert torch.equal(actual, expected)

    assert calls == [inverse]
