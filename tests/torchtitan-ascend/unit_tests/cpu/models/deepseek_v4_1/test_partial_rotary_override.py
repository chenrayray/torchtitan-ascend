# SPDX-License-Identifier: BSD-3-Clause
"""CPU checks for the V4.1 partial rotary RoPE override."""

import importlib
import sys
from types import ModuleType

import pytest
import torch


def _unavailable_npu_rotary_mul(*args, **kwargs):
    raise NotImplementedError("npu_rotary_mul requires a real torch_npu installation")


_npu_stub = ModuleType("torch_npu")
_npu_stub.npu_rotary_mul = _unavailable_npu_rotary_mul
sys.modules.setdefault("torch_npu", _npu_stub)

from torchtitan.config import derive  # noqa: E402
from torchtitan.config.override import apply_overrides, OverrideConfig  # noqa: E402
from torchtitan.config.parallelism import ParallelismConfig  # noqa: E402
from torchtitan.models.common.rope import ComplexRoPE  # noqa: E402

from torchtitan_ascend.models.deepseek_v4_1 import build_model_config  # noqa: E402
from torchtitan_ascend.overrides.common import rope as common_rope  # noqa: E402
from torchtitan_ascend.overrides.common.norm import (  # noqa: E402
    AscendRMSNorm,
    npu_rmsnorm,
)
from torchtitan_ascend.overrides.common.rope import (  # noqa: E402
    AscendComplexRoPE,
    npu_real_cache_rope,
)
from torchtitan_ascend.overrides.deepseek_v4_1 import csa, partial_rotary  # noqa: E402
from torchtitan_ascend.overrides.deepseek_v4_1.csa import (  # noqa: E402
    npu_csa_with_indexer_kl,
)
from torchtitan_ascend.overrides.deepseek_v4_1.partial_rotary import (  # noqa: E402
    AscendPartialRotaryRoPE,
    npu_partial_rotary_rope,
)

TOKENS, HEADS, HEAD_DIM, ROPE_DIM = 7, 3, 20, 16


def _rotate_pairs(x, cos, sin):
    """Rotate the trailing ``2 * cos.shape[-1]`` channels of ``x`` ``[..., D]`` in fp32."""
    pairs = x[..., -2 * cos.shape[-1] :].float().unflatten(-1, (-1, 2))
    a, b = pairs[..., 0], pairs[..., 1]
    cos, sin = cos.float(), sin.float()
    return torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten(-2)


def _coefficients(tokens):
    angles = torch.randn(tokens, 1, ROPE_DIM // 2)
    return angles.cos(), angles.sin()


class _FakeOps:
    """fp32 stand-in for the CANN kernels that records calls and rotates in place."""

    def __init__(self):
        self.calls = []

    def inplace_partial_rotary_mul(self, x, r1, r2, rotary_mode, partial_slice):
        self.calls.append(("forward", tuple(x.shape), tuple(partial_slice)))
        start, stop = partial_slice
        x[..., start:stop] = _rotate_pairs(
            x[..., start:stop], r1[..., 0::2], r2[..., 0::2]
        ).to(x.dtype)
        return x

    def inplace_partial_rotary_mul_backward(
        self, grad, r1, r2, rotary_mode, partial_slice
    ):
        self.calls.append(("backward", tuple(grad.shape), tuple(partial_slice)))
        start, stop = partial_slice
        cos, sin = r1[..., 0::2].float(), r2[..., 0::2].float()
        pairs = grad[..., start:stop].float().unflatten(-1, (-1, 2))
        a, b = pairs[..., 0], pairs[..., 1]
        # Transpose of the forward Jacobian [[cos, -sin], [sin, cos]].
        out = torch.stack((a * cos + b * sin, -a * sin + b * cos), dim=-1).flatten(-2)
        grad[..., start:stop] = out.to(grad.dtype)
        return grad


class _FakeRotaryMul:
    """fp32 interleave stand-in for ``torch_npu.npu_rotary_mul`` that records shapes."""

    def __init__(self):
        self.calls = []

    def __call__(self, x, cos, sin, rotary_mode):
        assert rotary_mode == "interleave"
        self.calls.append(tuple(x.shape))
        a, b = x[..., 0::2].float(), x[..., 1::2].float()
        c, s = cos[..., 0::2].float(), sin[..., 0::2].float()
        out = torch.stack((a * c - b * s, a * s + b * c), dim=-1).flatten(-2)
        return out.to(x.dtype)


@pytest.fixture
def fake_ops(monkeypatch):
    ops = _FakeOps()
    package = ModuleType("cann_ops_transformer")
    package.ops = ops
    monkeypatch.setitem(sys.modules, "cann_ops_transformer", package)
    monkeypatch.setattr(partial_rotary, "require_device", lambda *args, **kwargs: None)
    module = importlib.import_module(
        "torchtitan_ascend.overrides.deepseek_v4_1.ops._partial_rotary_ops"
    )
    monkeypatch.setattr(module, "cann_ops", ops)
    return ops


@pytest.fixture
def fake_rotary(monkeypatch):
    rotary = _FakeRotaryMul()
    monkeypatch.setattr(common_rope, "_npu_rotary_mul", rotary)
    monkeypatch.setattr(common_rope, "require_device", lambda *args, **kwargs: None)
    return rotary


def _rope_pair():
    """Build the recipe rope and the override from one ``ComplexRoPE.Config``."""
    cfg = ComplexRoPE.Config(dim=ROPE_DIM, max_context_length=TOKENS)
    reference = derive(cfg, AscendComplexRoPE.Config).build().eval()
    ascend = derive(cfg, AscendPartialRotaryRoPE.Config).build().eval()
    return reference, ascend


def _strided_output():
    """``o_rope`` as ``Attention`` hands it to the rope: a view of a transposed output."""
    base = torch.randn(HEADS, TOKENS, HEAD_DIM)
    return base, base.transpose(0, 1)[..., -ROPE_DIM:]


def _target(override_fn):
    return f"{override_fn.__module__}.{override_fn.__name__}"


def _stripped_config():
    return build_model_config(
        "deepseek_v4_1_stripped", seq_len=16, parallelism=ParallelismConfig()
    )


class TestAscendPartialRotaryRoPE:
    def test_forward_rotations_follow_the_recipe_rope(self, fake_ops, fake_rotary):
        torch.manual_seed(0)
        reference, ascend = _rope_pair()
        positions = torch.arange(TOKENS, dtype=torch.int32)
        q = torch.randn(TOKENS, HEADS, ROPE_DIM)
        kv = torch.randn(TOKENS, 1, ROPE_DIM)
        idx_k = torch.randn(TOKENS, 1, ROPE_DIM)

        expected_q, expected_kv = reference(q, kv, positions)
        expected_idx = reference(idx_k, positions=positions)

        actual_q, actual_kv = ascend(q, kv, positions)
        # Compressor and indexer rotate a key-less query.
        actual_idx = ascend(idx_k, positions=positions)

        torch.testing.assert_close(actual_q, expected_q)
        torch.testing.assert_close(actual_kv, expected_kv)
        torch.testing.assert_close(actual_idx, expected_idx)
        # Forward rotations stay on npu_rotary_mul; the CANN kernel is inverse-only.
        assert len(fake_rotary.calls) == 6
        assert fake_ops.calls == []

    def test_inverse_round_trip_and_backward_match_the_recipe_rope(
        self, fake_ops, fake_rotary
    ):
        torch.manual_seed(0)
        reference, ascend = _rope_pair()
        positions = torch.arange(TOKENS, dtype=torch.int32)
        base, o_rope = _strided_output()
        assert not o_rope.is_contiguous()
        base_copy = base.clone()
        # The cache is [T, 1, rd/2, 2] cos/sin rows; the kernel negates sin for the inverse.
        cache = reference._reshape_cache(o_rope, positions)
        cos, sin = cache[..., 0], cache[..., 1]

        out = ascend(o_rope, positions=positions, inverse=True)
        torch.testing.assert_close(out, _rotate_pairs(o_rope, cos, -sin))
        assert out.is_contiguous()
        assert torch.equal(base, base_copy)

        weights = torch.randn(TOKENS, HEADS, ROPE_DIM)
        leaf = torch.randn(HEADS, TOKENS, HEAD_DIM).requires_grad_(True)
        reference_leaf = torch.randn(HEADS, TOKENS, HEAD_DIM).requires_grad_(True)
        # The inverse rotation is linear, so grads depend only on the weights.
        (
            ascend(
                leaf.transpose(0, 1)[..., -ROPE_DIM:], positions=positions, inverse=True
            )
            * weights
        ).sum().backward()
        (
            reference(
                reference_leaf.transpose(0, 1)[..., -ROPE_DIM:],
                positions=positions,
                inverse=True,
            )
            * weights
        ).sum().backward()
        torch.testing.assert_close(leaf.grad, reference_leaf.grad)

        [backward] = [call for call in fake_ops.calls if call[0] == "backward"]
        assert backward[2] == (0, ROPE_DIM)
        assert fake_rotary.calls == []


class TestPartialRotaryOverride:
    def test_replaces_every_rope_and_composes_with_nested_overrides(self):
        num_ropes = len(list(_stripped_config().traverse(ComplexRoPE.Config)))
        assert num_ropes >= len(_stripped_config().layers)
        config = _stripped_config()

        apply_overrides(
            OverrideConfig(
                imports=[
                    _target(npu_partial_rotary_rope),
                    _target(npu_rmsnorm),
                    _target(npu_csa_with_indexer_kl),
                ]
            ),
            config,
        )

        ropes = list(config.traverse(ComplexRoPE.Config))
        assert len(ropes) == num_ropes
        assert {type(cfg) for _, cfg, _, _ in ropes} == {AscendPartialRotaryRoPE.Config}
        for layer in config.layers:
            assert type(layer.attention.q_norm) is AscendRMSNorm.Config
            assert type(layer.attention.inner_attention) is (
                csa.AscendCompressedSparseAttention2.Config
            )

    def test_conflicts_with_npu_real_cache_rope(self):
        with pytest.raises(ValueError, match="both claim node"):
            apply_overrides(
                OverrideConfig(
                    imports=[
                        _target(npu_partial_rotary_rope),
                        _target(npu_real_cache_rope),
                    ]
                ),
                _stripped_config(),
            )
