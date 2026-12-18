# SPDX-License-Identifier: BSD-3-Clause
"""NPU numerics and timing of the partial rotary kernel behind the V4.1 rope override."""

import time

import pytest
import torch

from torchtitan.config import derive
from torchtitan.models.common.rope import ComplexRoPE

from torchtitan_ascend.overrides.common.rope import AscendComplexRoPE
from torchtitan_ascend.overrides.deepseek_v4_1.partial_rotary import (
    AscendPartialRotaryRoPE,
)

# DeepSeek V4.1 flash geometry: q/o are [T, 64, 512] with a trailing 64-wide rope block.
TOKENS, HEADS, HEAD_DIM, ROPE_DIM = 4096, 64, 512, 64
TOLERANCE = {
    torch.bfloat16: {"rtol": 2e-2, "atol": 1e-2},
    torch.float32: {"rtol": 1e-5, "atol": 1e-5},
}


def _skip_without_kernel():
    pytest.importorskip("torch_npu")
    from torchtitan_ascend.device import require_device

    try:
        require_device("Ascend950", feature="CANN partial rotary RoPE")
    except RuntimeError as exc:
        # The in-place kernel binaries are not built for every SoC.
        pytest.skip(f"partial rotary kernel unavailable: {exc}")
    pytest.importorskip("cann_ops_transformer")


def _angles(tokens: int):
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, ROPE_DIM, 2).float() / ROPE_DIM))
    freqs = torch.outer(torch.arange(tokens).float(), inv_freq)
    return freqs.cos()[:, None, :], freqs.sin()[:, None, :]


def _rotate_pairs(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    pairs = x.float().unflatten(-1, (-1, 2))
    a, b = pairs[..., 0], pairs[..., 1]
    return torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten(-2)


def _rope_modules():
    """Build the recipe rope (eager fp32 inverse) and the override from one config."""
    cfg = ComplexRoPE.Config(dim=ROPE_DIM, max_context_length=TOKENS)
    return (
        derive(cfg, AscendComplexRoPE.Config).build().npu(),
        derive(cfg, AscendPartialRotaryRoPE.Config).build().npu(),
    )


@pytest.mark.npu
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_rope_inverse_on_a_strided_slice_matches_fp32_and_keeps_the_output(dtype):
    _skip_without_kernel()
    torch.manual_seed(0)
    recipe, override = _rope_modules()
    positions = torch.arange(TOKENS, dtype=torch.int32, device="npu")
    cos, sin = (t.to(dtype).npu() for t in _angles(TOKENS))
    leaf = torch.randn(HEADS, TOKENS, HEAD_DIM).to(dtype).npu().requires_grad_(True)
    leaf_copy = leaf.detach().clone()
    grad = torch.randn(TOKENS, HEADS, ROPE_DIM).to(dtype).npu()
    o_rope = leaf.transpose(0, 1)[..., -ROPE_DIM:]
    assert not o_rope.is_contiguous()

    out = override(o_rope, positions=positions, inverse=True)

    assert out.is_contiguous()
    torch.testing.assert_close(
        out, _rotate_pairs(o_rope.detach(), cos, -sin).to(dtype), **TOLERANCE[dtype]
    )
    # The recipe rotates with fp32 coefficients: one rounding per coefficient
    # bounds its gap to the override.
    gap = torch.finfo(dtype).eps * o_rope.detach().abs().max().item()
    torch.testing.assert_close(
        out,
        recipe(o_rope, positions=positions, inverse=True),
        rtol=TOLERANCE[dtype]["rtol"],
        atol=TOLERANCE[dtype]["atol"] + gap,
    )
    assert torch.equal(leaf.detach(), leaf_copy)

    out.backward(grad)
    # The backward of the inverse rotation is the forward rotation.
    expected_grad = torch.zeros_like(leaf)
    expected_grad[..., -ROPE_DIM:] = (
        _rotate_pairs(grad, cos, sin).transpose(0, 1).to(dtype)
    )
    torch.testing.assert_close(leaf.grad, expected_grad, **TOLERANCE[dtype])


@pytest.mark.npu
def test_report_timing_against_the_recipe_rope(capsys):
    _skip_without_kernel()
    torch.manual_seed(0)
    recipe, override = _rope_modules()
    positions = torch.arange(TOKENS, dtype=torch.int32, device="npu")
    grad = torch.randn(TOKENS, HEADS, ROPE_DIM, device="npu", dtype=torch.bfloat16)
    base = torch.randn(HEADS, TOKENS, HEAD_DIM, device="npu", dtype=torch.bfloat16)

    def measure(module, *, backward):
        def step():
            leaf = base.clone().requires_grad_(True)
            out = module(
                leaf.transpose(0, 1)[..., -ROPE_DIM:],
                positions=positions,
                inverse=True,
            )
            if backward:
                out.backward(grad)

        for _ in range(10):
            step()
        torch.npu.synchronize()
        start = time.perf_counter()
        for _ in range(30):
            step()
        torch.npu.synchronize()
        return (time.perf_counter() - start) / 30 * 1e3

    with capsys.disabled():
        for backward in (False, True):
            phase = "fwd+bwd" if backward else "fwd"
            print(
                f"o inverse {phase}: recipe rope {measure(recipe, backward=backward):.3f} ms, "
                f"override {measure(override, backward=backward):.3f} ms"
            )
