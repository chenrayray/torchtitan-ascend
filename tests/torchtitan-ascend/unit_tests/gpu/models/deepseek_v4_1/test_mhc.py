# SPDX-License-Identifier: Apache-2.0
"""Core numeric tests for the DeepSeek V4.1 mHC overrides.

Covers the two override modules under
``torchtitan_ascend/overrides/deepseek_v4_1/``:

- ``mhc_post``: the fused NPU operator vs a fp32 reference.
- ``mhc_pre``: the fused ``HcPre`` module vs the eager V4.1 module.

All cases require an Ascend NPU and are marked ``pytest.mark.npu``. Run
inside the container from the upstream checkout root (see CONTRIBUTING.md)
with ``--noconftest`` so the NPU-only ``tests/conftest.py`` stays unimported.
"""

import pytest
import torch

from torchtitan_ascend.models.deepseek_v4_1.mhc import HcPost, HcPre as V41HcPre
from torchtitan_ascend.overrides.deepseek_v4_1.mhc_post import ascendc_mhc_post
from torchtitan_ascend.overrides.deepseek_v4_1.mhc_pre import (
    ascendc_mhc_pre,
    AscendHcPre,
)


def _make_inputs(tokens, streams, dim, device, act_dtype, seed=6):
    """Training-shaped inputs: ``act_dtype`` activations, fp32 coefficients."""
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(tokens, 1, dim, generator=gen).to(device=device, dtype=act_dtype)
    residual = torch.randn(tokens, 1, streams * dim, generator=gen).to(
        device=device, dtype=act_dtype
    )
    post = torch.randn(tokens, 1, streams, generator=gen).to(
        device=device, dtype=torch.float32
    )
    comb = torch.randn(tokens, 1, streams, streams, generator=gen).to(
        device=device, dtype=torch.float32
    )
    return x, residual, post, comb


def _post_mix_reference(x, residual, post, comb):
    """fp32 post-mixing reference: ``y[s] = post[s] * x + sum_r comb[r, s] * residual[r]``.

    ``comb`` is indexed [input stream, output stream], matching both the
    upstream ``HcPost`` module and ``AscendHcPost``. Shapes: ``x`` [T, D],
    ``residual`` [T, S, D], ``post`` [T, S], ``comb`` [T, S, S]; the result is
    [T, S, D].
    """
    y = post.unsqueeze(-1) * x.unsqueeze(-2)
    y = y + torch.einsum("trs,trd->tsd", comb, residual)
    return y


@pytest.mark.npu
def test_mhc_post_npu_operator_matches_reference():
    from torchtitan_ascend.device import get_device_name

    if not get_device_name().startswith("Ascend950"):
        pytest.skip("requires Ascend950 MHC operators")
    fused = ascendc_mhc_post(HcPost.Config()).build()
    # The fused mHC post kernels read launch-time state that any other
    # NPU compute kernel invalidates -- and that is uninitialized at
    # process start, so the first call is affected too. A call is clean
    # only in a quiet sequence (memcopies between calls). The protocol
    # below keeps the measured pair quiet: build all inputs first, warm
    # the launch state up with one discarded pair, then run the measured
    # forward+backward pair with nothing in between.
    tokens, streams, dim = 16, 4, 32
    x, residual, post, comb = _make_inputs(tokens, streams, dim, "npu", torch.bfloat16)
    for tensor in (x, residual, post, comb):
        tensor.requires_grad_(True)
    grad_out = torch.randn(tokens, 1, streams * dim, device="npu", dtype=torch.bfloat16)
    inputs = (x, residual, post, comb)

    def run_pair():
        out = fused(x, residual.view(tokens, 1, streams, dim), post, comb).flatten(2)
        grads = torch.autograd.grad(out, inputs, grad_out)
        return out, grads

    run_pair()  # warm-up: may read invalidated state; discarded
    out, grads = run_pair()

    # fp32 reference on the CPU, after the quiet window has closed.
    x_ref = x.detach().float().cpu().view(tokens, dim).requires_grad_(True)
    res_ref = (
        residual.detach().float().cpu().view(tokens, streams, dim).requires_grad_(True)
    )
    post_ref = post.detach().float().cpu().view(tokens, streams).requires_grad_(True)
    comb_ref = (
        comb.detach().float().cpu().view(tokens, streams, streams).requires_grad_(True)
    )
    ref = _post_mix_reference(x_ref, res_ref, post_ref, comb_ref)
    ref_grads = torch.autograd.grad(
        ref,
        (x_ref, res_ref, post_ref, comb_ref),
        grad_out.detach().float().cpu().view(tokens, streams, dim),
    )

    # Clean calls sit at bf16 rounding level (~3e-2); a corrupted call or
    # a wrapper regression is off by O(1).
    tol = {"atol": 3e-2, "rtol": 3e-2}
    torch.testing.assert_close(
        out.detach().float().cpu().view(tokens, streams, dim), ref, **tol
    )
    for got, want in zip(grads, ref_grads):
        torch.testing.assert_close(
            got.detach().float().cpu().view_as(want), want, **tol
        )


@pytest.mark.npu
def test_mhc_pre_matches_eager_v41_module():
    from torchtitan_ascend.device import get_device_name

    if not get_device_name().startswith("Ascend950"):
        pytest.skip("requires Ascend950 MHC operators")
    # dim=512: the fused op's Ascend950 domain starts at 512 (its backward
    # kernel requires c % 128 == 0); 512 is also the debugmodel training dim.
    config = V41HcPre.Config(dim=512, hc_mult=4)
    eager = config.build()
    assert type(eager) is V41HcPre
    torch.manual_seed(6)
    for param in eager.parameters():
        torch.nn.init.normal_(param, std=0.1)
    fused = ascendc_mhc_pre(config).build()
    assert type(fused) is AscendHcPre
    fused.load_state_dict(eager.state_dict())
    eager = eager.to("npu")
    fused = fused.to("npu")

    tokens, streams, dim = 12, 4, 512
    x = torch.randn(
        tokens, streams, dim, device="npu", dtype=torch.bfloat16, requires_grad=True
    )
    x_ref = x.detach().clone().requires_grad_(True)
    # A non-identity premix keeps the collapse and its gradient nontrivial;
    # in training this tensor is the previous sublayer's ``pre`` output.
    pre_mix = torch.randn(
        tokens, streams, device="npu", dtype=torch.float32, requires_grad=True
    )
    pre_mix_ref = pre_mix.detach().clone().requires_grad_(True)

    y, pre, post, comb = fused(x, pre_mix)
    y_ref, pre_ref, post_ref, comb_ref = eager(x_ref, pre_mix_ref)

    # The whole forward -- RMS norm, projection, gating, Sinkhorn balancing
    # and the collapse -- runs on the fused operator. The coefficients stay
    # FP32; 1e-3 covers the operator arithmetic and its softmax warm start
    # converging to the eager exp / sum + eps schedule.
    tol = {"atol": 1e-3, "rtol": 1e-3}
    torch.testing.assert_close(pre, pre_ref, **tol)
    torch.testing.assert_close(post, post_ref, **tol)
    torch.testing.assert_close(comb, comb_ref, **tol)
    # h_in is cast to the activation dtype, so allow bf16 rounding.
    torch.testing.assert_close(y, y_ref, atol=3e-2, rtol=3e-2)

    grad_outputs = (
        torch.randn(tokens, dim, device="npu", dtype=torch.bfloat16),
        torch.randn(tokens, streams, device="npu", dtype=torch.float32),
        torch.randn(tokens, streams, device="npu", dtype=torch.float32),
        torch.randn(tokens, streams, streams, device="npu", dtype=torch.float32),
    )
    fused_inputs = (x, pre_mix, fused.hc_fn, fused.hc_scale, fused.hc_base)
    eager_inputs = (x_ref, pre_mix_ref, eager.hc_fn, eager.hc_scale, eager.hc_base)
    fused_grads = torch.autograd.grad((y, pre, post, comb), fused_inputs, grad_outputs)
    eager_grads = torch.autograd.grad(
        (y_ref, pre_ref, post_ref, comb_ref), eager_inputs, grad_outputs
    )
    # Gradients through the activation path quantize to bf16; the rest agree
    # at FP32 op arithmetic level. 3e-2 covers both without hiding O(1)
    # wrapper regressions.
    for got, want in zip(fused_grads, eager_grads):
        torch.testing.assert_close(got, want, atol=3e-2, rtol=3e-2)


@pytest.mark.npu
def test_mhc_pre_rejects_unsupported_configs():
    # The fused operator implements only the V4.1 default mixing shape;
    # other configurations must fail at construction, not at launch.
    for invalid in ({"hc_mult": 2}, {"sinkhorn_iters": 19}):
        with pytest.raises(
            ValueError, match="supports hc_mult=4 and sinkhorn_iters=20"
        ):
            ascendc_mhc_pre(V41HcPre.Config(dim=8, **invalid)).build()
