# SPDX-License-Identifier: BSD-3-Clause
"""Ascend 950 checks with the real Qwen4 expert widths and synthetic data."""

import os
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from torchtitan_ascend.experiments.sft.qwen4.overrides import mxfp8 as mx

pytestmark = pytest.mark.npu


@pytest.fixture
def device():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Requires an Ascend 950 device")
    ordinal = int(os.environ.get("LOCAL_RANK", "0"))
    torch.npu.set_device(ordinal)
    if not torch.npu.get_device_name(ordinal).startswith("Ascend950"):
        pytest.skip("Requires Ascend 950 MXFP8")
    return torch.device("npu", ordinal)


@pytest.mark.parametrize("shape", [(1024, 2048), (2048, 512)])
def test_native_projection(device, shape):
    """Check both directions against the same unquantized inputs."""
    gen = torch.Generator().manual_seed(139)
    out_dim, in_dim = shape
    counts = [1, 31, 32, 33, 63]
    groups = tuple(mx._buckets(counts, device=device))
    x = torch.randn(sum(counts), in_dim, generator=gen).to(device, torch.bfloat16)
    w = torch.randn(len(counts), out_dim, in_dim, generator=gen).to(device)
    dy = torch.randn(sum(counts), out_dim, generator=gen).to(device, torch.bfloat16)
    x.requires_grad_()
    w.requires_grad_()
    y = mx._Projection.apply(x, w, groups, False)
    dx, dw = torch.autograd.grad(y, (x, w), dy)
    control = mx._Projection.apply(x, w, groups, True)
    torch.testing.assert_close(y, control, rtol=0, atol=0)
    cx, cw = torch.autograd.grad(control, (x, w), dy)
    assert y.dtype == dx.dtype == cx.dtype == torch.bfloat16
    assert dw.dtype == cw.dtype == torch.float32

    parts = zip(x.detach().float().split(counts), w.detach(), dy.float().split(counts))
    refs = [(a @ b.T, c @ b, c.T @ a) for a, b, c in parts]
    forward, dgrad, wgrad = zip(*refs)
    for name, candidate, reference in (
        ("forward", y, torch.cat(forward)),
        ("dx", dx, torch.cat(dgrad)),
        ("dw", dw, torch.stack(wgrad)),
        ("bf16_dx", cx, torch.cat(dgrad)),
        ("bf16_dw", cw, torch.stack(wgrad)),
    ):
        error = (candidate.detach().float() - reference).norm() / reference.norm()
        print(shape, name, "relative L2", error.item())
        # Single products on seeded inputs. Allow margin above the observed
        # ~5% E4M3 error; BF16 uses only cast and accumulation rounding.
        assert error.item() < (0.01 if name.startswith("bf16") else 0.08)


def test_backward_switch_preserves_first_loss(device):
    """No optimizer update, shared inputs, expert weights and ordered dispatch."""
    gen = torch.Generator().manual_seed(20261206)
    experts = SimpleNamespace(
        gate_up_proj=(torch.randn(4, 1024, 2048, generator=gen) / 48).to(device),
        down_proj=(torch.randn(4, 2048, 512, generator=gen) / 24).to(device),
        act_fn=F.silu,
    )
    x = torch.randn(160, 2048, generator=gen).to(device, torch.bfloat16)
    params = (x, experts.gate_up_proj, experts.down_proj)
    for param in params:
        param.requires_grad_()
    ids = torch.rand(160, 4, generator=gen).topk(2).indices
    counts = torch.bincount(ids.flatten(), minlength=4).tolist()
    order = ids.flatten().argsort(stable=True).to(device)
    targets = torch.arange(16, device=device)
    results = []
    for bf16 in (False, True):
        project = mx.AscendQwen4MXFP8(bf16_backward=bf16)
        routed = project(experts, x, order, list(range(4)), counts, 2)
        pairs = torch.empty_like(routed).index_copy(0, order, routed)
        logits = pairs.view(160, 2, 2048).float().mean(1)[:16]
        loss = F.cross_entropy(logits, targets)
        grads = torch.autograd.grad(loss, params)
        assert all(g.isfinite().all() and g.abs().max() > 0 for g in grads)
        results.append((logits.detach(), loss.item(), grads))
        print("bf16_backward", bf16, "first CE", loss.item())
    torch.testing.assert_close(results[0][0], results[1][0], rtol=0, atol=0)
    assert results[0][1] == results[1][1]
    assert all(not torch.equal(a, b) for a, b in zip(results[0][2], results[1][2]))
