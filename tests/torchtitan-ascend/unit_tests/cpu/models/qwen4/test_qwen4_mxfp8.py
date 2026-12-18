# SPDX-License-Identifier: BSD-3-Clause
"""Test dispatch and layout on CPU. Native arithmetic is covered on Ascend 950."""

import sys
from pathlib import PurePosixPath
from types import SimpleNamespace

import pytest
import torch

from torchtitan_ascend.overrides.qwen4 import mxfp8 as mx
from torchtitan_ascend.overrides.qwen4.quantized_sft import (
    _routed_forward,
    AscendQwen4QuantizedSFT,
)
from torchtitan_ascend_recipes.models import qwen4


def _unpack(values, scales):
    groups = values.float().unflatten(-1, (-1, 32))
    e = scales.flatten(-2)[..., : groups.size(-2)].float() - 127
    return (groups * e.exp2().unsqueeze(-1)).flatten(-2)


def test_shared_tile_exponents_and_direct_rounding():
    w = torch.zeros(1, 64, 128)
    w[:, :32, :32] = 1.0626
    w[:, 32:, :32] = -7
    w[:, :32, 64:96] = 224
    codes, scales = mx._pack_weight(w)
    restored = _unpack(codes, scales)
    assert scales.shape == (1, 64, 2, 2)
    assert restored[0, 0, 0] == 1.125
    assert restored[0, 0, 0] != _unpack(*mx._pack_weight(w.bfloat16().float()))[0, 0, 0]
    torch.testing.assert_close(restored[..., 32:], w[..., 32:], rtol=0, atol=0)
    transposed = _unpack(*mx._pack_weight(w.mT.contiguous()))
    torch.testing.assert_close(restored, transposed.mT, rtol=0, atol=0)
    with pytest.raises(TypeError, match="FP32"):
        mx._pack_weight(w.bfloat16())
    with pytest.raises(ValueError, match="G32"):
        mx._pack_weight(w[..., :96])


def test_token_rotation_preserves_weight_gradient():
    gen = torch.Generator().manual_seed(139)
    x = torch.randn(3, 17, 96, generator=gen)
    dy = torch.randn(3, 11, 96, generator=gen)
    torch.testing.assert_close(
        mx._rotate(dy) @ mx._rotate(x).mT, dy @ x.mT, rtol=1e-5, atol=1e-5
    )


def test_bucket_cap_and_restoration():
    counts = [1, 65, 33] + [31] * 16
    rows = torch.arange(1, sum(counts) + 1)[:, None]
    recovered = [None] * len(counts)
    for group in mx._buckets(counts, device="cpu"):
        data = group.gather(rows)
        assert len(data) <= 16 and data.size(1) % 32 == 0
        for idx, pos in enumerate(group.positions):
            recovered[pos] = data[idx, : counts[pos]]
            assert not data[idx, counts[pos] :].any()
    assert torch.equal(torch.cat(recovered), rows)


@pytest.fixture
def calls(monkeypatch):
    # Unit exponents suffice for exactly representable inputs. Track all calls
    # to ensure a backward-only switch never changes forward packing.
    trace = SimpleNamespace(algorithms=[], outputs=[])

    def pack(x, *, dst_type, scale_alg):
        trace.algorithms.append(scale_alg)
        shape = (*x.shape[:-1], (x.size(-1) + 63) // 64, 2)
        return x.to(dst_type), torch.full(shape, 127, dtype=torch.uint8)

    def matmul(a, bt, scales, *, pertoken_scale, group_sizes, output_dtype, **kwargs):
        assert group_sizes == [1, 1, 32]
        assert a.dtype == bt.dtype == torch.float8_e4m3fn
        assert kwargs["scale_dtype"] == kwargs["pertoken_scale_dtype"] == torch.uint8
        trace.outputs.append(output_dtype)
        b = _unpack(bt.mT, scales.transpose(-3, -2))
        return torch.bmm(_unpack(a, pertoken_scale), b.mT).to(output_dtype)

    ops = SimpleNamespace(
        npu_dynamic_mx_quant=pack, npu_quant_matmul=matmul, float8_e8m0fnu=torch.uint8
    )
    monkeypatch.setitem(sys.modules, "torch_npu", ops)
    monkeypatch.setattr(mx, "require_device", lambda *args, **kwargs: None)
    return trace


@pytest.mark.parametrize("bf16", [True, False])
def test_routing_and_backward_products(calls, bf16):
    eye = torch.eye(64)
    experts = SimpleNamespace(
        num_experts=4,
        gate_up_proj=eye.repeat(4, 2, 1).requires_grad_(),
        down_proj=torch.stack([eye * i for i in (1, 2, 3, 4)]).requires_grad_(),
        act_fn=torch.relu,
    )
    ids = torch.tensor([[3, 0], [2, 0], [3, 2]] * 13)
    x = torch.ones(len(ids), 64, dtype=torch.bfloat16, requires_grad=True)
    routing = torch.tensor([[0.25, 0.75]] * len(ids), requires_grad=True)
    policy = mx.AscendQwen4MXFP8(bf16_backward=bf16)
    y = _routed_forward(experts, 0, None, x, ids, routing, mxfp8=policy)
    expected = ((ids + 1) * routing.detach()).sum(1, keepdim=True)
    assert torch.equal(y.float(), expected.expand_as(y))
    assert calls.algorithms == [0, 0]
    dx, dr, dg, dd = torch.autograd.grad(
        y.sum(), (x, routing, experts.gate_up_proj, experts.down_proj)
    )
    assert torch.equal(dx.float(), 2 * expected.expand_as(dx))
    assert torch.equal(dr, (ids + 1) * 64)
    for dw in (dg, dd):
        assert dw.dtype == torch.float32
        assert not dw[1].any() and dw[[0, 2, 3]].abs().amin() > 0
    backward = [] if bf16 else [torch.bfloat16, torch.float32] * 2
    assert calls.outputs == [torch.bfloat16] * 2 + backward
    assert calls.algorithms.count(1) == (0 if bf16 else 4)


def test_no_assignments_keep_zero_gradients(calls):
    experts = SimpleNamespace(
        num_experts=2,
        gate_up_proj=torch.ones(2, 128, 64, requires_grad=True),
        down_proj=torch.ones(2, 64, 64, requires_grad=True),
    )
    x = torch.empty(0, 64, requires_grad=True)
    ids = torch.empty(0, 2, dtype=torch.long)
    routing = torch.empty(0, 2, requires_grad=True)
    policy = mx.AscendQwen4MXFP8(bf16_backward=False)
    out = _routed_forward(experts, 0, None, x, ids, routing, mxfp8=policy)
    grads = torch.autograd.grad(
        out.sum(), (x, routing, experts.gate_up_proj, experts.down_proj)
    )
    assert out.shape == x.shape and not calls.outputs
    assert all(g.count_nonzero() == 0 for g in grads)


def test_backward_switch_only_for_mxfp8():
    with pytest.raises(ValueError, match="requires MXFP8"):
        AscendQwen4QuantizedSFT(SimpleNamespace(mode="mxfp4", bf16_backward=True))


def test_paired_recipes(monkeypatch):
    class FixturePath(PurePosixPath):
        def read_text(self):
            assert self.name == "config.json"
            return '{"text_config": {"vocab_size": 256}}'

    monkeypatch.setattr(qwen4, "Path", FixturePath)
    monkeypatch.setenv("QWEN4_BF16_WEIGHTS", "/weights")
    monkeypatch.setenv("QWEN4_SFT_TOKEN_DATA", "/data/tokens.jsonl")
    monkeypatch.setattr(
        qwen4,
        "digest",
        lambda path: "8fa34d6c65993285eb59d5164cea64b2efdbcc5ca91a2b1cd4dd303f14ea72f4",
    )
    monkeypatch.delenv("QWEN4_SFT_STOP_STEP", raising=False)
    monkeypatch.delenv("QWEN4_MXFP8_OPTIMIZER_SWAP", raising=False)
    native = qwen4.qwen4_35b_a3b_mxfp8_semeval_sft()
    control = qwen4.qwen4_35b_a3b_mxfp8_bf16_backward_semeval_sft()
    assert native.model.mode == control.model.mode == "mxfp8"
    assert not native.model.bf16_backward and control.model.bf16_backward
    assert native.debug.seed == control.debug.seed == 139
    assert native.training == control.training
    assert native.training.steps == 99
    assert native.training.num_tokens_per_train_step == 8 * 160
    assert (
        native.optim.optimizer.optimizers[0].lr
        == control.optim.optimizer.optimizers[0].lr
        == 3e-6
    )
    assert (
        native.optim.lr_scheduler.warmup_steps
        == control.optim.lr_scheduler.warmup_steps
        == 8
    )
    monkeypatch.setenv("QWEN4_SFT_STOP_STEP", "2")
    probe = qwen4.qwen4_35b_a3b_mxfp8_semeval_sft()
    assert probe.training.steps == 2 and probe.optim.lr_scheduler.total_steps == 99
    monkeypatch.setenv("QWEN4_MXFP8_OPTIMIZER_SWAP", "invalid")
    with pytest.raises(ValueError, match="must be 0 or 1"):
        qwen4.qwen4_35b_a3b_mxfp8_semeval_sft()
