# SPDX-License-Identifier: BSD-3-Clause
"""Exercise the Qwen4 expert boundary with a real eight-rank process group."""

import os
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy

from torchtitan_ascend.experiments.sft.qwen4.overrides.mxfp8 import AscendQwen4MXFP8

pytestmark = [pytest.mark.npu, pytest.mark.multi_gpu]


class _Experts(nn.Module):
    def __init__(self, bf16_backward):
        super().__init__()
        rng = torch.Generator().manual_seed(139)
        self.gate_up_proj = nn.Parameter(torch.randn(8, 1024, 2048, generator=rng) / 48)
        self.down_proj = nn.Parameter(torch.randn(8, 2048, 512, generator=rng) / 24)
        self.act_fn = F.silu
        self.project = AscendQwen4MXFP8(bf16_backward=bf16_backward)

    def forward(self, hidden_TI):
        # Every token visits all eight experts, once per slot, with equal weight.
        order_R = (
            torch.arange(160 * 8, device=hidden_TI.device).view(160, 8).T.flatten()
        )
        routed_RI = self.project(self, hidden_TI, order_R, list(range(8)), [160] * 8, 8)
        return routed_RI.view(8, 160, -1).float().mean(0).bfloat16()


def _train(mesh, device, bf16_backward):
    model = nn.Sequential(_Experts(bf16_backward), nn.Linear(2048, 64, bias=False))
    with torch.no_grad():
        model[1].weight.copy_(torch.eye(64, 2048))
    model.to(device)
    for module, dtype in [(model[0], None), (model, torch.bfloat16)]:
        policy = MixedPrecisionPolicy(
            param_dtype=dtype, reduce_dtype=torch.float32, cast_forward_inputs=False
        )
        fully_shard(module, mesh=mesh, mp_policy=policy, reshard_after_forward=True)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=3e-6, foreach=False, fused=False
    )
    weight = model[0].gate_up_proj
    initial = weight.to_local().detach().clone()
    rng = torch.Generator().manual_seed(139 + dist.get_rank())
    targets = torch.arange(160, device=device) % 64
    losses = []
    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        x = torch.randn(160, 2048, generator=rng).to(device, torch.bfloat16)
        logits = model(x.requires_grad_())
        loss = F.cross_entropy(logits.float(), targets)
        loss.backward()
        assert torch.isfinite(x.grad).all() and x.grad.abs().max() > 0
        for param in model[0].parameters():
            grad = param.grad.to_local()
            assert grad.dtype == torch.float32
            assert torch.isfinite(grad).all() and grad.abs().max() > 0
        losses.append(loss.detach())
        optimizer.step()
    updated = weight.to_local().detach()
    assert torch.isfinite(updated).all() and not torch.equal(initial, updated)
    return torch.stack(losses)


def test_sharded_expert_update():
    if int(os.environ.get("WORLD_SIZE", "1")) != 8:
        pytest.skip("Launch with torchrun --nproc-per-node=8")
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Requires Ascend 950 MXFP8")
    device = torch.device("npu", int(os.environ["LOCAL_RANK"]))
    torch.npu.set_device(device)
    if not torch.npu.get_device_name(device.index).startswith("Ascend950"):
        pytest.skip("Requires Ascend 950 MXFP8")
    dist.init_process_group("hccl", timeout=timedelta(seconds=180))
    try:
        mesh = init_device_mesh("npu", (8,))
        control = _train(mesh, device, True)
        native = _train(mesh, device, False)
        # Check each local loss before the reduction can hide a mismatch.
        torch.testing.assert_close(control[0], native[0], rtol=0, atol=0)
        losses = torch.stack([control, native])
        dist.all_reduce(losses)
        if dist.get_rank() == 0:
            print(
                "Mean CE after each forward (BF16 / MXFP8 backward)",
                (losses / 8).tolist(),
            )
    finally:
        dist.destroy_process_group()
