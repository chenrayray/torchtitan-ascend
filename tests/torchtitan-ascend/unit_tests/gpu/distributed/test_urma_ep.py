# SPDX-License-Identifier: BSD-3-Clause
"""Check both fused URMA projections and their VJPs on an EP4 process group."""

import os
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist


@pytest.fixture
def ep_group():
    if int(os.environ.get("WORLD_SIZE", "1")) not in (4, 8):
        pytest.skip("requires torchrun with 4 or 8 ranks")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(local_rank)
    created = not dist.is_initialized()
    if created:
        dist.init_process_group("hccl", timeout=timedelta(seconds=180))
    group, _ = dist.new_subgroups(group_size=4)
    try:
        yield group, torch.device("npu", local_rank)
    finally:
        dist.destroy_process_group(group)
        if created:
            dist.destroy_process_group()


@pytest.mark.npu
@pytest.mark.multi_gpu
def test_urma_projection_gradients(ep_group):
    from importlib.util import find_spec

    group, device = ep_group
    rank, size = dist.get_rank(group), dist.get_world_size(group)
    if find_spec("deep_ep_experimental") is None:
        pytest.skip("requires the EP GMM fused DeepEP build")
    from deep_ep_experimental.ep_gmm_fused import udma_group

    from torchtitan_ascend.overrides.common.moe.mc2_gmm import prepare_mc2_metadata
    from torchtitan_ascend.overrides.common.moe.urma import AscendUrmaRoutedExperts

    # Deterministic, uneven routes, including empty source/expert pairs.
    num_experts, width = 2 * size, 256
    counts = torch.stack([torch.arange(num_experts).roll(r) for r in range(size)])
    local_experts = slice(2 * rank, 2 * rank + 2)
    local = counts[rank]
    num_rows = int(local.sum())
    ids = torch.cat(
        [torch.arange(num_experts).repeat_interleave(row) for row in counts]
    )
    rows = torch.arange(size * num_rows)
    local_rows = slice(rank * num_rows, (rank + 1) * num_rows)

    # Sparse integer inputs make BF16 exact. Asymmetric, rectangular weights
    # distinguish both transpose directions and produce different W1/W2 gradients.
    eye = torch.eye(width)
    scales = (1 + torch.arange(num_experts) % 2)[:, None, None]
    w1_ref = (scales * torch.cat((eye.roll(1, 1), eye.roll(2, 1)), 1)).requires_grad_()
    w2_ref = (scales * torch.cat((eye.roll(3, 1), eye.roll(5, 1)), 0)).requires_grad_()
    # Give the second EP group distinct inputs to expose cross-group routing.
    columns = (rows + dist.get_global_rank(group, 0)) % width
    x_ref = torch.nn.functional.one_hot(columns, width).float().requires_grad_()
    dy = torch.nn.functional.one_hot((rows + 4) % width, width).float()
    y_ref = torch.empty_like(x_ref)
    for e in range(num_experts):
        mask = ids == e
        y_ref[mask] = x_ref[mask] @ w1_ref[e] @ w2_ref[e]
    y_ref.backward(dy)

    def on_device(tensor):
        return tensor.detach().to(device, torch.bfloat16).requires_grad_()

    x = on_device(x_ref[local_rows])
    w1, w2 = on_device(w1_ref[local_experts]), on_device(w2_ref[local_experts])
    metadata = prepare_mc2_metadata(local.to(device), group=group)
    with udma_group(group=group):
        hidden = AscendUrmaRoutedExperts.dispatch_matmul(
            inputs=x,
            weights=w1,
            group=group,
            metadata=metadata,
            replay_routed_input=None,
        )
        output = AscendUrmaRoutedExperts.matmul_combine(
            inputs=hidden, weights=w2, group=group, metadata=metadata
        )
        output.backward(dy[local_rows].to(device, x.dtype))
        for actual, expected in (
            (output, y_ref[local_rows]),
            (x.grad, x_ref.grad[local_rows]),
            (w1.grad, w1_ref.grad[local_experts]),
            (w2.grad, w2_ref.grad[local_experts]),
        ):
            torch.testing.assert_close(
                actual.detach().float().cpu(), expected.detach(), rtol=0, atol=0
            )
        torch.npu.synchronize()
