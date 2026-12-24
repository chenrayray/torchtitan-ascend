# SPDX-License-Identifier: BSD-3-Clause

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.device_mesh import init_device_mesh
from torch.nn import functional as F

from torchtitan_ascend.experiments.qwen4_sft.overrides.quantized_sft import (
    _register_expert_rate_hooks,
    _VQ4StraightThrough,
)

from torchtitan_ascend.experiments.qwen4_sft.ple import Qwen4VocabEmbedding
from torchtitan_ascend.experiments.qwen4_sft.vq4 import nearest_codes, nearest_codes_npu


def test_vq4_boundary_reassigns_and_keeps_tied_original_codes():
    table = np.asarray([[0] * 4, [2] * 4, [2] * 4], dtype=np.float32)
    initial = np.ones((1, 1, 1, 8), dtype=np.uint8)
    initial[..., -1] = 2
    values = np.repeat(np.asarray([0.25, 1, 2, 2, 1, 0, 2, 2], np.float32), 4)
    weights = values.reshape(1, 1, 32)
    levels = np.zeros((1, 1, 1), dtype=np.int16)
    codes = nearest_codes(weights.reshape(*initial.shape, 4), table, initial)
    np.testing.assert_array_equal(codes.reshape(-1), [0, 1, 1, 1, 1, 0, 1, 2])
    projected, candidate_codes = nearest_codes_npu(
        weights, levels, table, initial, torch.device("cpu")
    )
    np.testing.assert_array_equal(candidate_codes, codes)
    np.testing.assert_array_equal(projected, table[codes].reshape(weights.shape))


def test_vq4_straight_through_retains_fp32_master_gradient():
    master = torch.tensor([[0.3, 0.6]], requires_grad=True)
    projected = torch.tensor([[0.5, 0.75]], dtype=torch.bfloat16)
    inputs = torch.tensor([[1.0, 2.0]], dtype=torch.bfloat16, requires_grad=True)
    output = F.linear(inputs, _VQ4StraightThrough.apply(master, projected))
    torch.testing.assert_close(output, F.linear(inputs, projected))
    output.sum().backward()
    torch.testing.assert_close(master.grad, inputs.detach().float())
    torch.testing.assert_close(inputs.grad, projected)


def _check_vocab_gradient(rank, init_file):
    dist.init_process_group("gloo", init_method=init_file, rank=rank, world_size=2)
    try:
        mesh = init_device_mesh("cpu", (2,))
        full = torch.nn.Embedding(8, 2)
        with torch.no_grad():
            full.weight.copy_(torch.arange(16).view(8, 2) / 16)
        shard = Qwen4VocabEmbedding(full, mesh, trainable=True)
        tokens = torch.tensor([[0, 4, 4], [7, 1, 0]])
        output = shard(tokens[rank])
        reference = full(tokens).to(torch.bfloat16)
        torch.testing.assert_close(output, reference[rank])
        (output.sum() * (rank + 1)).backward()
        (reference[0].sum() + 2 * reference[1].sum()).backward()
        torch.testing.assert_close(
            shard.weight.grad.to_local(), full.weight.grad.chunk(2, dim=0)[rank]
        )
        kwargs = {"lr": 0.1, "foreach": False, "fused": False}
        actual = torch.optim.AdamW([shard.weight], **kwargs)
        reference = shard.weight.to_local().detach().clone().requires_grad_(True)
        before = reference.detach().clone()
        reference.grad = shard.weight.grad.to_local().clone()
        _register_expert_rate_hooks(
            actual, [(shard.weight, slice(None), torch.tensor([0]))]
        )
        torch.optim.AdamW([reference], **kwargs).step()
        actual.step()
        with torch.no_grad():
            reference[0] = before[0].lerp(reference[0], 0.1)
        torch.testing.assert_close(shard.weight.to_local(), reference)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    not dist.is_gloo_available(), reason="Requires CPU Gloo collectives"
)
def test_ple_vocab_shards_update_from_all_ranks(tmp_path):
    init_file = (tmp_path / "gloo-init").as_uri()
    mp.spawn(_check_vocab_gradient, args=(init_file,), nprocs=2, join=True)
