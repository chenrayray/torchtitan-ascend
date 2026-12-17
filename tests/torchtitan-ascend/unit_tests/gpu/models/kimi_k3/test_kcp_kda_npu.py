# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Multi-rank KDA versus full-sequence Ascend KDA."""

import os
from datetime import timedelta
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from torchtitan.models.common.attention import (
    create_varlen_metadata_for_document,
    LinearAttentionMetadata,
)
from torchtitan.models.common.attention.cp_kda import ContextParallelInnerKDA
from torchtitan.models.common.attention.kda import InnerKDA, KDAKernel

from torchtitan_ascend.overrides.common.attention import (
    kcp_cp_kda as kcp,
    ulysses_cp_kda as ulysses,
)
from torchtitan_ascend.overrides.common.attention.kda import npu_kda

pytestmark = [pytest.mark.npu, pytest.mark.multi_gpu]


@pytest.fixture(scope="module")
def cp_group():
    if int(os.environ.get("WORLD_SIZE", "1")) not in {2, 4}:
        pytest.skip("Launch with torchrun --nproc-per-node=2 or 4.")
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("hccl", timeout=timedelta(seconds=180))
    yield dist.group.WORLD
    dist.destroy_process_group()


def _assert_bf16_close(actual, expected):
    actual, expected = actual.float(), expected.float()
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)
    # An absolute tolerance alone can hide lost gradients on small gate tensors.
    relative_l2 = (actual - expected).norm() / expected.norm().clamp_min(1e-8)
    assert relative_l2.item() < 2e-2, relative_l2.item()


@pytest.mark.parametrize(
    ("offsets", "heads"),
    [
        ([0, 37, 197, 256], 3),
        ([0, 128, 256], 1),
        ([0, 37, 197, 256], 1),
        ([0, 127, 197, 256], 3),
        ([0, 31, 700, 1024], 4),
    ],
    ids=[
        "document-crosses-rank-boundary",
        "split-at-document-boundary",
        "cross-rank-document-with-one-head",
        "one-token-conv-history",
        "512-tokens-per-rank",
    ],
)
@pytest.mark.parametrize("use_p2p", [False, True], ids=["allgather", "turbo-p2p"])
@pytest.mark.parametrize("concat_qkv", [False, True], ids=["split-qkv", "concat-qkv"])
def test_kcp_outputs_and_all_gradients(cp_group, offsets, heads, use_p2p, concat_qkv):
    _check_cp_kda(cp_group, offsets, heads, kcp, concat_qkv, use_p2p=use_p2p)


@pytest.mark.parametrize("concat_qkv", [False, True], ids=["split-qkv", "concat-qkv"])
def test_ulysses_outputs_and_all_gradients(cp_group, concat_qkv):
    _check_cp_kda(cp_group, [0, 37, 197, 256], cp_group.size() * 2, ulysses, concat_qkv)


def _check_cp_kda(cp_group, offsets, heads, backend, concat_qkv, **kwargs):
    """Compare outputs and all ten input/parameter gradients with local KDA."""
    from fla_npu.ops import ascendc

    rank, world = cp_group.rank(), cp_group.size()
    tokens = offsets[-1]
    local_tokens, channels = tokens // world, heads * 128
    positions = torch.tensor(
        [
            index
            for begin, end in zip(offsets[:-1], offsets[1:], strict=True)
            for index in range(end - begin)
        ],
        device="npu",
        dtype=torch.int32,
    )
    metadata = LinearAttentionMetadata(
        varlen=create_varlen_metadata_for_document(positions),
        num_conv_history_tokens=3,
    )
    # Slow decay exposes incorrect boundary states; one head also tests CP > H.
    local_model = npu_kda(
        InnerKDA.Config(
            head_dim=128,
            conv_kernel_size=4,
            kernel=KDAKernel.Config(lower_bound=-0.1),
        )
    ).build()
    cp_config = ContextParallelInnerKDA.Config(
        head_dim=128,
        conv_kernel_size=4,
        kernel=KDAKernel.Config(lower_bound=-0.1),
    )
    generator = torch.Generator().manual_seed(94)

    def tensor(*shape):
        return (
            torch.randn(*shape, generator=generator)
            .to(device="npu", dtype=torch.bfloat16)
            .requires_grad_()
        )

    full_inputs = [
        tensor(tokens, channels),
        tensor(tokens, channels),
        tensor(tokens, channels),
        tensor(tokens, heads, 128),
        tensor(tokens, heads),
        tensor(channels, 1, 4),
        tensor(channels, 1, 4),
        tensor(channels, 1, 4),
        torch.zeros(heads, device="npu", requires_grad=True),
        torch.zeros(heads, 128, device="npu", requires_grad=True),
    ]
    shard = slice(rank * local_tokens, (rank + 1) * local_tokens)
    expected = local_model(*full_inputs, attention_metadata=metadata)
    do = tensor(*expected.shape).detach()
    expected_grads = torch.autograd.grad(expected, full_inputs, do)
    reference = [expected[shard]] + [
        grad[shard] if index < 5 else grad for index, grad in enumerate(expected_grads)
    ]
    cp_config = backend.npu_cp_kda(cp_config, concat_qkv=concat_qkv, **kwargs)
    model = cp_config.build()
    local_inputs = [
        (value[shard] if index < 5 else value).detach().clone().requires_grad_()
        for index, value in enumerate(full_inputs)
    ]
    with (
        patch.object(backend, "spmd_mesh_group", return_value=cp_group),
        patch.object(
            ascendc, "causal_conv1d_fn", wraps=ascendc.causal_conv1d_fn
        ) as convolution,
    ):
        local_metadata = model.prepare_cp_metadata(
            cp_config.build_attention_metadata(positions), permutation=None
        )
        output = model(*local_inputs, attention_metadata=local_metadata)
        grads = torch.autograd.grad(output, local_inputs, do[shard])
    conv_channels = channels // world if backend is ulysses else channels
    assert [call.args[0].size(-1) for call in convolution.call_args_list] == (
        [3 * conv_channels] if concat_qkv else [conv_channels] * 3
    )
    for grad in grads[5:]:
        dist.all_reduce(grad, group=cp_group)
    for value, ref in zip((output.detach(), *grads), reference, strict=True):
        _assert_bf16_close(value, ref)
