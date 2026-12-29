# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch
from torch.testing._internal.common_utils import DeterministicGuard
from torch.utils._pytree import tree_leaves, tree_map

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.qwen3_8_flash_next import build_model_config
from torchtitan.models.qwen3_8_flash_next.attention import (
    QSAIndexerLoss,
    QSAIndexMetadata,
)

from torchtitan_ascend.device import get_device_name

pytestmark = pytest.mark.skipif(
    not torch.npu.is_available() or not get_device_name().startswith("Ascend950"),
    reason="NPU graph replay is tested on Ascend 950",
)

_NUM_TOKENS = 256


def _layout(lengths, padded):
    positions = torch.cat([torch.arange(n) for n in lengths]).to("npu")
    padding = torch.zeros(_NUM_TOKENS, dtype=torch.bool, device="npu")
    padding[padded] = True
    metadata = QSAIndexMetadata.from_inputs(
        positions, padding_mask_T=padding, compress_ratio=4
    )
    return positions, padding, metadata


def test_indexer_graph_replay_refreshes_document_layout():
    """A captured indexer step replays a new document layout exactly.

    Guards the static-shape QSA metadata: capture fails on a host sync, and
    replay is wrong if any metadata shape depends on the captured batch.
    """
    torch.manual_seed(0)
    config = build_model_config(
        "debugmodel",
        seq_len=_NUM_TOKENS,
        parallelism=ParallelismConfig(),
        indexer_loss=QSAIndexerLoss.Config(coeff=1.0),
    )
    indexer = config.layers[3].attention.indexer.build().to("npu")
    indexer.init_states()
    for parameter in indexer.parameters():
        parameter.data = parameter.data.bfloat16()
    x = torch.randn(
        _NUM_TOKENS, indexer.index_qk_proj.in_features, device="npu"
    ).bfloat16()
    # Two documents with trailing padding, then four with padding inside one.
    captured = _layout((100, 156), slice(236, None))
    replayed = _layout((40, 60, 70, 86), slice(50, 58))
    assert captured[2].block_indices_GR.shape == replayed[2].block_indices_GR.shape
    # RoPE's eager bounds check synchronizes the NPU stream during capture.
    # Validate both layouts first, then trace RoPE with the same eager kernels.
    for positions, _, _ in (captured, replayed):
        assert positions.max().item() < indexer.rope.cache.shape[0]
    indexer.rope.compile(backend="eager", fullgraph=True)

    def step(positions, padding, metadata):
        del padding  # metadata already encodes it
        selected, scores = indexer(
            x,
            positions=positions,
            metadata=metadata,
        )
        loss = scores.masked_fill(~scores.isfinite(), 0).float().square().sum()
        return selected, loss, torch.autograd.grad(loss, list(indexer.parameters()))

    # Flash-Next selects the reference indexer on NPU.
    with DeterministicGuard(True):
        expected = tree_map(torch.Tensor.detach, step(*replayed))
        static = tree_map(torch.Tensor.clone, captured)
        stream = torch.npu.Stream()
        stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(stream):
            for _ in range(3):
                step(*static)
        torch.npu.current_stream().wait_stream(stream)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            actual = step(*static)
        for target, source in zip(
            tree_leaves(static), tree_leaves(replayed), strict=True
        ):
            target.copy_(source)
        graph.replay()
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
