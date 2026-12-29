# SPDX-License-Identifier: BSD-3-Clause
"""CPU accounting regressions; no accelerator kernels or training are run."""

from dataclasses import replace

from torchtitan.config.parallelism import ParallelismConfig

from torchtitan_ascend.models.kimi_k3_1 import build_model_config
from torchtitan_ascend.models.kimi_k3_1.dsa import KimiDSAAttention


def test_dsa_indexer_selection_training_and_teacher_are_separate():
    config = build_model_config(
        "debugmodel",
        parallelism=ParallelismConfig(enable_sequence_parallel=False),
        seq_len=1152,
    )
    attention = next(
        layer.attention
        for layer in config.layers
        if isinstance(layer.attention, KimiDSAAttention.Config)
    )
    no_aux = replace(
        attention, inner_attention=replace(attention.inner_attention, aux_loss=None)
    )
    indexer, inner = attention.indexer, attention.inner_attention
    length = 4096
    selected = min(length, indexer.index_topk)
    expected_aux = (
        6 * indexer.num_index_heads * indexer.index_head_dim
        + 2 * inner.n_heads * (inner.kv_lora_rank + inner.qk_rope_head_dim)
    ) * selected
    assert (
        attention.flops_per_token(length) - no_aux.flops_per_token(length)
        == expected_aux
    )
