# SPDX-License-Identifier: BSD-3-Clause
"""NPU checks for the V4.1 fused sliding window attention override."""

import pytest
import torch
from torchtitan.models.common.attention import VarlenAttentionMetadata
from torchtitan.models.deepseek_v4.attention import gather_attn

from torchtitan_ascend.overrides.deepseek_v4_1.swa import AscendSlidingWindowAttention


@pytest.mark.npu
def test_swa_fused_matches_reference():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("requires one visible Ascend NPU and sparse_flash_mla")
    pytest.importorskip("cann_ops_transformer")
    torch.manual_seed(7)
    heads, dim, window, tokens = 64, 512, 128, 2048
    q = torch.randn(tokens, heads, dim).npu().bfloat16().requires_grad_(True)
    kv = torch.randn(tokens, dim).npu().bfloat16().requires_grad_(True)
    sink = (torch.randn(heads).npu().float() * 0.1).requires_grad_(True)
    cu = torch.tensor([0, 1024, tokens], dtype=torch.int32).npu()
    module = AscendSlidingWindowAttention(
        AscendSlidingWindowAttention.Config(
            window_size=window,
            softmax_scale=dim**-0.5,
            compress_ratio=0,
            aux_loss=None,
        )
    ).npu()
    metadata = VarlenAttentionMetadata(cu_seq_q=cu, cu_seq_k=cu, max_q=1024, max_k=1024)

    out = module(q, kv, sink, attention_metadata=metadata)
    reference = (
        gather_attn(
            q.transpose(0, 1).unsqueeze(0),
            kv[None, None],
            torch.empty(0, dim, dtype=kv.dtype).npu()[None, None],
            torch.empty(1, tokens, 0, dtype=torch.int32).npu(),
            attention_sink=sink,
            sliding_window_size=window,
            cu_seqlens=cu,
            cu_seqlens_k=cu,
            scale=dim**-0.5,
            impl="reference",
        )[0]
        .squeeze(0)
        .transpose(0, 1)
    )
    torch.testing.assert_close(out.float(), reference.float(), atol=2e-2, rtol=0.05)

    # The fused backward must match the reference gradients of q, kv and sink
    # within the same dtype-based band as the CSA2 kernel tests.
    weights = torch.linspace(0.1, 1.0, tokens, device=out.device).reshape(tokens, 1, 1)
    inputs = (q, kv, sink)
    grads = torch.autograd.grad((out * weights).sum(), inputs)
    ref_grads = torch.autograd.grad((reference * weights).sum(), inputs)
    for actual, expected in zip(grads, ref_grads, strict=True):
        tolerance = 5e-3 if actual.dtype == torch.float32 else 0.25
        torch.testing.assert_close(
            actual.float(), expected.float(), atol=tolerance, rtol=0.02
        )
