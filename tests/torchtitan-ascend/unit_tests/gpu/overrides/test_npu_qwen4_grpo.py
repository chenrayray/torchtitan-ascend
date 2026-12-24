# SPDX-License-Identifier: BSD-3-Clause
"""Compare Qwen4 full-sequence QSA with paged TP4 decode on Ascend 950."""

import pytest
import torch


def test_fixed_qsa_prefill_and_decode(ascend950):
    pytest.importorskip("vllm")
    from torchtitan_ascend.experiments.rl.qwen4_native.consistent_qsa import _FixedQSA
    from torchtitan_ascend.experiments.rl.qwen4_native.sparse import qsa_gbsa_attention

    generator = torch.Generator().manual_seed(42)
    length = 2176
    pos = torch.arange(length, dtype=torch.int32)
    cols = torch.arange(512, dtype=torch.int32)
    groups = torch.where(cols < (pos[:, None] + 1) // 4, cols, -1)
    # Drop the oldest four tokens once the 513th group is complete.
    groups[2051:] = cols + 1
    q = torch.randn(length, 16, 256, generator=generator).bfloat16()
    k, v = torch.randn(2, length, 2, 256, generator=generator).bfloat16()
    # Small integers sum exactly in FP32 under uniform attention weights.
    v[:, 0] = torch.randint(-8, 9, (length, 256), generator=generator)
    check = [0, 2, 3, 127, 128, 511, 512, 2046, 2047, 2048, 2050, 2051, 2053]
    q[check, 0] = 0
    full = _FixedQSA.apply(
        q.npu(), k.npu(), v.npu(), groups.npu(), (pos >= 2054).npu()
    ).cpu()
    assert full[2054:].eq(0).all()
    assert full[:2054].isfinite().all()
    for i in check:
        start = 4 if i >= 2051 else 0
        expected = v[start : i + 1, 0].double().mean(0).bfloat16()
        torch.testing.assert_close(full[i, 0], expected, rtol=0, atol=0)

    # Reverse the physical pages and group order, keeping residual IDs separate.
    table = torch.arange(length // 128 - 1, -1, -1, dtype=torch.int32)[None].npu()
    for rank in range(4):
        keys, values = [
            x[:, rank // 2].reshape(-1, 1, 128, 256).flip(0).npu() for x in (k, v)
        ]
        heads = slice(4 * rank, 4 * rank + 4)
        for rows in (check, [128], [2047], [2053]):
            p = pos[rows]
            tail = (p[:, None] + 1) // 4 * 4 + torch.arange(3, dtype=torch.int32)
            compact = torch.cat(
                (groups[rows].flip(1), tail.masked_fill(tail > p[:, None], -1)), 1
            )
            query = q[rows, heads].contiguous().npu()
            decoded = qsa_gbsa_attention(
                query,
                keys,
                values,
                compact.npu(),
                table,
                torch.zeros_like(p).npu(),
                p.npu(),
                torch.tensor([2054], dtype=torch.int32).npu(),
                torch.empty_like(query),
            )
            assert torch.equal(
                decoded.cpu().view(torch.int16), full[rows, heads].view(torch.int16)
            )
