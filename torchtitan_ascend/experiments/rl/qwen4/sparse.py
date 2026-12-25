# SPDX-License-Identifier: BSD-3-Clause
"""Fixed-order Qwen4 text attention for dense and sparse prefixes.

Adapted from the q4_sparse_attention partial softmax in wangx700/vllm-ascend
7f70843. Use the actual causal group IDs from each model. The 65 tiles and
the final FP32 reduction tree are the same for prefill and decode.
"""

import torch
from vllm.triton_utils import tl, triton

from .consistent_qsa import ordered_groups


@triton.jit
def _partials(
    q,
    k,
    v,
    groups,
    table,
    requests,
    positions,
    lengths,
    active,
    tmp,
    qr,
    qh,
    qd,
    kp,
    kt,
    kd,
    vp,
    vt,
    vd,
    gr,
    gc,
    tr,
    tc,
    rs,
    ps,
    ls,
    nreq,
    npage,
    rows,
    columns,
    HEADS: tl.constexpr,
    TILES: tl.constexpr,
    D: tl.constexpr,
):
    task = tl.program_id(0)
    while task < rows * HEADS * TILES:
        row = tl.load(active + task // (HEADS * TILES))
        head = (task // TILES) % HEADS
        req = tl.load(requests + row * rs)
        req = tl.where(req < 0, req + nreq, req)
        limit = tl.load(lengths + req * ls, mask=(req >= 0) & (req < nreq), other=0)
        visible = tl.minimum(tl.load(positions + row * ps) + 1, limit)
        j = (task % TILES) * 32 + tl.arange(0, 32)
        # First 512 entries address four-token groups. The last three
        # entries address individual tokens in the incomplete group.
        col = tl.where(j < 2048, j // 4, 512 + j - 2048)
        group = tl.load(groups + row * gr + col * gc, mask=j < 2051, other=-1)
        token = tl.where(j < 2048, group * 4 + j % 4, group)
        logical = token // 128
        valid = (token >= 0) & (token < visible) & (logical < columns)
        page = tl.load(table + req * tr + logical * tc, mask=valid, other=-1)
        valid = valid & (page >= 0) & (page < npage)
        page = tl.maximum(page, 0).to(tl.int64)
        slot = tl.maximum(token, 0) % 128
        d = tl.arange(0, D)
        query = tl.load(q + row * qr + head * qh + d * qd).to(tl.float32)
        keys = tl.load(
            k + (page * kp + slot * kt)[:, None] + d[None, :] * kd,
            mask=valid[:, None],
            other=0,
        ).to(tl.float32)
        score = tl.sum(keys * query[None, :], axis=1) * 0.0625
        score = tl.where(valid, score, -float("inf"))
        high = tl.max(score, axis=0)
        weights = tl.where(
            valid, tl.exp(score - tl.where(high == -float("inf"), 0.0, high)), 0.0
        )
        values = tl.load(
            v + (page * vp + slot * vt)[:, None] + d[None, :] * vd,
            mask=valid[:, None],
            other=0,
        ).to(tl.float32)
        base = tmp + task * (D + 2)
        tl.store(base + d, tl.sum(weights[:, None] * values, axis=0))
        tl.store(base + D, high)
        tl.store(base + D + 1, tl.sum(weights, axis=0))
        task += tl.num_programs(0)


@triton.jit
def _merge(
    tmp,
    active,
    out,
    rows,
    out_r,
    out_h,
    out_d,
    HEADS: tl.constexpr,
    TILES: tl.constexpr,
    D: tl.constexpr,
):
    task = tl.program_id(0)
    while task < rows * HEADS * 8:
        row = tl.load(active + task // (HEADS * 8))
        head = task // 8 % HEADS
        d = task % 8 * 32 + tl.arange(0, 32)
        idx = tl.arange(0, 128)
        base = tmp + (task // 8 * TILES + idx) * (D + 2)
        highs = tl.load(base + D, mask=idx < TILES, other=-float("inf"))
        peak = tl.max(highs, axis=0)
        scale = tl.where(highs == -float("inf"), 0.0, tl.exp(highs - peak))
        sums = tl.load(base + D + 1, mask=idx < TILES, other=0.0)
        den = tl.sum(sums * scale, axis=0)
        numerator = tl.load(
            base[:, None] + d[None, :], mask=idx[:, None] < TILES, other=0.0
        )
        result = tl.sum(numerator * scale[:, None], axis=0) / den
        tl.store(out + row * out_r + head * out_h + d * out_d, result)
        task += tl.num_programs(0)


def fixed_sparse_rows(
    q, k, v, groups, table, requests, positions, lengths, active, out
):
    """Reduce the same 65 tiles for every active query, including short prefixes."""
    if not active.numel():
        return out
    if k.shape[1:3] == (1, 128):
        k, v = k.transpose(1, 2), v.transpose(1, 2)
    if (
        q.shape[1:] != (4, 256)
        or not (q.dtype == k.dtype == v.dtype == out.dtype == torch.bfloat16)
        or q.shape != out.shape
        or k.shape[1:] != (128, 1, 256)
        or k.shape != v.shape
        or groups.shape != (len(q), 515)
    ):
        raise ValueError("Expected the Qwen4 TP4 text attention layout")
    # Bound the FP32 workspace independently of the packed prefill size.
    num_rows = min(active.numel(), 512)
    tmp = torch.empty((num_rows, 4, 65, 258), device=q.device, dtype=torch.float32)
    for batch in active.split(num_rows):
        rows = batch.numel()
        _partials[(72,)](
            q,
            k,
            v,
            groups,
            table,
            requests,
            positions,
            lengths,
            batch,
            tmp,
            *q.stride(),
            k.stride(0),
            k.stride(1),
            k.stride(3),
            v.stride(0),
            v.stride(1),
            v.stride(3),
            *groups.stride(),
            *table.stride(),
            requests.stride(0),
            positions.stride(0),
            lengths.stride(0),
            len(lengths),
            len(k),
            rows,
            table.shape[1],
            4,
            65,
            256,
        )
        _merge[(72,)](tmp, batch, out, rows, *out.stride(), 4, 65, 256)
    return out


def qsa_gbsa_attention(
    query,
    key_cache,
    value_cache,
    compact_indices,
    block_table,
    token_to_req,
    logical_positions,
    seq_lens,
    output,
    prepared_metadata=None,
    *,
    query_start_loc=None,
    max_query_len=None,
):
    """vLLM's BF16 QSA entry point. Row positions define causal visibility."""
    active = torch.arange(len(query), device=query.device, dtype=torch.int32)
    return fixed_sparse_rows(
        query,
        key_cache,
        value_cache,
        ordered_groups(compact_indices),
        block_table,
        token_to_req,
        logical_positions,
        seq_lens,
        active,
        output,
    )
