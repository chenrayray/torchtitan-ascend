# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Copyright (c) 2023, Driss Guessous
# SPDX-License-Identifier: BSD-3-Clause
# Portions of the reference fallback are adapted from Attention Gym.
# The full BSD 3-Clause terms are in LICENSE-BSD-3-Clause.

"""Model-local support for separate sparse values with Attention Gym 0.0.17."""

import torch


def _reference_gather_attn_sparse_v(
    query: torch.Tensor,
    sparse_kv: torch.Tensor,
    kv_indices: torch.Tensor,
    sparse_v: torch.Tensor,
    *,
    scale: float,
) -> torch.Tensor:
    """Reference gather with separate values, matching attn-gym 0.0.20."""
    batch, heads, tokens, dim = query.shape
    kv_heads = sparse_kv.shape[1]
    sparse_valid = torch.ge(kv_indices, 0) & torch.lt(kv_indices, sparse_kv.shape[2])
    indices = torch.where(sparse_valid, kv_indices, 0).long()
    valid = sparse_valid[:, None, :, :, None]
    accumulation_dtype = torch.promote_types(query.dtype, torch.float32)

    def gather_slots(sparse):
        kv = torch.cat(
            (sparse, sparse.new_zeros((batch, kv_heads, 1, sparse.shape[-1]))), dim=2
        )
        # A sentinel row keeps even a zero-capacity pool indexable.
        safe_indices = torch.where(sparse_valid, indices, kv.shape[2] - 1)
        slots = kv[
            torch.arange(batch, device=query.device)[:, None, None, None],
            torch.arange(kv_heads, device=query.device)[None, :, None, None],
            safe_indices[:, None],
        ]
        return torch.where(valid, slots, 0).to(accumulation_dtype)

    def grouped(tensor):
        return (
            tensor.reshape(batch, kv_heads, heads // kv_heads, tokens, tensor.shape[-1])
            .permute(0, 1, 3, 2, 4)
            .to(accumulation_dtype)
        )

    slots = gather_slots(sparse_kv)
    logits = torch.matmul(grouped(query), slots.transpose(-2, -1))
    logits = (
        (logits * scale)
        .permute(0, 1, 3, 2, 4)
        .reshape(batch, heads, tokens, indices.shape[-1])
    )
    logits = logits.masked_fill(~valid.squeeze(-1), float("-inf"))

    # Same inlined sink softmax as the packed patch, with a -inf sink.
    sink = torch.full((heads,), float("-inf"), dtype=query.dtype, device=query.device)
    sink = sink.to(logits.dtype)[None, :, None, None]
    sinked_logits = torch.cat((logits, sink.expand(*logits.shape[:-1], 1)), dim=-1)
    empty = torch.isneginf(sinked_logits).all(dim=-1, keepdim=True)
    safe_logits = torch.where(empty, 0, sinked_logits)
    probabilities = torch.where(empty, 0, torch.softmax(safe_logits, dim=-1))[..., :-1]
    probabilities = probabilities.to(query.dtype)

    grouped_probabilities = probabilities.reshape(
        batch, kv_heads, heads // kv_heads, tokens, indices.shape[-1]
    ).permute(0, 1, 3, 2, 4)
    values = gather_slots(sparse_v)
    output = torch.matmul(grouped_probabilities.to(accumulation_dtype), values)
    output = output.permute(0, 1, 3, 2, 4).reshape(batch, heads, tokens, dim)
    return output.to(query.dtype)
