# Copyright (c) 2023, Driss Guessous
# SPDX-License-Identifier: BSD-3-Clause
# Wrapped reference: Attention Gym 0.0.21, BSD-3-Clause (see LICENSE).
# https://github.com/meta-pytorch/attention-gym/blob/8491af2a7f3a6bc619f37f5dc4050fd76695e6ea/attn_gym/sparse/gather_attn/impl/reference.py

"""Use a flattened embedding lookup for attn_gym's KV gather on NPU.

The reference uses advanced indexing over batch, head and slot. On NPU this
dispatches to AI_CPU Index in forward and IndexPutWithSortV2 in backward.
Replace just this lookup so autograd uses embedding_dense_backward. Attention
Gym retains the masking, softmax, RoPE and value handling.
"""

from functools import wraps

import torch
from torch.nn import functional as F
from torch.overrides import TorchFunctionMode

from torchtitan_ascend.patches import patch


class _KVLookup(TorchFunctionMode):
    """Intercept kv[batch, head, slot] only inside the reference call."""

    def __torch_function__(self, func, types, args: tuple = (), kwargs=None):
        if func is torch.Tensor.__getitem__:
            table, index = args
            if (
                table.ndim == 4
                and isinstance(index, tuple)
                and len(index) == 3
                and all(isinstance(i, torch.Tensor) for i in index)
            ):
                # The reference has already mapped invalid slots to a sentinel.
                batch, head, slot = index
                row = (batch * table.size(1) + head) * table.size(2) + slot
                return F.embedding(row, table.flatten(0, 2))
        return func(*args, **(kwargs or {}))


@patch(
    target="attn_gym.sparse.gather_attn.impl.reference:gather_attn",
    kind="wrap",
    deferred=True,
)
def apply(original):
    @wraps(original)
    def gather_attn(query, *args, **kwargs):
        if query.device.type != "npu":
            return original(query, *args, **kwargs)
        with _KVLookup():
            return original(query, *args, **kwargs)

    return gather_attn
