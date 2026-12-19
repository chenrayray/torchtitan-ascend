# SPDX-License-Identifier: BSD-3-Clause
"""Shared Ascend grouped GEMM helpers."""

import torch


def weight_grad(grad_output_rows, input_rows, group_end_offsets, *, direct=False):
    """Contract tokens in one K-split GEMM, returning [group, out, in]."""
    import torch_npu

    # dY.T @ X produces the target order directly. Keep X.T @ dY for
    # callers that rely on the original layout and arithmetic.
    left, right = (
        (grad_output_rows, input_rows) if direct else (input_rows, grad_output_rows)
    )
    result = torch_npu.npu_grouped_matmul(
        [left.t()],
        [right],
        bias=None,
        group_list=group_end_offsets.to(torch.int64),
        split_item=3,
        group_type=2,
        group_list_type=0,
    )[0]
    return result if direct else result.transpose(-2, -1)
