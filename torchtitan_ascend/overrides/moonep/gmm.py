# SPDX-License-Identifier: BSD-3-Clause
"""Ascend grouped GEMMs in the stored expert [group, out, in] orientation."""

import torch


def rows_mm(input_rows, weight_projection, group_end_offsets, *, transpose=True):
    """Only mapped home and slot groups have tokens in the global projection."""
    import torch_npu

    weight = weight_projection.full_weight
    return torch_npu.npu_grouped_matmul(
        [input_rows],
        [weight.transpose(-2, -1) if transpose else weight],
        bias=None,
        group_list=group_end_offsets,
        split_item=2,
        group_type=0,
        group_list_type=0,
    )[0]


def weight_grad(grad_output_rows, input_rows, group_end_offsets):
    """Accumulate partial expert gradients in FP32 before MoonEP reduces them."""
    import torch_npu

    # An expert can span ranks. Rounding each partial product to BF16 before
    # the home/slot reduction loses information even with an FP32 reduce pool.
    # Only the compact [local, slots] rows can be cleared and written safely.
    target = input_rows.new_zeros(
        (group_end_offsets.numel(), grad_output_rows.size(-1), input_rows.size(-1)),
        dtype=torch.float32,
    )
    return torch_npu.npu_grouped_matmul_add_(
        target,
        grad_output_rows,
        input_rows,
        group_end_offsets,
        transpose_x=True,
    )
