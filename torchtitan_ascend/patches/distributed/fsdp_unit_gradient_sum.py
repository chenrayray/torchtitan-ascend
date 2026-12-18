# SPDX-License-Identifier: BSD-3-Clause
"""Avoid a redundant HCCL premultiply for an explicit unit gradient divisor."""

from __future__ import annotations

from functools import wraps
from typing import TYPE_CHECKING

from torchtitan_ascend.patches import patch

if TYPE_CHECKING:
    import torch
    import torch.distributed as dist


@patch(
    target=(
        "torch.distributed.fsdp._fully_shard._fsdp_collectives:"
        "_get_gradient_divide_factors"
    ),
    deferred=True,
)
def _wrap_gradient_divide_factors(original):
    from torch import bfloat16, float32
    from torch.distributed import ReduceOp

    @wraps(original)
    def get_gradient_divide_factors(
        reduce_scatter_group: dist.ProcessGroup | None,
        all_reduce_group: dist.ProcessGroup | None,
        reduce_dtype: torch.dtype,
        device_type: str = "",
        factor: float | None = None,
        force_sum_reduction_for_comms: bool = False,
    ):
        if (
            factor == 1.0
            and reduce_dtype in (float32, bfloat16)
            and not force_sum_reduction_for_comms
            and device_type != "mtia"
        ):
            return None, None, ReduceOp.SUM, ReduceOp.SUM

        return original(
            reduce_scatter_group,
            all_reduce_group,
            reduce_dtype,
            device_type,
            factor,
            force_sum_reduction_for_comms,
        )

    return get_gradient_divide_factors
