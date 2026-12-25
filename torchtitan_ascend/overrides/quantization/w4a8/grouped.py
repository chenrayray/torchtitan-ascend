# SPDX-License-Identifier: BSD-3-Clause
"""W4A8 grouped computation: R rows, E experts, I/O input/output widths."""

from dataclasses import dataclass
from typing import cast

import torch
from torchtitan.models.common.linear import GroupedLinear

from torchtitan_ascend.device import require_device

from .backend import load_w4a8_backend


class W4A8GroupedLinear(GroupedLinear):
    """Keep native forward, master weights, initialization and remat metadata."""

    group_size: int
    in_features: int
    out_features: int
    num_linears: int

    @dataclass(kw_only=True, slots=True)
    class Config(GroupedLinear.Config):
        def __post_init__(self) -> None:
            config = cast(GroupedLinear.Config, self)
            if (
                min(
                    config.group_size,
                    config.in_features,
                    config.out_features,
                    config.num_linears,
                )
                <= 0
                or config.in_features % 64
                or (config.num_linears * config.out_features) % 64
            ):
                raise ValueError(
                    "W4A8 requires positive dimensions and K/N aligned to 64"
                )

    def __init__(self, config: Config) -> None:
        require_device("Ascend950", feature="W4A8 QAT")
        self._w4a8_grouped_mm = load_w4a8_backend()
        super().__init__(config)

    def _grouped_mm(
        self,
        *,
        input_RI: torch.Tensor,
        weight_EOI: torch.Tensor,
        offsets_E: torch.Tensor,
    ) -> torch.Tensor:
        if input_RI.ndim != 2 or input_RI.shape[1] != self.in_features:
            raise ValueError("W4A8 requires input [R, I]")
        # Native weight has three axes [E, O, I]. E counts local experts
        # after EP sharding and must be nonzero even if no tokens arrive.
        # O is the combined output width of the packed projections, and I
        # is their shared input width.
        if (
            weight_EOI.ndim != 3
            or weight_EOI.shape[0] == 0
            or weight_EOI.shape[1:]
            != (
                self.num_linears * self.out_features,
                self.in_features,
            )
        ):
            raise ValueError("W4A8 requires flattened native weight [E, O, I]")
        # Expect one cumulative end offset per local expert.
        if (
            offsets_E.ndim != 1
            or offsets_E.numel() != weight_EOI.shape[0]
            or offsets_E.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError(
                "W4A8 requires one integer cumulative end-offset per expert"
            )
        if input_RI.size(0) == 0:
            # An empty receive rank must still participate in dispatch backward.
            zero = input_RI.sum() + weight_EOI[:0].sum()
            return input_RI.new_empty((0, weight_EOI.size(1))) + zero.to(input_RI.dtype)
        # Native dispatch owns offset values. Do not read device scalars here.
        # Dynamic MX quantization accepts the strided EIO view, including
        # square projections, so no contiguous weight copy is needed.
        return self._w4a8_grouped_mm(
            x=input_RI,
            weight=weight_EOI.bfloat16().transpose(-2, -1),
            group_list=offsets_E,
            block_size=32,
        )
