# SPDX-License-Identifier: BSD-3-Clause
"""MXFP8 grouped projection: R routed rows, E experts, I/O feature widths."""

from dataclasses import dataclass
from functools import cache
from typing import cast

import spmd_types as spmd
import torch
from torchtitan.models.common.linear import GroupedLinear

from torchtitan_ascend.device import require_device
from torchtitan_ascend.overrides.quantization.mxfp8 import (
    MXFP8_BLOCK_SIZE,
    MXFP8_FORMAT,
)


@cache
def _load_grouped_backend():
    from torchao_ascend.features.training.mxfp8 import (
        mx_quant_group_gemm,
        MXFP8LinearConfig,
    )
    from torchao_ascend.features.training.mxfp8.grouped_matmul import MxGroupedMatmul

    spmd.register_local_autograd_function(MxGroupedMatmul)
    return mx_quant_group_gemm, MXFP8LinearConfig


class AscendMXFP8GroupedLinear(GroupedLinear):
    """Use TorchAO-Ascend for local training GEMMs inside the native remat region."""

    in_features: int
    out_features: int
    num_linears: int
    weight: torch.Tensor

    @dataclass(kw_only=True, slots=True)
    class Config(GroupedLinear.Config):
        def __post_init__(self) -> None:
            config = cast(GroupedLinear.Config, self)
            if min(
                config.group_size,
                config.in_features,
                config.out_features,
                config.num_linears,
            ) <= 0 or (
                config.in_features % MXFP8_BLOCK_SIZE
                or (config.num_linears * config.out_features) % MXFP8_BLOCK_SIZE
            ):
                raise ValueError(
                    "MXFP8 grouped linear requires positive dimensions and K/N aligned to 32"
                )

    def __init__(self, config: Config) -> None:
        require_device("Ascend950", feature="MXFP8 grouped linear")
        grouped_mm, config_cls = _load_grouped_backend()
        super().__init__(config)
        self._mxfp8_grouped_mm = grouped_mm
        # The plugin computes local GEMMs. TorchTitan manages the parameter all-gather.
        self._quant_config = config_cls(
            quant_format=MXFP8_FORMAT,
            block_size=MXFP8_BLOCK_SIZE,
            enable_fsdp_low_precision_all_gather=False,
        )

    def _grouped_mm(
        self,
        *,
        input_RI: torch.Tensor,
        weight_EOI: torch.Tensor,
        offsets_E: torch.Tensor,
    ) -> torch.Tensor:
        if (
            input_RI.ndim != 2
            or input_RI.size(1) != self.in_features
            or input_RI.dtype != torch.bfloat16
        ):
            raise ValueError("MXFP8 grouped linear requires BF16 input [R, I]")
        # EP uses the local expert dimension rather than the global group_size.
        if (
            offsets_E.ndim != 1
            or offsets_E.numel() != weight_EOI.size(0)
            or offsets_E.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError(
                "MXFP8 requires one integer cumulative end-offset per local expert"
            )
        if input_RI.size(0) == 0:
            # An empty receive rank still participates in dispatch backward.
            zero = input_RI.sum() + weight_EOI[:0].sum()
            return input_RI.new_empty((0, weight_EOI.size(1))) + zero.to(input_RI.dtype)

        return self._mxfp8_grouped_mm(
            x=input_RI,
            weight=weight_EOI.to(torch.bfloat16),
            group_list=offsets_E.to(torch.int64),
            config=self._quant_config,
            grad_enabled=torch.is_grad_enabled(),
            group_list_type=0,
            weight_layout="EOI",
        )
