# SPDX-License-Identifier: BSD-3-Clause
"""HIF8 grouped projection: R routed rows, E experts, I/O feature widths."""

from dataclasses import dataclass
from typing import cast

import torch
from torchtitan.models.common.linear import GroupedLinear

from torchtitan_ascend.device import require_device

from . import backend
from .config import HIF8Config


class AscendHIF8GroupedLinear(GroupedLinear):
    @dataclass(kw_only=True, slots=True)
    class Config(GroupedLinear.Config):
        quantization: HIF8Config = HIF8Config()

        def __post_init__(self) -> None:
            config = cast(GroupedLinear.Config, self)
            if (
                min(
                    config.group_size,
                    config.num_linears,
                    config.in_features,
                    config.out_features,
                )
                <= 0
            ):
                raise ValueError("HIF8 grouped linear requires positive dimensions")

    def __init__(self, config: Config):
        require_device("Ascend950", feature="HIF8 grouped linear")
        super().__init__(config)
        _, grouped, _, config_cls = backend._load_hif8_backend()
        self._hif8_grouped_mm = grouped
        self._quant_config = config_cls(
            input_dst_type_max=config.quantization.input_dst_type_max,
            weight_dst_type_max=config.quantization.weight_dst_type_max,
            grad_dst_type_max=config.quantization.grad_dst_type_max,
            compute_dtype=torch.bfloat16,
        )

    def _grouped_mm(
        self,
        *,
        input_RI: torch.Tensor,
        weight_EOI: torch.Tensor,
        offsets_E: torch.Tensor,
    ) -> torch.Tensor:
        return self._hif8_grouped_mm(
            input_RI, weight_EOI, offsets_E, config=self._quant_config, trans_b=True
        ).to(input_RI.dtype)
