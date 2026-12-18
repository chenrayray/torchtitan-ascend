# SPDX-License-Identifier: BSD-3-Clause
"""MXFP8 training format shared by dense and grouped projections."""

from dataclasses import dataclass

import torch
from torchtitan.config import derive
from torchtitan.config.transform import ModelConfigTransform
from torchtitan.models.base.module import Module
from torchtitan.models.common.linear import GroupedLinear

from .projections import replace_projection_configs

MXFP8_FORMAT = "E4M3"
MXFP8_DTYPE = torch.float8_e4m3fn
MXFP8_BLOCK_SIZE = 32


@dataclass(kw_only=True, slots=True)
class MXFP8Transform(ModelConfigTransform):
    """Convert explicitly selected projections while retaining BF16 communication."""

    dense: frozenset[str] = frozenset()
    grouped: frozenset[str] = frozenset()

    def transform(self, model: Module.Config) -> Module.Config:
        from .mxfp8_grouped import AscendMXFP8GroupedLinear
        from .mxfp8_linear import mxfp8_linear_config

        def grouped_config(config: GroupedLinear.Config) -> GroupedLinear.Config:
            return derive(config, AscendMXFP8GroupedLinear.Config)

        return replace_projection_configs(
            model,
            dense=self.dense,
            grouped=self.grouped,
            dense_config=mxfp8_linear_config,
            grouped_config=grouped_config,
        )
