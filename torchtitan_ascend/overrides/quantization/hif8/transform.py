# SPDX-License-Identifier: BSD-3-Clause
"""Convert explicitly selected model projections to HIF8 config nodes."""

from dataclasses import dataclass

from torchtitan.config import derive
from torchtitan.config.transform import ModelConfigTransform
from torchtitan.models.base.module import Module
from torchtitan.models.common.linear import GroupedLinear, Linear

from ..projections import replace_projection_configs
from .config import HIF8Config
from .grouped import AscendHIF8GroupedLinear
from .linear import hif8_linear_config


@dataclass(kw_only=True, slots=True)
class HIF8Transform(ModelConfigTransform):
    dense: frozenset[str] = frozenset()
    grouped: frozenset[str] = frozenset()
    quantization: HIF8Config = HIF8Config()

    def transform(self, model: Module.Config) -> Module.Config:
        def dense_config(config: Linear.Config) -> Linear.Config:
            return hif8_linear_config(config, quantization=self.quantization)

        def grouped_config(config: GroupedLinear.Config) -> GroupedLinear.Config:
            return derive(
                config, AscendHIF8GroupedLinear.Config, quantization=self.quantization
            )

        return replace_projection_configs(
            model,
            dense=self.dense,
            grouped=self.grouped,
            dense_config=dense_config,
            grouped_config=grouped_config,
        )
