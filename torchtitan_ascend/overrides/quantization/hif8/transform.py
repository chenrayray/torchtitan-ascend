# SPDX-License-Identifier: BSD-3-Clause
"""Convert explicitly selected model projections to HIF8 config nodes."""

from collections.abc import Collection
from dataclasses import dataclass

from torchtitan.config import derive
from torchtitan.models.base.module import Module
from torchtitan.models.common.linear import GroupedLinear, Linear

from ..base import AscendLinearQuantizationTransform, AscendQuantizationTransform
from ..projections import replace_projection_configs
from .config import HIF8Config, validate_hif8_config
from .grouped import AscendHIF8GroupedLinear
from .linear import hif8_linear_config


@dataclass(kw_only=True, slots=True)
class HIF8LinearTransform(AscendLinearQuantizationTransform):
    fqns: Collection[str]
    quantization: HIF8Config = HIF8Config()

    def __post_init__(self) -> None:
        validate_hif8_config(self.quantization)

    def transform(self, model: Module.Config) -> Module.Config:
        return replace_projection_configs(
            model,
            self.fqns,
            Linear.Config,
            lambda config: hif8_linear_config(config, quantization=self.quantization),
        )


@dataclass(kw_only=True, slots=True)
class HIF8GroupedLinearTransform(AscendQuantizationTransform):
    fqns: Collection[str]
    quantization: HIF8Config = HIF8Config()

    def __post_init__(self) -> None:
        validate_hif8_config(self.quantization)

    def transform(self, model: Module.Config) -> Module.Config:
        return replace_projection_configs(
            model,
            self.fqns,
            GroupedLinear.Config,
            lambda config: derive(
                config, AscendHIF8GroupedLinear.Config, quantization=self.quantization
            ),
        )
