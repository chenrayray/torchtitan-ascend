# SPDX-License-Identifier: BSD-3-Clause
"""Convert explicitly selected projections to Ascend MXFP8 configs."""

from collections.abc import Collection
from dataclasses import dataclass

from torchtitan.config import derive
from torchtitan.models.base.module import Module
from torchtitan.models.common.linear import GroupedLinear, Linear

from ..base import AscendLinearQuantizationTransform, AscendQuantizationTransform
from ..projections import replace_projection_configs


@dataclass(kw_only=True, slots=True)
class MXFP8LinearTransform(AscendLinearQuantizationTransform):
    """Quantize the selected Linear and TP Linear projections."""

    fqns: Collection[str]

    def transform(self, model: Module.Config) -> Module.Config:
        from .linear import mxfp8_linear_config

        return replace_projection_configs(
            model, self.fqns, Linear.Config, mxfp8_linear_config
        )


@dataclass(kw_only=True, slots=True)
class MXFP8GroupedLinearTransform(AscendQuantizationTransform):
    """Quantize the selected routed expert projections."""

    fqns: Collection[str]

    def transform(self, model: Module.Config) -> Module.Config:
        from .grouped import AscendMXFP8GroupedLinear

        return replace_projection_configs(
            model,
            self.fqns,
            GroupedLinear.Config,
            lambda config: derive(config, AscendMXFP8GroupedLinear.Config),
        )
