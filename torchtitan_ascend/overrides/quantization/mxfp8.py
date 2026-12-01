# SPDX-License-Identifier: Apache-2.0
"""MXFP8 training format shared by dense and grouped projections."""

from collections import Counter
from dataclasses import dataclass

import torch
from torchtitan.config import derive
from torchtitan.config.transform import ModelConfigTransform
from torchtitan.models.base.module import Module
from torchtitan.models.common.linear import GroupedLinear, Linear
from torchtitan.models.common.moe import RoutedExperts
from torchtitan.models.common.moe.token_dispatcher import (
    AllToAllTokenDispatcher,
    LocalTokenDispatcher,
)

MXFP8_FORMAT = "E4M3"
MXFP8_DTYPE = torch.float8_e4m3fn
MXFP8_BLOCK_SIZE = 32


@dataclass(kw_only=True, slots=True)
class MXFP8Transform(ModelConfigTransform):
    """Convert explicitly selected projections while retaining BF16 communication."""

    dense: frozenset[str] = frozenset()
    grouped: frozenset[str] = frozenset()

    def transform(self, model: Module.Config) -> Module.Config:
        selected = self.dense | self.grouped
        if not selected or self.dense & self.grouped:
            raise ValueError("MXFP8 requires nonempty, disjoint projection selections")

        entries = list(model.traverse(Module.Config, recurse=True))
        missing = selected.difference(fqn for fqn, *_ in entries)
        if missing:
            raise ValueError(f"MXFP8 projections not found: {sorted(missing)}")
        occurrences = Counter(id(config) for _, config, _, _ in entries)
        replacements = []
        for fqn, config, parent, field in entries:
            if fqn not in selected:
                continue
            if parent is None or not isinstance(field, str):
                raise ValueError(f"{fqn}: MXFP8 requires a named projection field")
            if occurrences[id(parent)] != 1:
                raise ValueError(f"{fqn}: MXFP8 requires an unshared parent config")
            if fqn in self.dense and isinstance(config, Linear.Config):
                from .mxfp8_linear import mxfp8_linear_config

                replacement = mxfp8_linear_config(config)
            # Replace only the stock grouped projection to preserve custom overrides.
            elif fqn in self.grouped and type(config) is GroupedLinear.Config:
                from .mxfp8_grouped import AscendMXFP8GroupedLinear

                if type(parent) is not RoutedExperts.Config or type(
                    parent.token_dispatcher
                ) not in (LocalTokenDispatcher.Config, AllToAllTokenDispatcher.Config):
                    raise ValueError(
                        f"{fqn}: MXFP8 requires the stock expert dispatcher"
                    )
                replacement = derive(config, AscendMXFP8GroupedLinear.Config)
            else:
                raise ValueError(f"{fqn}: unsupported MXFP8 projection {type(config)}")
            replacements.append((parent, field, replacement))

        for parent, field, replacement in replacements:
            setattr(parent, field, replacement)
        return model
