# SPDX-License-Identifier: BSD-3-Clause
"""Select and convert native routed projections to W4A8 config nodes."""

import logging
from collections import Counter
from dataclasses import dataclass, field
from fnmatch import fnmatchcase

from torchtitan.config import derive
from torchtitan.models.base.module import Module
from torchtitan.models.common.linear import GroupedLinear
from torchtitan.models.common.moe import RoutedExperts

from ..base import AscendQuantizationTransform
from ..projections import LORA_ORDER_HINT
from .grouped import W4A8GroupedLinear

logger = logging.getLogger(__name__)


@dataclass(kw_only=True)
class W4A8QATTransform(AscendQuantizationTransform):
    """Select native routed projections with model-relative FQN globs.

    Use apply_transforms() to obtain an isolated trainer config. Like upstream
    transforms, transform() itself rewrites the supplied model config in place.
    """

    include: list[str]
    exclude: list[str] = field(default_factory=list)

    def transform(self, model: Module.Config) -> Module.Config:
        entries = list(model.traverse(Module.Config, recurse=True))
        for pattern in [*self.include, *self.exclude]:
            if not pattern or not any(fnmatchcase(fqn, pattern) for fqn, *_ in entries):
                raise ValueError(f"W4A8 selector matched no config: {pattern!r}")
        targets = [
            entry
            for entry in entries
            if any(fnmatchcase(entry[0], pattern) for pattern in self.include)
            and not any(fnmatchcase(entry[0], pattern) for pattern in self.exclude)
        ]
        if not targets:
            raise ValueError("W4A8 selection contains no projections")
        occurrences = Counter(id(config) for _, config, _, _ in entries)
        replacements = []
        validated_parents: set[int] = set()
        for fqn, config, parent, attr in targets:
            if (
                type(parent) is not RoutedExperts.Config
                or type(config) is not GroupedLinear.Config
                or attr not in ("w13", "w2")
            ):
                raise ValueError(
                    f"{fqn}: W4A8 requires plain RoutedExperts/GroupedLinear, got "
                    f"{type(parent).__qualname__}/{type(config).__qualname__}. "
                    f"{LORA_ORDER_HINT}"
                )
            # Each path gets a new projection, but assigning to a shared
            # parent would also change paths outside the selection.
            if occurrences[id(parent)] != 1:
                raise ValueError(f"{fqn}: W4A8 requires an unshared parent config")
            try:
                if id(parent) not in validated_parents:
                    RoutedExperts.Config.__post_init__(parent)
                    validated_parents.add(id(parent))
                replacement = derive(config, W4A8GroupedLinear.Config)
            except ValueError as error:
                raise ValueError(f"{fqn}: {error}") from error
            replacements.append((parent, attr, replacement))
        # Validate every selection before changing any node.
        for parent, attr, replacement in replacements:
            setattr(parent, attr, replacement)
        logger.info(
            "W4A8 QAT projections (%d): %s", len(targets), [t[0] for t in targets]
        )
        return model
