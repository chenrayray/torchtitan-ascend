# SPDX-License-Identifier: BSD-3-Clause
"""W4A8 grouped computation: R rows, E experts, I/O input/output widths."""

import logging
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from functools import cache
from typing import cast

import spmd_types as spmd
import torch
from torchtitan.config import derive
from torchtitan.models.base.module import Module
from torchtitan.models.common.linear import GroupedLinear
from torchtitan.models.common.moe import RoutedExperts

from torchtitan_ascend.device import require_device

from .base import AscendQuantizationTransform
from .projections import LORA_ORDER_HINT

logger = logging.getLogger(__name__)


@cache
def load_w4a8_backend() -> Callable[..., torch.Tensor]:
    """Load the optional public backend and register local autograd once."""
    import torchao_ascend  # noqa: F401 - registers the public torchao namespace
    from torchao.w4a8 import w4a8_grouped_mm, W4A8GMMFunction

    spmd.register_local_autograd_function(W4A8GMMFunction)
    return w4a8_grouped_mm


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
        # Explicit EIO also disambiguates square projections in the plugin.
        return self._w4a8_grouped_mm(
            x=input_RI,
            weight=weight_EOI.bfloat16().transpose(-2, -1),
            group_list=offsets_E.to(device=input_RI.device, dtype=torch.int64),
            block_size=32,
        )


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
                RoutedExperts.Config.__post_init__(parent)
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
