# SPDX-License-Identifier: BSD-3-Clause
"""Replace explicit projection configs before constructing quantized modules."""

from collections import Counter
from collections.abc import Callable, Collection
from typing import TypeVar

from torchtitan.models.base.module import Module
from torchtitan.models.common.linear import (
    ColumnParallelLinear,
    GroupedLinear,
    Linear,
    RowParallelLinear,
)
from torchtitan.models.common.linear.async_linear import (
    AsyncColumnParallelLinear,
    AsyncRowParallelLinear,
)
from torchtitan.models.common.moe import RoutedExperts
from torchtitan.models.common.moe.token_dispatcher import (
    AllToAllTokenDispatcher,
    LocalTokenDispatcher,
)

_ProjectionConfig = TypeVar("_ProjectionConfig", Linear.Config, GroupedLinear.Config)

LORA_ORDER_HINT = (
    "If using LoRA, pass both transforms to the same apply_transforms() call "
    "or quantize before LoRATransform."
)


def stock_linear_owner(config: Linear.Config) -> type[Linear]:
    # A frozen config keeps its original owner. Deriving a new config from
    # its fields would silently discard the build method that freezes it.
    owner = config._owner
    if owner in (AsyncColumnParallelLinear, AsyncRowParallelLinear):
        raise ValueError("Dense quantization cannot be combined with Async TP")
    supported = (Linear, ColumnParallelLinear, RowParallelLinear)
    if owner not in supported or type(config) is not owner.Config:
        raise ValueError(
            "Quantization requires a stock Linear or TP Linear config, got "
            f"{type(config).__qualname__}. {LORA_ORDER_HINT}"
        )
    return owner


def replace_projection_configs(
    model: Module.Config,
    fqns: Collection[str],
    config_type: type[_ProjectionConfig],
    convert: Callable[[_ProjectionConfig], _ProjectionConfig],
) -> Module.Config:
    """Give each selected path its own projection config before LoRA runs.

    Distinct parents may share a projection config. A shared parent would
    make a field assignment affect every path to that parent.
    """
    if (
        not isinstance(fqns, Collection)
        or isinstance(fqns, str)
        or any(not isinstance(name, str) or not name for name in fqns)
    ):
        raise ValueError("fqns must be a collection of nonempty projection paths")
    selected = frozenset(fqns)
    if not selected:
        raise ValueError("Quantization requires at least one projection")
    entries = list(model.traverse(Module.Config, recurse=True))
    missing = selected.difference(fqn for fqn, *_ in entries)
    if missing:
        raise ValueError(f"Quantized projections not found: {sorted(missing)}")
    occurrences = Counter(id(config) for _, config, _, _ in entries)
    replacements = []
    for fqn, config, parent, field in entries:
        if fqn not in selected:
            continue
        if parent is None or not isinstance(field, str):
            raise ValueError(f"{fqn}: quantization requires a named projection field")
        if occurrences[id(parent)] != 1:
            raise ValueError(f"{fqn}: quantization requires an unshared parent config")
        if not isinstance(config, config_type) or (
            config_type is GroupedLinear.Config and type(config) is not config_type
        ):
            raise ValueError(
                f"{fqn}: unsupported quantized projection {type(config).__qualname__}. "
                f"{LORA_ORDER_HINT}"
            )
        if config_type is GroupedLinear.Config:
            if type(parent) is not RoutedExperts.Config or type(
                parent.token_dispatcher
            ) not in (LocalTokenDispatcher.Config, AllToAllTokenDispatcher.Config):
                raise ValueError(
                    f"{fqn}: quantization requires the stock expert dispatcher"
                )
        try:
            replacement = convert(config)
        except ValueError as error:
            raise ValueError(f"{fqn}: {error}") from error
        replacements.append((parent, field, replacement))
    # Validate all selections before changing any config.
    for parent, field, replacement in replacements:
        setattr(parent, field, replacement)
    return model
