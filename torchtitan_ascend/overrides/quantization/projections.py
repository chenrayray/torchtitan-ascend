# SPDX-License-Identifier: BSD-3-Clause
"""Replace explicit projection configs before constructing quantized modules."""

from collections import Counter
from collections.abc import Callable

from torchtitan.models.base.module import Module
from torchtitan.models.common.linear import GroupedLinear, Linear
from torchtitan.models.common.moe import RoutedExperts
from torchtitan.models.common.moe.token_dispatcher import (
    AllToAllTokenDispatcher,
    LocalTokenDispatcher,
)


def replace_projection_configs(
    model: Module.Config,
    *,
    dense: frozenset[str],
    grouped: frozenset[str],
    dense_config: Callable[[Linear.Config], Linear.Config],
    grouped_config: Callable[[GroupedLinear.Config], GroupedLinear.Config],
) -> Module.Config:
    selected = dense | grouped
    if not selected or dense & grouped:
        raise ValueError(
            "Quantization requires nonempty, disjoint projection selections"
        )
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
        if fqn in dense and isinstance(config, Linear.Config):
            replacement = dense_config(config)
        elif fqn in grouped and type(config) is GroupedLinear.Config:
            if type(parent) is not RoutedExperts.Config or type(
                parent.token_dispatcher
            ) not in (LocalTokenDispatcher.Config, AllToAllTokenDispatcher.Config):
                raise ValueError(
                    f"{fqn}: quantization requires the stock expert dispatcher"
                )
            replacement = grouped_config(config)
        else:
            raise ValueError(f"{fqn}: unsupported quantized projection {type(config)}")
        replacements.append((parent, field, replacement))
    # Validate all selections before changing any config.
    for parent, field, replacement in replacements:
        setattr(parent, field, replacement)
    return model
