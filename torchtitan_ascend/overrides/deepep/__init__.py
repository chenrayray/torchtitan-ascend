# SPDX-License-Identifier: BSD-3-Clause
"""DeepEP-Ascend overrides; importing the package initializes no hardware."""

from torchtitan.models.common.moe import RoutedExperts

from torchtitan_ascend.overrides.deepep.experts import (
    AscendDeepEPTokenDispatcher,
    npu_deepep,
)


def expert_hidden_dim(model_config) -> int:
    """The input width of the first RoutedExperts.Config in a model config.

    The dispatcher override only replaces its own node, so the hidden dim is
    threaded from ``w13.in_features`` in the recipe.
    """
    for _, node, *_ in model_config.traverse(RoutedExperts.Config):
        return node.w13.in_features
    raise ValueError("No RoutedExperts.Config found in the model config")


__all__ = ["AscendDeepEPTokenDispatcher", "expert_hidden_dim", "npu_deepep"]
