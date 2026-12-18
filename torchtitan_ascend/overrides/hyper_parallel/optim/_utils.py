# SPDX-License-Identifier: BSD-3-Clause
"""Shared helpers for HyperParallel optimizer adapters."""

from collections.abc import Iterable
from typing import Any

import torch


def materialize_param_groups(
    params: Iterable[dict[str, Any]] | Iterable[torch.Tensor],
) -> list[dict[str, Any]] | list[torch.Tensor]:
    """Materialize optimizer input and attach TorchTitan FQNs to parameters."""
    param_groups = list(params)
    for item in param_groups:
        if not isinstance(item, dict):
            continue
        group_params = item.get("params", [])
        param_names = item.get("param_names")
        if param_names is None:
            continue
        if len(group_params) != len(param_names):
            raise ValueError(
                "Optimizer param group has different numbers of params and param_names"
            )
        for param, name in zip(group_params, param_names):
            param.model_name = name
    return param_groups


def iter_parameters(
    params: list[dict[str, Any]] | list[torch.Tensor],
) -> Iterable[torch.Tensor]:
    """Yield parameters from either supported optimizer input form."""
    for item in params:
        if isinstance(item, dict):
            yield from item.get("params", [])
        else:
            yield item


def initialize_group_steps(optimizer: torch.optim.Optimizer) -> None:
    """Make HyperParallel's group-level step visible to TorchTitan checkpoints."""
    for group in optimizer.param_groups:
        group.setdefault("step", 0)
