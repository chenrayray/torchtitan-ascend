# SPDX-License-Identifier: BSD-3-Clause
# Copyright 2026 Huawei Technologies Co., Ltd
"""Model-owned construction of HyperParallel prefetch dependencies."""

from abc import ABC, abstractmethod

from torch import nn


class PrefetchBuilder(ABC):
    """Define the prefetch planning contract for a wrapped model."""

    def __init__(self, model: nn.Module) -> None:
        self.model = model

    @abstractmethod
    def build(self) -> None:
        """Configure the model's explicit forward and backward prefetch edges."""
