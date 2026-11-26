# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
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
