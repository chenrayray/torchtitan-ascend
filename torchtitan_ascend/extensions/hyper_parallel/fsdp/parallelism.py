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
"""Explicit HyperParallel FSDP selection in TorchTitan's parallelism config."""

from dataclasses import dataclass
from typing import Literal

from torchtitan.config.parallelism import ParallelismConfig


@dataclass(kw_only=True, slots=True)
class HyperParallelismConfig(ParallelismConfig):
    """Select HyperParallel while preserving TorchTitan parallelism settings."""

    fsdp_backend: Literal["hyper_parallel"] = "hyper_parallel"
