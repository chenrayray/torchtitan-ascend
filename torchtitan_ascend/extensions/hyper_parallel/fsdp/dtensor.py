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
"""Construct Torch DTensors from the saved storage mesh and placements."""

from dataclasses import dataclass

import torch
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Placement


@dataclass
class DTensorBuildAdapter:
    """Retain the global metadata needed to wrap a local storage shard."""

    mesh: DeviceMesh
    placements: tuple[Placement, ...]
    tensor_shape: torch.Size
    tensor_stride: tuple[int, ...]

    def wrap(self, local_tensor: torch.Tensor) -> DTensor:
        """Build a DTensor with the saved global shape and stride."""
        return DTensor.from_local(
            local_tensor,
            self.mesh,
            self.placements,
            run_check=False,
            shape=self.tensor_shape,
            stride=self.tensor_stride,
        )
