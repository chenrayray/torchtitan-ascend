# SPDX-License-Identifier: BSD-3-Clause
# Copyright 2026 Huawei Technologies Co., Ltd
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
