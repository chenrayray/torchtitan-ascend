# SPDX-License-Identifier: BSD-3-Clause
"""Hardware and optional dependencies for Ascend override tests."""

from importlib.util import find_spec

import pytest
import torch

from torchtitan_ascend.device import get_device_name


@pytest.fixture
def ascend950():
    if not torch.npu.is_available() or not get_device_name().startswith("Ascend950"):
        pytest.skip("requires Ascend 950")


@pytest.fixture
def tile_kernels():
    if find_spec("tile_kernels") is None:
        pytest.skip("requires the tilekernels extra")
