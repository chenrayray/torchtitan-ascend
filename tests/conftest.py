# SPDX-License-Identifier: BSD-3-Clause
"""Apply Ascend patches before collecting local and upstream tests."""

import torch

from torchtitan_ascend import setup

if hasattr(torch, "npu"):
    import fla_npu  # noqa: F401

setup()
