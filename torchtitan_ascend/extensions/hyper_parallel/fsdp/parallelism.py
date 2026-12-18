# SPDX-License-Identifier: BSD-3-Clause
# Copyright 2026 Huawei Technologies Co., Ltd
"""Explicit HyperParallel FSDP selection in TorchTitan's parallelism config."""

from dataclasses import dataclass
from typing import Literal

from torchtitan.config.parallelism import ParallelismConfig


@dataclass(kw_only=True, slots=True)
class HyperParallelismConfig(ParallelismConfig):
    """Select HyperParallel while preserving TorchTitan parallelism settings."""

    fsdp_backend: Literal["hyper_parallel"] = "hyper_parallel"
