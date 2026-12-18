# SPDX-License-Identifier: BSD-3-Clause
# Copyright 2026 Huawei Technologies Co., Ltd
"""HyperParallel mixed precision with per-parameter compute dtype overrides."""

from collections.abc import Callable
from dataclasses import dataclass

import torch

from hyper_parallel.core.fully_shard.utils import MixedPrecisionPolicy
from torch import nn


@dataclass
class HPMixedPrecisionPolicy(MixedPrecisionPolicy):
    """Extend the native HyperParallel policy with a parameter dtype callback."""

    param_dtype_override_fn: Callable[[nn.Parameter], torch.dtype | None] | None = None
