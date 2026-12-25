# SPDX-License-Identifier: BSD-3-Clause
"""Load the public TorchAO-Ascend W4A8 backend on first use."""

from collections.abc import Callable
from functools import cache

import spmd_types as spmd
import torch


@cache
def load_w4a8_backend() -> Callable[..., torch.Tensor]:
    """Load the optional public backend and register local autograd once."""
    import torchao_ascend  # noqa: F401 - registers the public torchao namespace
    from torchao.w4a8 import w4a8_grouped_mm, W4A8GMMFunction

    spmd.register_local_autograd_function(W4A8GMMFunction)
    return w4a8_grouped_mm
