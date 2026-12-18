# SPDX-License-Identifier: BSD-3-Clause
"""Load and register the shared TorchAO-Ascend HIF8 backend on first use."""

from functools import cache

import spmd_types as spmd


@cache
def _load_hif8_backend():
    import torchao_ascend  # noqa: F401 - activates the public torchao namespace
    from torchao.hifloat8 import (
        hifloat8_gmm,
        hifloat8_linear,
        HiFloat8GMMConfig,
        HiFloat8LinearConfig,
    )
    from torchao.hifloat8.hifloat8_gmm import _HiFloat8GroupedMM
    from torchao.hifloat8.hifloat8_linear import _HiFloat8MM

    spmd.register_local_autograd_function(_HiFloat8MM)
    spmd.register_local_autograd_function(_HiFloat8GroupedMM)
    return hifloat8_linear, hifloat8_gmm, HiFloat8LinearConfig, HiFloat8GMMConfig
