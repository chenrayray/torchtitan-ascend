# SPDX-License-Identifier: BSD-3-Clause
"""Ascend NPU extensions for TorchTitan.

Call ``setup()`` before entering TorchTitan to apply registered runtime patches.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("torchtitan-ascend")
except PackageNotFoundError:
    __version__ = "0.0.0+unknown"

__all__ = ["__version__", "setup"]


def setup(*, apply_patches: bool = True):
    """Apply registered runtime patches once, before entering TorchTitan."""
    from torchtitan_ascend._setup import setup as _setup

    return _setup(apply_patches=apply_patches)
