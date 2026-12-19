# SPDX-License-Identifier: BSD-3-Clause
"""Initialize the NPU backend in a freshly spawned actor process."""


def setup_npu() -> None:
    import torch_npu  # noqa: F401

    from torchtitan_ascend import setup

    setup()
