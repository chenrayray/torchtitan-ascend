# SPDX-License-Identifier: BSD-3-Clause
"""Apply registered patches, then delegate training and CLI parsing to TorchTitan."""

from importlib.util import find_spec


def main() -> None:
    from torchtitan_ascend import setup

    setup()
    # Optional NPU fault tolerance (the ``ft`` extra).
    if find_spec("torchft_ascend") is not None:
        import torchft_ascend

        torchft_ascend.setup()
    # Upstream imports torch, which automatically loads the installed NPU backend.
    from torchtitan.train import main as titan_main

    titan_main()


if __name__ == "__main__":
    main()
