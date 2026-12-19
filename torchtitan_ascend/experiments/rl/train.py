# SPDX-License-Identifier: BSD-3-Clause
"""Initialize the NPU backend, then run TitanRL's complete CLI lifecycle."""

import runpy


def main() -> None:
    import torch_npu  # noqa: F401

    from torchtitan_ascend import setup

    setup()
    # Running __main__ preserves upstream async cleanup and actor shutdown.
    runpy.run_module("torchtitan.rl.train", run_name="__main__")


if __name__ == "__main__":
    main()
