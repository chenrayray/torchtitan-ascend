# SPDX-License-Identifier: BSD-3-Clause
"""Initialize the NPU backend in a freshly spawned actor process."""


def setup_npu() -> None:
    import torch_npu  # noqa: F401

    from torchtitan_ascend import setup

    setup()


def setup_qwen4_worker() -> None:
    # Monarch imports the bootstrap callable before Ascend patches are installed.
    import torch
    import torch_npu

    setup_npu()
    torch.use_deterministic_algorithms(True)
    # Avoid filling empty staging buffers during asynchronous transfers.
    torch.utils.deterministic.fill_uninitialized_memory = False
    torch_npu.npu.set_deterministic_level(3)
    # vLLM-Ascend selects the cube path on 950. The default FP32 vector
    # reduction can round the trainer's policy logits differently at level 3.
    matmul = torch_npu.npu.matmul
    if matmul.cube_math_type is None and not matmul.allow_hf32:
        matmul.cube_math_type = torch_npu.npu.CubeMathType.KEEP_DTYPE
    print("Ascend worker set_deterministic_level(3)", flush=True)
