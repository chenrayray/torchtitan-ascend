# SPDX-License-Identifier: BSD-3-Clause
"""Adapt NPU pointwise tiling to PyTorch Inductor."""

from torchtitan_ascend.patches import patch


def _check_config(
    cfg, *, xnumel=None, ynumel=None, znumel=None, z0_numel=None, size_hints=None
):
    # PyTorch 2.16 passes pointwise axes as a mapping. Reductions still
    # pass individual sizes, and Ascend kernels may use ZBLOCK for z0_.
    sizes = {"x": xnumel, "y": ynumel}
    if z0_numel is None:
        sizes["z"] = znumel
    else:
        sizes["z0_"] = z0_numel
    sizes.update(size_hints or {})
    for axis, size in sizes.items():
        if size is None:
            continue
        key = f"{axis.upper()}BLOCK"
        if axis == "z0_" and key not in cfg:
            key = "ZBLOCK"
        if key not in cfg:
            raise AssertionError(f"Missing required block size {key} for axis {axis}")
        # NPU admits large X blocks and non-power-of-two Y blocks.
        if size == 1 and cfg[key] != 1:
            raise AssertionError(
                f"{axis}numel == 1 requires {key} == 1, got {cfg[key]}"
            )


@patch(
    target="torch_npu._inductor.triton_experimental.codegen.triton:_npu_check_config",
    kind="replace",
    deferred=True,
)
def pointwise_config(original):
    # Backend activation copies the function into Inductor. If it ran before
    # setup(), update only that exact alias, leaving other backends untouched.
    from torch._inductor.runtime import triton_heuristics

    if triton_heuristics.check_config is original:
        triton_heuristics.check_config = _check_config
    return _check_config
