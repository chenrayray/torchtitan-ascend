# SPDX-License-Identifier: BSD-3-Clause
"""Split the complex RoPE cache before gather on NPUs without complex64 indexing.

Ascend 910B's aclnn index rejects DT_COMPLEX64, so ``rope_cache[positions]`` in
``_reshape_for_broadcast`` fails for ComplexRoPE. Index the real and imaginary
parts separately and rebuild the complex tensor; numerically identical.
"""

import torch

from torchtitan_ascend.patches import patch


@patch(
    target="torchtitan.models.common.rope:_reshape_for_broadcast",
    kind="wrap",
    deferred=True,
)
def reshape(original):
    def _reshape_for_broadcast(rope_cache, query_shape, positions=None):
        # Compiled NPU advanced indexing can read uninitialized data for row 0.
        if (
            torch.compiler.is_compiling()
            and rope_cache.device.type == "npu"
            and positions is not None
            and not rope_cache.is_complex()
        ):
            rows = torch.nn.functional.embedding(positions, rope_cache)
            return rows.view(query_shape[0], 1, rope_cache.shape[-1])
        if rope_cache.is_complex():
            real = original(rope_cache.real.contiguous(), query_shape, positions)
            imag = original(rope_cache.imag.contiguous(), query_shape, positions)
            return torch.complex(real, imag)
        return original(rope_cache, query_shape, positions)

    return _reshape_for_broadcast
