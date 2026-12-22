# SPDX-License-Identifier: BSD-3-Clause
"""Bound captured mask inputs in NPU backward sparse-mask materialization.

Remove when torch_npu bounds the compact backward template's mask indices
before evaluating captured tensor reads, as its forward template already does.
"""

from functools import wraps

from torchtitan_ascend.patches import patch


@patch(
    target="torch_npu._inductor.select_algorithm:NPUTritonTemplate.__init__",
    deferred=True,
)
def bounded_backward_mask(original):
    @wraps(original)
    def initialize(self, name, grid, source, *args, **kwargs):
        if name in (
            "flex_attention_bwd_mask_compact",
            "te_flex_attention_bwd_mask_compact",
        ):
            bounded_m = "m = tl.minimum(offs_m[:, None], q_len - 1)"
            bounded_n = "n = tl.minimum(offs_n[None, :], kv_len - 1)"
            # Bound captured reads before evaluating the mask. Stores still
            # use the original offsets to discard out-of-range positions.
            source = source.replace("m = offs_m[:, None]", bounded_m).replace(
                "n = offs_n[None, :]", bounded_n
            )
            if bounded_m not in source or bounded_n not in source:
                raise RuntimeError(
                    "torch_npu flex_attention compact backward template changed; "
                    "cannot bound both mask indices"
                )
        return original(self, name, grid, source, *args, **kwargs)

    return initialize
