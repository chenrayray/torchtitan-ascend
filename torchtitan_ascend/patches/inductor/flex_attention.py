# SPDX-License-Identifier: BSD-3-Clause
"""Handle short vision inputs, backward mask reads and deterministic Flex tiling.

Remove the forward workaround once NPU Flex decoding reliably merges empty
KV splits. Remove the backward workaround when torch_npu bounds the compact
backward template's mask indices before evaluating captured tensor reads.
Remove the tiling workaround when NPU validates deterministic Flex choices
before selecting a kernel.
"""

from functools import wraps

from torchtitan_ascend.patches import patch


@patch(
    target=(
        "torchtitan.models.common.attention.attention:"
        "FlexInnerAttention.compiled_flex_attn"
    ),
    kind="wrap",
    deferred=True,
)
def short_vision_flex(original):
    @wraps(original)
    def compiled_flex_attn(q, k, v, *, block_mask, kernel_options, **kwargs):
        # NPU Flex decoding can produce NaNs when merging empty KV splits.
        # See https://gitcode.com/Ascend/pytorch/issues/7032
        # Match torch_npu._use_flex_decoding: only 0 < query length < 128.
        if (
            block_mask is not None
            and getattr(block_mask.mask_mod, "__module__", None)
            == "torchtitan.models.common.vision_encoder"
            and 0 < q.size(-2) < 128
        ):
            kernel_options = {**kernel_options, "FORCE_USE_FLEX_ATTENTION": True}
        return original(
            q, k, v, block_mask=block_mask, kernel_options=kernel_options, **kwargs
        )

    return compiled_flex_attn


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


@patch(
    target="torch_npu._inductor.kernel.flex_attention:prefer_max_tiling_without_benchmark",
    deferred=True,
)
def deterministic_flex_tiling(original):
    from torch._inductor import config

    @wraps(original)
    def prefer_compile_only():
        # Deterministic selection skips timing but can pick a tile that
        # overflows UB. Let NPU precompile in order and accept the first fit.
        return config.deterministic or original()

    return prefer_compile_only
