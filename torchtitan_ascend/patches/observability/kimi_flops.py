# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# Adapted from TorchTitan PR #4819. See LICENSE-BSD-3-Clause.
"""Capture batch FLOPs for Kimi K3 and K3.1 before sharding."""

from collections.abc import Callable, Mapping
from functools import wraps
from typing import Any, TYPE_CHECKING

from torchtitan_ascend.patches import patch
from torchtitan_ascend.patches.observability.batch_flops import _initializing_engine

if TYPE_CHECKING:
    from torch import nn

FlopsEstimator = Callable[[Mapping[str, Any]], int]


def causal_mla_flops_per_token(
    *, num_heads: int, qk_head_dim: int, v_head_dim: int, seq_len: int
) -> int:
    """Match MM's half-square causal mask and one backward QK replay.

    QK uses four matmuls and AV three, each with two FLOPs per MAC.
    MM approximates the causal triangle by S*S/2, not S*(S+1)/2.
    """
    return num_heads * (4 * qk_head_dim + 3 * v_head_dim) * seq_len


def chunk_kda_flops_per_token(
    *, num_heads: int, key_head_dim: int, v_head_dim: int
) -> int:
    """Match MM's chunk64 delta-rule core; learned projections stay in 6P.

    This is an accounting convention, independent of kernel tile padding.
    Whole-layer activation rematerialization is not included.
    """
    chunk_size = 64
    return (
        6
        * num_heads
        * (
            3 * key_head_dim * chunk_size
            + 2 * v_head_dim * chunk_size
            + 3 * key_head_dim * v_head_dim
        )
    )


def parameter_flops(module: "nn.Module") -> int:
    """Reuse v0.4.0's 6P convention, excluding untied embedding tables."""
    from torchtitan.models.common.flops import get_nparams_and_active_nparams

    _, active = get_nparams_and_active_nparams(module)
    return 6 * active


def build_vision_flops_estimator(config, encoder) -> FlopsEstimator:
    """Count each image/video grid independently on the raw CPU batch."""
    patch_flops = sum(
        parameter_flops(module)
        for module in (encoder.patch_embed, encoder.layers, encoder.final_norm)
    )
    output_flops = parameter_flops(encoder.projector)
    # Forward/backward QK and AV take 12 FLOPs per pair and QKV channel.
    # One extra QK in the backward adds 2.
    pair_flops = 14 * config.block.attn.dim * config.num_layers
    merge_h, merge_w = config.merge_kernel_size

    def estimate(inputs: Mapping[str, Any]) -> int:
        total = 0
        for pixels_key, grid_key in (
            ("pixel_values", "grid_thw"),
            ("pixel_values_videos", "grid_thw_videos"),
        ):
            if inputs.get(pixels_key) is None:
                continue
            grids = inputs[grid_key]
            if grids.device.type != "cpu":
                raise ValueError("Estimate FLOPs from CPU microbatches before H2D")
            for temporal, height, width in grids.tolist():
                num_patches = temporal * height * width
                # MoonViT3d pools time before its spatial patch merger.
                num_outputs = (height // merge_h) * (width // merge_w)
                total += (
                    num_patches * patch_flops
                    + num_outputs * output_flops
                    + num_patches**2 * pair_flops
                )
        return total

    return estimate


def build_kimi_flops_estimator(config, model, *, seq_len: int) -> FlopsEstimator:
    """Combine parameter-based projections with MM attention conventions.

    Text keeps the configured sequence length rather than packed document
    lengths. DSA retains its separate sparse/indexer estimate: MM has no DSA.
    """
    from torchtitan.models.common.attention.kda import KDA
    from torchtitan.models.common.flops import get_nparams_and_active_nparams
    from torchtitan.models.kimi_k3.attention import KimiMLAAttention

    _, active = get_nparams_and_active_nparams(
        model, modules_excluded_from_active_params=(model.vision_encoder,)
    )
    token_flops = 6 * active
    for layer in config.layers:
        attention = layer.attention
        batch_flops = getattr(attention, "batch_flops_per_token", None)
        if batch_flops is not None:
            token_flops += batch_flops(seq_len)
        elif isinstance(attention, KimiMLAAttention.Config):
            token_flops += causal_mla_flops_per_token(
                num_heads=attention.n_heads,
                qk_head_dim=attention.qk_nope_head_dim + attention.qk_rope_head_dim,
                v_head_dim=attention.v_head_dim,
                seq_len=seq_len,
            )
        elif isinstance(attention, KDA.Config):
            token_flops += chunk_kda_flops_per_token(
                num_heads=attention.n_heads,
                key_head_dim=attention.head_dim,
                v_head_dim=attention.head_dim,
            )
    vision = (
        build_vision_flops_estimator(config.vision_encoder, model.vision_encoder)
        if model.vision_encoder is not None
        else lambda inputs: 0
    )
    # Capture scalar counts, not the unsharded meta model.
    return lambda inputs: token_flops * inputs["input"].numel() + vision(inputs)


@patch(
    target="torchtitan.models.kimi_k3.model:KimiK3Model.Config.get_nparams_and_flops",
    deferred=True,
)
def capture_kimi_estimator(original):
    @wraps(original)
    def get_nparams_and_flops(self, model, seq_len):
        result = original(self, model, seq_len)
        engine = _initializing_engine.get()
        if engine is not None and self is engine.model_config:
            engine._batch_flops_estimator = build_kimi_flops_estimator(
                self, model, seq_len=seq_len
            )
            engine._num_flops_since_last_log = 0
        return result

    return get_nparams_and_flops
