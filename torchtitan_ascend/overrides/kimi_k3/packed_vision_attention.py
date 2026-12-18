# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# TorchTitan portions retain BSD-3-Clause (see LICENSE).

"""Packed vision FA and optional Ascend RoPE for Kimi K3 and K3.1."""

from dataclasses import dataclass, replace
from functools import partial
from itertools import accumulate

import spmd_types as spmd
import torch
from torchtitan.config import derive
from torchtitan.models.common.attention import FlexInnerAttention
from torchtitan.models.common.rope import ComplexRoPE
from torchtitan.models.common.vision_encoder import RopeApply
from torchtitan.models.kimi_k2_7 import vision_encoder
from torchtitan.models.kimi_k3.vision_encoder import KimiK3VisionEncoder

from torchtitan_ascend.device import get_device_name
from torchtitan_ascend.overrides.kimi_k3._tpool_patch_merger import merge_packed_vision
from torchtitan_ascend.overrides.rotary_mul import (
    apply_prepared_vision_rope,
    prepare_vision_rope,
    rotary_mul,
)
from torchtitan_ascend.overrides.tile_rotary_mul import TileVisionRoPE


class AscendPackedVisionAttention(FlexInnerAttention):
    @dataclass(kw_only=True, slots=True)
    class Config(FlexInnerAttention.Config):
        pass

    def forward(self, q_THK, k_THK, v_THV, *, attention_metadata, **kwargs):
        import torch_npu

        if q_THK.device.type != "npu" or q_THK.dtype not in (
            torch.bfloat16,
            torch.float16,
        ):
            raise ValueError("Packed vision FA requires BF16 or FP16 Ascend tensors.")
        if not attention_metadata or attention_metadata[-1] != q_THK.size(0):
            raise ValueError("Packed vision FA requires the complete item boundaries.")
        with spmd.no_typecheck():
            return torch_npu.npu_fusion_attention(
                q_THK.contiguous(),
                k_THK.contiguous(),
                v_THV.contiguous(),
                q_THK.size(1),
                "TND",
                scale=q_THK.size(-1) ** -0.5,
                actual_seq_qlen=attention_metadata,
                actual_seq_kvlen=attention_metadata,
                sparse_mode=0,
            )[0]


# P = axis positions, F = per-axis frequencies, H/W = spatial grid height/width,
# S = spatial patches, T = packed patches, D = encoder width, R = complex rotary pairs.


def _compute_packed_rope_cache(
    freq_table_PF: torch.Tensor, grids: list[list[int]], head_dim: int
) -> torch.Tensor:
    """Build the 2D RoPE cache using one spatial angle grid per resolution."""
    spatial_angles: dict[tuple[int, int], torch.Tensor] = {}
    angles = []
    for t, h, w in grids:
        hw = (h, w)
        ang_SR = spatial_angles.get(hw)
        if ang_SR is None:
            x_ang_HWF = freq_table_PF[:w].unsqueeze(0).expand(h, -1, -1)
            y_ang_HWF = freq_table_PF[:h].unsqueeze(1).expand(-1, w, -1)
            ang_SR = torch.stack((x_ang_HWF, y_ang_HWF), dim=-1).reshape(
                h * w, head_dim // 2
            )
            spatial_angles[hw] = ang_SR
        angles.append(ang_SR if t == 1 else ang_SR.repeat(t, 1))

    packed_angles_TR = torch.cat(angles, dim=0)
    if spmd.is_type_checking():
        packed_angles_TR = spmd.mutate_type(
            packed_angles_TR, "dp", src=spmd.R, dst=spmd.V
        )
    return torch.polar(torch.ones_like(packed_angles_TR), packed_angles_TR).unsqueeze(1)


def _can_use_fused_vision_rope(x: torch.Tensor) -> bool:
    # Use the prepared registered operator under tracing or SPMD type checking.
    return (
        not torch.compiler.is_compiling()
        and not spmd.is_type_checking()
        and type(x) in (torch.Tensor, torch.nn.Parameter)
        and x.device.type == "npu"
        and x.dtype == torch.bfloat16
    )


class AscendPackedKimiVisionEncoder(KimiK3VisionEncoder):
    merge_kernel_size: tuple[int, int]
    interpolation_mode: str
    pos_embed: torch.nn.Parameter
    rotary_pos_emb: vision_encoder.VisionRotaryEmbedding2D
    _cached_freq_table: torch.Tensor | None
    patch_embed: torch.nn.Module
    layers: torch.nn.ModuleDict
    final_norm: torch.nn.Module
    projector: torch.nn.Module

    @dataclass(kw_only=True, slots=True)
    class Config(KimiK3VisionEncoder.Config):
        use_ascend_rotary: bool = False
        fused_rope_apply: RopeApply | None = None

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self.use_ascend_rotary = config.use_ascend_rotary
        self._rope_apply = (
            apply_prepared_vision_rope
            if self.use_ascend_rotary
            else ComplexRoPE.apply_rotary_emb
        )
        npu = getattr(torch, "npu", None)
        self._fused_rope_apply = (
            (config.fused_rope_apply or partial(rotary_mul, allow_fused=True))
            if self.use_ascend_rotary
            and npu is not None
            and npu.is_available()
            and get_device_name().startswith("Ascend950")
            else None
        )
        if self._fused_rope_apply is TileVisionRoPE.apply_rotary_emb:
            TileVisionRoPE.require_backend()

    def compute_position_embeddings(
        self, grids: list[list[int]]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        max_hw = max(max(h, w) for _, h, w in grids)
        freq_table_PF = self._cached_freq_table
        if freq_table_PF is None or freq_table_PF.shape[0] < max_hw:
            freq_table_PF = self.rotary_pos_emb(max_hw)
            self._cached_freq_table = freq_table_PF

        learned_pos_TD = vision_encoder._compute_learned_pos_embeds(
            self.pos_embed, grids, self.interpolation_mode
        )
        return learned_pos_TD, _compute_packed_rope_cache(
            freq_table_PF, grids, self.rotary_pos_emb.head_dim
        )

    def forward(
        self, pixel_values: torch.Tensor, *, grid_thw: torch.Tensor
    ) -> torch.Tensor:
        # The upstream encoder already reads grids on the host for position
        # embeddings. Keep the resulting cumulative ends on the host for FA.
        grids = grid_thw.tolist()
        kh, kw = self.merge_kernel_size
        lengths = []
        for t, h, w in grids:
            if min(t, h, w) <= 0 or h % kh or w % kw:
                raise ValueError(f"Invalid packed visual grid {(t, h, w)}.")
            lengths.append(t * h * w)
        ends = tuple(accumulate(lengths))
        if not ends or pixel_values.size(0) != ends[-1]:
            raise ValueError("The packed visual grids must describe every input patch.")

        learned_pos, rope_cache = self.compute_position_embeddings(grids)
        x = self.patch_embed(pixel_values) + learned_pos
        rope_apply = self._rope_apply
        if self._fused_rope_apply is not None and _can_use_fused_vision_rope(x):
            # Keep the compact complex cache for the fused kernel.
            rope_apply = self._fused_rope_apply
        elif self.use_ascend_rotary:
            # Keep the cache as a tensor input for sharding and block remat.
            # Each encoder invocation owns its cache, including overlapping batches.
            rope_cache = prepare_vision_rope(rope_cache)
        for block in self.layers.values():
            x = block(
                x,
                rope_cache=rope_cache,
                rope_apply=rope_apply,
                attention_mask=ends,
            )
        x = self.final_norm(x)
        return self.projector(merge_packed_vision(x, grids, self.merge_kernel_size))


def npu_packed_vision_attention(
    config: KimiK3VisionEncoder.Config,
    *,
    use_ascend_rotary: bool = False,
    fused_rope_apply: RopeApply | None = None,
) -> AscendPackedKimiVisionEncoder.Config:
    """Select packed FA and optionally enable Ascend vision RoPE."""
    attention = config.block.attn
    return derive(
        config,
        AscendPackedKimiVisionEncoder.Config,
        use_ascend_rotary=use_ascend_rotary,
        fused_rope_apply=fused_rope_apply,
        block=replace(
            config.block,
            attn=replace(
                attention,
                inner_attention=derive(
                    attention.inner_attention, AscendPackedVisionAttention.Config
                ),
            ),
        ),
    )
