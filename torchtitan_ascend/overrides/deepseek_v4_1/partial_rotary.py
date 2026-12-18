# SPDX-License-Identifier: BSD-3-Clause
# Copyright 2026 Huawei Technologies Co., Ltd.
#
"""Partial rotary embedding through ``inplace_partial_rotary_mul`` for V4.1."""

from dataclasses import dataclass

import torch
from torchtitan.config import derive, override
from torchtitan.models.common.rope import ComplexRoPE

from torchtitan_ascend.device import require_device
from torchtitan_ascend.overrides.common.rope import AscendComplexRoPE


class AscendPartialRotaryRoPE(AscendComplexRoPE):
    """``AscendComplexRoPE`` undoing the output rotation with the partial rotary kernel."""

    @dataclass(kw_only=True, slots=True)
    class Config(AscendComplexRoPE.Config):
        pass

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        require_device("Ascend950", feature="CANN partial rotary RoPE")
        from .ops._partial_rotary_ops import partial_rotary_mul

        self._partial_rotary_mul = partial_rotary_mul

    def apply_rotary_emb(
        self,
        query: torch.Tensor,
        key: torch.Tensor | None,
        rope_cache: torch.Tensor,
        *,
        inverse: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Run the kernel for the inverse rotation of a lone ``query``; else ``AscendComplexRoPE``."""
        if not inverse or key is not None:
            return AscendComplexRoPE.apply_rotary_emb(
                query, key, rope_cache, inverse=inverse
            )
        # The cache holds cos/sin rows: sin flips for the inverse rotation and
        # the kernel takes one coefficient per interleaved pair.
        return self._partial_rotary_mul(
            query,
            rope_cache[..., 0].repeat_interleave(2, dim=-1),
            (-rope_cache[..., 1]).repeat_interleave(2, dim=-1),
        )


@override(
    target=ComplexRoPE.Config,
    exact=True,
    description="AscendComplexRoPE undoing the output rotation with inplace_partial_rotary_mul",
)
def npu_partial_rotary_rope(cfg: ComplexRoPE.Config) -> AscendPartialRotaryRoPE.Config:
    return derive(cfg, AscendPartialRotaryRoPE.Config)


__all__ = [
    "AscendPartialRotaryRoPE",
    "npu_partial_rotary_rope",
]
