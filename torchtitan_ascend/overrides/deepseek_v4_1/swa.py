# SPDX-License-Identifier: BSD-3-Clause
# Copyright 2026 Huawei Technologies Co., Ltd.
#
"""Fused sliding-window attention for DeepSeek V4.1's ratio-0 layers."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from torchtitan.config import derive, override
from torchtitan.models.deepseek_v4.attention import SlidingWindowAttention

from torchtitan_ascend.device import require_device
from torchtitan_ascend.models.deepseek_v4_1.cp_attention import CPSlidingWindowAttention
from torchtitan_ascend.overrides.deepseek_v4_1.ops._sparse_flash_mla_ops import (
    _AscendCPSparseAttentionMixin,
)


class AscendSlidingWindowAttention(SlidingWindowAttention):
    """SWA layers on the fused ``sparse_flash_mla`` kernel."""

    @dataclass(kw_only=True, slots=True)
    class Config(SlidingWindowAttention.Config):
        pass

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        require_device("Ascend", feature="CANN sliding window attention")
        from .ops._swa_ops import sparse_flash_mla

        self._sparse_flash_mla = sparse_flash_mla

    def forward(
        self,
        q,
        swa_k,
        attn_sink,
        *,
        attention_metadata=None,
    ) -> torch.Tensor:
        if attention_metadata is None:
            cu_seqlens = torch.tensor(
                [0, q.size(0)], dtype=torch.int32, device=q.device
            )
            max_q = q.size(0)
        else:
            cu_seqlens = attention_metadata.cu_seq_q
            max_q = attention_metadata.max_q
        return self._sparse_flash_mla(
            q,
            swa_k,
            attn_sink,
            self.softmax_scale,
            self.window_size,
            cu_seqlens,
            max_q,
        )

    if TYPE_CHECKING:
        __call__ = forward
        softmax_scale: float
        window_size: int


class AscendCPSlidingWindowAttention(
    _AscendCPSparseAttentionMixin, CPSlidingWindowAttention
):
    """Cross-document SWA with the fused SparseFlashMla path (no bank)."""

    @dataclass(kw_only=True, slots=True)
    class Config(CPSlidingWindowAttention.Config):
        pass


# Do not use exact=True here: the CP transform turns the inner config into the
# CPSlidingWindowAttention subclass, and exact=True would skip that subclass.
# Keep the shared entry matching subclasses so plain and CP SWA both derive.
@override(
    target=SlidingWindowAttention.Config,
    description="Packed SparseFlashMla sliding-window attention with attention sinks",
)
def npu_sliding_window_attention(
    config: SlidingWindowAttention.Config,
) -> SlidingWindowAttention.Config:
    if isinstance(config, CPSlidingWindowAttention.Config):
        if isinstance(config, AscendCPSlidingWindowAttention.Config):
            return config
        return derive(config, AscendCPSlidingWindowAttention.Config)
    if type(config) is not SlidingWindowAttention.Config:
        return config
    return derive(config, AscendSlidingWindowAttention.Config)


__all__ = [
    "AscendCPSlidingWindowAttention",
    "AscendSlidingWindowAttention",
    "npu_sliding_window_attention",
]
