# SPDX-License-Identifier: BSD-3-Clause
"""CANN Compressor for full-sequence DeepSeek V4.1 training.

Shape suffixes: T = tokens, G = groups, R = ratio, D = hidden dimension,
K = compressed head dimension, B = batch (one for packed training).
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch_remat as remat
from torchtitan.config import derive, override
from torchtitan.models.common.linear import Linear
from torchtitan.models.common.nn_modules import RMSNorm
from torchtitan.models.common.rope import ComplexRoPE

from torchtitan_ascend.device import require_device
from torchtitan_ascend.models.compression import compression_group_layout
from torchtitan_ascend.models.deepseek_v4_1.compressor import Compressor


def _load_compressor():
    from cann_ops_transformer.ops import compressor

    return compressor


class AscendCompressor(Compressor):
    """Fuse projections and pooling; retain the source/reuse and state contracts."""

    if TYPE_CHECKING:
        remat_region_name: Callable[[str], str]
        remat_should_recompute: Callable[[str], bool]

    @dataclass(kw_only=True, slots=True)
    class Config(Compressor.Config):
        pass

    def __init__(self, config: Config):
        if config.is_source and config.compress_ratio < 1:
            raise ValueError(
                "Compressor source layers require a positive compress_ratio"
            )
        if config.is_source and config.compress_ratio > 1:
            wkv, wgate = config.wkv, config.wgate
            if wkv is None or wgate is None:
                raise ValueError("Fused Compressor requires both wkv and wgate")
            for projection in (wkv, wgate):
                if (
                    type(projection) is not Linear.Config
                    or projection.bias
                    or projection.num_linears != 1
                    or projection.inplace_wgrad_accum
                ):
                    raise ValueError(
                        "Fused Compressor requires plain, bias-free Linear configs "
                        "with num_linears=1 and inplace_wgrad_accum=False"
                    )
                sharding = projection.sharding_config
                if sharding is not None and (
                    sharding.in_src_shardings
                    or sharding.in_dst_shardings
                    or sharding.out_src_shardings
                    or sharding.out_dst_shardings
                    or sharding.local_spmd
                ):
                    raise ValueError(
                        "Fused Compressor projections cannot redistribute activations"
                    )
            if (
                config.head_dim not in (128, 512)
                or wkv.out_features != config.head_dim
                or wgate.out_features != config.head_dim
                or wkv.in_features != wgate.in_features
                or not 1024 <= wkv.in_features <= 10240
                or wkv.in_features % 512
            ):
                raise ValueError(
                    "CANN Compressor requires head_dim=128 or 512 and matching "
                    "projections with hidden dimension in [1024, 10240], aligned to 512"
                )
            require_device(
                "Ascend910B", "Ascend950", feature="CANN Compressor training"
            )
            self._compressor = _load_compressor()
        super().__init__(config)

    def forward(
        self,
        x: torch.Tensor,
        positions: torch.Tensor | None,
        cu_seqlens: torch.Tensor | None = None,
        cmp_k: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Return rotated KV and normalized pre-RoPE latent, or reuse shared KV."""
        if not self.is_source or self.compress_ratio == 1:
            return super().forward(x, positions, cu_seqlens, cmp_k)
        if x.dtype not in (torch.bfloat16, torch.float16):
            raise ValueError("CANN Compressor requires BF16 or FP16 activations")

        ratio, num_tokens = self.compress_ratio, x.shape[0]
        if cu_seqlens is None:
            if num_tokens % ratio:
                raise ValueError(
                    f"seqlen ({num_tokens}) must be divisible by compress_ratio ({ratio})"
                )
            token_GR = None
            comp_positions_G = (
                positions[::ratio]
                if positions is not None
                else torch.arange(0, num_tokens, ratio, device=x.device)
            )
        else:
            if num_tokens < ratio:
                return x.new_zeros(0, self.head_dim), x.new_zeros(0, self.head_dim)
            slot_G = torch.arange(
                num_tokens // ratio, dtype=torch.int32, device=x.device
            )
            cmp_cu, doc_G, start_G = compression_group_layout(cu_seqlens, ratio, slot_G)
            group_G = slot_G - cmp_cu[doc_G]
            # Match the reference's entire buffer, including unselectable padding.
            start_G = torch.where(slot_G < cmp_cu[-1], start_G, 0)
            token_GR = start_G[:, None] + torch.arange(ratio, device=x.device)
            comp_positions_G = (
                positions[start_G] if positions is not None else group_G * ratio
            )

        pooled_GK = remat.region(
            self._pool,
            self.remat_region_name("compressor"),
            recompute=self.remat_should_recompute("compressor"),
        )(x, self.wkv.weight, self.wgate.weight, token_GR)
        remat.recompute_needs_tensor(pooled_GK)
        latent_GK = self.norm(pooled_GK.to(x.dtype))
        nope_GK, rope_GK = torch.split(
            latent_GK, [self.head_dim - self.rope_head_dim, self.rope_head_dim], dim=-1
        )
        rotated_GK = self.rope(rope_GK.unsqueeze(1), positions=comp_positions_G)
        return torch.cat((nope_GK, rotated_GK.squeeze(1)), dim=-1), latent_GK

    def _pool(self, x_TD, wkv_KD, wgate_KD, token_GR):
        if token_GR is not None:
            x_TD = x_TD[token_GR].flatten(0, 1)
        # Forward-local scratch also makes replay independent of earlier calls.
        block_size = 1024
        num_blocks = (x_TD.shape[0] + block_size - 1) // block_size
        state_cache = x_TD.new_zeros(
            (num_blocks + 1, block_size, 2 * self.head_dim), dtype=torch.float32
        )
        block_table = torch.arange(
            1, num_blocks + 1, dtype=torch.int32, device=x_TD.device
        ).unsqueeze(0)
        ape_RK = x_TD.new_zeros(
            (self.compress_ratio, self.head_dim), dtype=torch.float32
        )
        start_pos_B = torch.zeros(1, dtype=torch.int32, device=x_TD.device)
        pooled_BGK = self._compressor(
            x_TD.unsqueeze(0).contiguous(),
            wkv_KD.to(x_TD.dtype),
            wgate_KD.to(x_TD.dtype),
            state_cache,
            ape_RK,
            self.compress_ratio,
            state_block_table=block_table,
            start_pos=start_pos_B,
            coff=1,
            cache_mode=1,
        )
        return pooled_BGK.squeeze(0)


@override(target=Compressor.Config, exact=True, description="CANN V4.1 Compressor")
def npu_compressor(config: Compressor.Config) -> AscendCompressor.Config:
    """Own the complete Compressor subtree, including its NPU norm and RoPE."""
    if config.norm is not None and type(config.norm) is not RMSNorm.Config:
        raise ValueError("Fused Compressor requires a plain RMSNorm config")
    if config.rope is not None and type(config.rope) is not ComplexRoPE.Config:
        raise ValueError("Fused Compressor requires a ComplexRoPE config")
    from torchtitan_ascend.overrides.common.norm import npu_rmsnorm
    from torchtitan_ascend.overrides.common.rope import npu_real_cache_rope

    return derive(
        config,
        AscendCompressor.Config,
        norm=npu_rmsnorm(config.norm) if config.norm is not None else None,
        rope=npu_real_cache_rope(config.rope) if config.rope is not None else None,
    )


@override(
    target=RMSNorm.Config,
    exact=True,
    fqns=[
        "model.norm",
        "model.layers.*.attention_norm",
        "model.layers.*.ffn_norm",
        "model.layers.*.attention.q_norm",
        "model.layers.*.attention.kv_norm",
        "model.layers.*.attention.indexer.k_norm",
    ],
    description="V4.1 RMSNorm outside the fused Compressor subtree",
)
def npu_compressor_model_rmsnorm(config: RMSNorm.Config):
    """Keep the remaining V4.1 norms on NPU without parent/child claims."""
    from torchtitan_ascend.overrides.common.norm import npu_rmsnorm

    return npu_rmsnorm(config)


@override(
    target=ComplexRoPE.Config,
    exact=True,
    fqns=["model.layers.*.attention.rope", "model.layers.*.attention.indexer.rope"],
    description="V4.1 RoPE outside the fused Compressor subtree",
)
def npu_compressor_model_rope(config: ComplexRoPE.Config):
    """Keep attention and indexer RoPE on NPU without claiming Compressor RoPE."""
    from torchtitan_ascend.overrides.common.rope import npu_real_cache_rope

    return npu_real_cache_rope(config)
