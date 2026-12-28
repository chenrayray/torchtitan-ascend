# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause
# TorchTitan portions retain BSD-3-Clause (see LICENSE).

"""CSA2 SparseFlashMla and CP / indexer-KL Config overrides for DeepSeek V4.1."""

from dataclasses import dataclass

import spmd_types as spmd
import torch
from torchtitan.config import derive, override

from torchtitan_ascend.device import get_device_name
from torchtitan_ascend.models.deepseek_v4_1.attention import CompressedSparseAttention2
from torchtitan_ascend.models.deepseek_v4_1.cp_attention import (
    CPCompressedSparseAttention2,
)
from torchtitan_ascend.overrides.deepseek_v4_1.ops._sparse_flash_mla_ops import (
    _AscendCPSparseAttentionMixin,
    _sparse_flash_mla,
)

# T = packed tokens, H = query heads, D = latent width, S = compressed entries,
# K = selected compressed slots. The original and compressed KV have one head.


class _AscendIndexerKLAuxMixin:
    """Pass explicit IndexerFeatures to Ascend fused indexer KL losses."""

    def _apply_aux_loss(
        self,
        aux_loss,
        q_THD,
        cmp_k_SD,
        cmp_topk_TK,
        topk_scores_TK,
        lse_TH,
        cu_seqlens,
        *,
        carrier,
        denominator,
        padding_mask_T,
        indexer_features,
    ) -> torch.Tensor:
        from torchtitan_ascend.overrides.deepseek_v4_1.indexer_loss import (
            AscendSparseIndexerLoss,
        )

        if isinstance(aux_loss, AscendSparseIndexerLoss):
            return aux_loss(
                q_THD,
                cmp_k_SD,
                cmp_topk_TK,
                topk_scores_TK,
                lse_TH,
                cu_seqlens,
                carrier=carrier,
                denominator=denominator,
                padding_mask_T=padding_mask_T,
                indexer_features=indexer_features,
            )
        return super()._apply_aux_loss(  # pyrefly: ignore[missing-attribute]
            aux_loss,
            q_THD,
            cmp_k_SD,
            cmp_topk_TK,
            topk_scores_TK,
            lse_TH,
            cu_seqlens,
            carrier=carrier,
            denominator=denominator,
            padding_mask_T=padding_mask_T,
            indexer_features=indexer_features,
        )


class AscendCompressedSparseAttention2(
    _AscendIndexerKLAuxMixin, CompressedSparseAttention2
):
    """CSA2 using the fused window/compressed-KV attention forward and backward."""

    @dataclass(kw_only=True, slots=True)
    class Config(CompressedSparseAttention2.Config):
        pass

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self._backward_ratio_one_residual = False
        if config.compress_ratio == 1:
            name = get_device_name().upper().replace("-", "").replace(" ", "")
            # These CANN versions require an explicit zero residual only in backward.
            self._backward_ratio_one_residual = any(
                model in name for model in ("ASCEND910B", "ASCEND910C", "ASCEND910_93")
            )

    def _gather_attn(
        self,
        q_THD,
        swa_k_TD,
        cmp_k_SD,
        cmp_topk_TK,
        attn_sink,
        cu_seqlens,
        *,
        cu_seqlens_k=None,
        topk_scores_TK=None,
        aux_loss_denominator=None,
        padding_mask_T=None,
        indexer_features=None,
    ) -> torch.Tensor:
        if cu_seqlens is None or cu_seqlens_k is None:
            raise ValueError("SparseFlashMla CSA2 requires packed varlen metadata.")
        if q_THD.device.type != "npu" or q_THD.dtype not in (
            torch.bfloat16,
            torch.float16,
        ):
            raise ValueError("SparseFlashMla CSA2 requires BF16 or FP16 NPU tensors.")
        if q_THD.size(-1) != 512 or not 1 <= q_THD.size(1) <= 128:
            raise ValueError(
                "SparseFlashMla CSA2 requires head_dim=512 and 1..128 local heads."
            )
        if swa_k_TD.dtype != q_THD.dtype or cmp_k_SD.dtype != q_THD.dtype:
            raise ValueError("SparseFlashMla CSA2 requires matching Q/KV dtypes.")
        if cmp_topk_TK.dtype != torch.int32:
            raise ValueError("SparseFlashMla CSA2 requires INT32 Top-K indices.")

        with spmd.no_typecheck():
            aux_loss = self.aux_loss if self.training else None
            out_THD, lse_TH = _sparse_flash_mla(
                q_THD,
                swa_k_TD,
                cmp_k_SD,
                cmp_topk_TK,
                attn_sink,
                self.softmax_scale,
                self.compress_ratio,
                self.window_size,
                cu_seqlens,
                cu_seqlens_k,
                self._backward_ratio_one_residual,
            )
            if aux_loss is not None:
                assert topk_scores_TK is not None
                if aux_loss_denominator is None:
                    raise RuntimeError(
                        "SparseIndexerLoss requires aux_loss_denominator."
                    )
                out_THD = self._apply_aux_loss(
                    aux_loss,
                    q_THD.detach(),
                    cmp_k_SD.detach(),
                    cmp_topk_TK,
                    topk_scores_TK,
                    lse_TH.detach(),
                    cu_seqlens,
                    carrier=out_THD,
                    denominator=aux_loss_denominator,
                    padding_mask_T=padding_mask_T,
                    indexer_features=indexer_features,
                )
        if spmd.is_type_checking():
            spmd.assert_type(
                out_THD, spmd.get_local_type(q_THD), spmd.get_partition_spec(q_THD)
            )
        return out_THD


class AscendCPCompressedSparseAttention2(
    _AscendCPSparseAttentionMixin,
    _AscendIndexerKLAuxMixin,
    CPCompressedSparseAttention2,
):
    """Cross-document CSA2 with the fused SparseFlashMla path."""

    @dataclass(kw_only=True, slots=True)
    class Config(CPCompressedSparseAttention2.Config):
        pass


# Do not use exact=True here: DeepSeekV41CPTransform replaces the inner config
# with the CP subclass, and exact=True would make the framework skip it, so the
# shared entry could never derive the fused CP implementation. Matching the
# target and its subclasses keeps one override entry for both paths.
@override(
    target=CompressedSparseAttention2.Config,
    description="Packed SparseFlashMla CSA2 with native indexer KL gradients",
)
def npu_csa_with_indexer_kl(
    config: CompressedSparseAttention2.Config,
) -> CompressedSparseAttention2.Config:
    from torchtitan_ascend.overrides.deepseek_v4_1.indexer_loss import (
        derive_indexer_loss,
    )

    if isinstance(config, AscendCPCompressedSparseAttention2.Config):
        return config
    if isinstance(config, CPCompressedSparseAttention2.Config):
        target = AscendCPCompressedSparseAttention2.Config
    elif type(config) is CompressedSparseAttention2.Config:
        target = AscendCompressedSparseAttention2.Config
    else:
        return config

    aux_loss = None if config.aux_loss is None else derive_indexer_loss(config.aux_loss)
    return derive(config, target, aux_loss=aux_loss)


__all__ = [
    "AscendCompressedSparseAttention2",
    "AscendCPCompressedSparseAttention2",
    "npu_csa_with_indexer_kl",
]
