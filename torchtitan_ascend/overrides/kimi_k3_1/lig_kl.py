# SPDX-License-Identifier: BSD-3-Clause
"""Fused Kimi indexer KL and gradients using detached SFA teacher statistics.

Shapes: T = packed tokens, H = heads, C = compact channels, Di = index channels,
K = selected slots, L = latent channels, R = shared tail channels. The native
teacher uses supported padded head count G.
"""

import math
from dataclasses import dataclass
from typing import cast

import torch
import torch.nn.functional as F
import torch_remat as remat
from torch.distributed._functional_collectives import all_gather_tensor, wait_tensor
from torchtitan.config import derive, override
from torchtitan.distributed.spmd_types import spmd_mesh_group
from torchtitan.models.base.module import Module
from torchtitan.models.common.attention import VarlenAttentionMetadata

from torchtitan_ascend.models.kimi_k3_1.dsa import (
    IndexerFeatures,
    KimiDSALatentAttention,
)
from torchtitan_ascend.overrides.kimi_k3_1.dsa import (
    _local_sparse_indices,
    AscendDSALatentAttention,
)

_SUPPORTED_HEADS = (32, 48, 64, 128)


def _gather_teacher_heads(tensor, tp_group, *, dim=1):
    if tp_group is None:
        return tensor
    return wait_tensor(all_gather_tensor(tensor.contiguous(), dim, tp_group))


def _fused_indexer_kl_grads(
    qi_TID,
    ki_TD,
    weights_TI,
    q_THL,
    k_TL,
    qr_THR,
    kr_TR,
    indices_TK,
    lse_TH,
    cu_q,
    cu_k,
    padding_T,
    num_heads,
    native_heads,
    scale,
):
    import torch_npu

    if q_THL.size(1) != num_heads:
        raise ValueError("Indexer KL requires all configured teacher heads.")
    valid_TK = indices_TK >= 0
    if padding_T is not None:
        valid_TK = valid_TK & ~padding_T[:, None]
    local_TK, empty_T, positions_T = _local_sparse_indices(
        indices_TK, valid_TK, cu_q, cu_k
    )
    counts_T = (positions_T + 1).clamp_max(local_TK.size(1))
    slots_K = torch.arange(local_TK.size(1), device=local_TK.device)
    safe_TK = slots_K.expand_as(local_TK).masked_fill(slots_K >= counts_T[:, None], -1)
    local_TK = torch.where(empty_T[:, None], safe_TK, local_TK).int()

    # Empty rows have uniform teacher and student distributions.
    qi_TID = qi_TID.masked_fill(empty_T[:, None, None], 0)
    weights_TI = weights_TI.masked_fill(empty_T[:, None], 0)
    maximum_TH = torch.where(empty_T[:, None], counts_T.float().log()[:, None], lse_TH)
    # The kernel averages over padded heads. Preserve the mass of the real heads.
    maximum_TH = maximum_TH - math.log(native_heads / num_heads)
    pad = native_heads - num_heads
    maximum_TG = F.pad(maximum_TH, (0, pad), value=torch.inf)
    q_TGL = F.pad(q_THL, (0, 0, 0, pad)).masked_fill_(empty_T[:, None, None], 0)
    qr_TGR = F.pad(qr_THR, (0, 0, 0, pad)).masked_fill_(empty_T[:, None, None], 0)
    dq_TID, dk_T1D, dw_TI, loss = torch_npu.npu_sparse_lightning_indexer_grad_kl_loss(
        q_TGL.contiguous(),
        k_TL.unsqueeze(1).contiguous(),
        qi_TID.contiguous(),
        ki_TD.unsqueeze(1).contiguous(),
        weights_TI.contiguous(),
        local_TK.unsqueeze(1).contiguous(),
        maximum_TG.unsqueeze(0).contiguous(),
        torch.ones_like(maximum_TG).unsqueeze(0),
        scale,
        query_rope=qr_TGR.contiguous(),
        key_rope=kr_TR.unsqueeze(1).contiguous(),
        actual_seq_qlen=cu_q[1:].tolist(),
        actual_seq_klen=cu_k[1:].tolist(),
        layout="TND",
        sparse_mode=3,
    )
    return (
        dq_TID.masked_fill(empty_T[:, None, None], 0),
        dk_T1D.squeeze(1),
        dw_TI.masked_fill(empty_T[:, None], 0),
        loss.sum(),
    )


class _IndexerKL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, kernel, qi_TID, ki_TD, weights_TI, *teacher_inputs):
        dq_TID, dk_TD, dw_TI, loss = kernel(qi_TID, ki_TD, weights_TI, *teacher_inputs)
        ctx.save_for_backward(dq_TID, dk_TD, dw_TI)
        ctx.num_teacher_inputs = len(teacher_inputs)
        tp_group = spmd_mesh_group("tp")
        ctx.tp_size = tp_group.size() if tp_group is not None else 1
        return loss

    @staticmethod
    def backward(ctx, gradient):
        dq_TID, dk_TD, dw_TI = ctx.saved_tensors
        # Replicated indexer gradients sum over TP; retain the unscaled loss metric.
        if ctx.tp_size > 1:
            gradient = gradient / ctx.tp_size
        return (
            None,
            dq_TID * gradient,
            dk_TD * gradient,
            dw_TI * gradient,
            *([None] * ctx.num_teacher_inputs),
        )


class AscendLIGAttention(AscendDSALatentAttention):
    requires_index_scores: bool = False

    @dataclass(kw_only=True, slots=True)
    class Config(AscendDSALatentAttention.Config):
        def __post_init__(self) -> None:
            AscendDSALatentAttention.Config.__post_init__(self)
            if not 1 <= self.n_heads <= max(_SUPPORTED_HEADS):
                raise ValueError("Kimi LIG_KL requires 1 to 128 teacher heads.")
            if self.aux_loss is None or self.aux_loss.mass_weighted:
                raise ValueError("Kimi LIG_KL requires unweighted SparseIndexerLoss.")

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        self.num_heads = config.n_heads
        self.num_kernel_heads = next(n for n in _SUPPORTED_HEADS if n >= config.n_heads)

    def _apply_aux_loss(
        self,
        q_compact_THC: torch.Tensor,
        k_compact_TC: torch.Tensor,
        topk_indices_TK: torch.Tensor,
        topk_scores_TK: torch.Tensor | None,
        lse_TH: torch.Tensor,
        *,
        carrier: torch.Tensor,
        denominator: torch.Tensor,
        padding_mask_T: torch.Tensor | None,
        attention_metadata: VarlenAttentionMetadata | None,
        indexer_features: IndexerFeatures | None,
    ) -> torch.Tensor:
        assert self.aux_loss is not None
        assert attention_metadata is not None and indexer_features is not None
        module = cast(Module, self)
        raw_sum = remat.region(
            self._indexer_kl,
            module.remat_region_name("indexer_kl"),
            recompute=module.remat_should_recompute("indexer_kl"),
        )(
            q_compact_THC,
            k_compact_TC,
            topk_indices_TK,
            lse_TH,
            padding_mask_T=padding_mask_T,
            attention_metadata=attention_metadata,
            indexer_features=indexer_features,
        )
        return self.aux_loss.inject(raw_sum, carrier=carrier, denominator=denominator)

    def _indexer_kl(
        self,
        q_compact_THC: torch.Tensor,
        k_compact_TC: torch.Tensor,
        topk_indices_TK: torch.Tensor,
        lse_TH: torch.Tensor,
        *,
        padding_mask_T: torch.Tensor | None,
        attention_metadata: VarlenAttentionMetadata,
        indexer_features: IndexerFeatures,
    ) -> torch.Tensor:
        tp_group = spmd_mesh_group("tp")
        teacher_THC = _gather_teacher_heads(q_compact_THC.detach(), tp_group)
        lse_TH = _gather_teacher_heads(lse_TH.detach(), tp_group)
        q_THL, qr_THR = teacher_THC.split(
            (self.kv_lora_rank, self.qk_rope_head_dim), -1
        )
        k_TL, kr_TR = k_compact_TC.detach().split(
            (self.kv_lora_rank, self.qk_rope_head_dim), -1
        )
        return _IndexerKL.apply(
            _fused_indexer_kl_grads,
            *indexer_features,
            q_THL,
            k_TL,
            qr_THR,
            kr_TR,
            topk_indices_TK,
            lse_TH,
            attention_metadata.cu_seq_q,
            attention_metadata.cu_seq_k,
            padding_mask_T,
            self.num_heads,
            self.num_kernel_heads,
            self.softmax_scale,
        )


@override(
    target=KimiDSALatentAttention.Config,
    exact=True,
    description="Packed SFA with fused indexer gradients and KL loss",
)
def npu_lig_kl(
    config: KimiDSALatentAttention.Config,
) -> AscendLIGAttention.Config:
    return derive(config, AscendLIGAttention.Config)
