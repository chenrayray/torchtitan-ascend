# SPDX-License-Identifier: BSD-3-Clause
"""Replay the fused indexer KL, including construction of its detached teacher.

T is tokens; H/G are actual/padded teacher heads; I/D are index heads/channels.
N, L, R and E are content, latent, rotary and full query widths. K is the
selection width; B and A are the singleton batch and FA statistics lanes."""
import torch
from torchtitan.distributed.spmd_types import spmd_mesh_group

from .lig_kl import _fused_indexer_kl_grads, _gather_teacher_heads, _IndexerKL


@torch.library.custom_op("torchtitan_ascend::dsa_indexer_kl_region", mutates_args=())
def indexer_kl_region(
    qi_TID: torch.Tensor,
    ki_TD: torch.Tensor,
    weights_TI: torch.Tensor,
    query_THE: torch.Tensor,
    key_TL: torch.Tensor,
    key_TR: torch.Tensor,
    key_weight_HNL: torch.Tensor,
    selected_TK: torch.Tensor,
    maximum_TH: torch.Tensor,
    total_TH: torch.Tensor,
    cu_q: torch.Tensor,
    cu_k: torch.Tensor,
    padding_T: torch.Tensor | None,
    num_heads: int,
    native_heads: int,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    content_THN, query_rope_THR = query_THE.split(
        (key_weight_HNL.size(1), key_TR.size(-1)), dim=-1
    )
    query_THL = torch.einsum("thd,hdl->thl", content_THN, key_weight_HNL)
    return _fused_indexer_kl_grads(
        qi_TID,
        ki_TD,
        weights_TI,
        query_THL,
        key_TL,
        query_rope_THR,
        key_TR,
        selected_TK,
        maximum_TH + total_TH.log(),
        cu_q,
        cu_k,
        padding_T,
        num_heads,
        native_heads,
        scale,
    )


@indexer_kl_region.register_fake
def _fake(
    qi_TID,
    ki_TD,
    weights_TI,
    query_THE,
    key_TL,
    key_TR,
    key_weight_HNL,
    selected_TK,
    maximum_TH,
    total_TH,
    cu_q,
    cu_k,
    padding_T,
    num_heads,
    native_heads,
    scale,
):
    return (
        torch.empty_like(qi_TID),
        torch.empty_like(ki_TD),
        torch.empty_like(weights_TI),
        maximum_TH.new_empty(()),
    )


def auxiliary_loss(
    module,
    query_THE,
    key_TL,
    key_TR,
    selected_TK,
    maximum_BHTA,
    total_BHTA,
    indexer_features,
    metadata,
    padding_T,
    carrier,
    denominator,
):
    tp_group = spmd_mesh_group("tp")
    key_weight_HNL = module.wkv_b.weight.detach().view(
        -1, module.qk_nope_head_dim + module.v_head_dim, module.kv_lora_rank
    )[:, : module.qk_nope_head_dim]
    # Gather detached inputs outside the replayable op so its outputs depend only
    # on its arguments. Each rank must normalize against the same global teacher.
    raw_sum = _IndexerKL.apply(
        indexer_kl_region,
        *indexer_features,
        _gather_teacher_heads(query_THE.detach(), tp_group),
        key_TL.detach(),
        key_TR.detach(),
        _gather_teacher_heads(key_weight_HNL, tp_group, dim=0),
        selected_TK,
        _gather_teacher_heads(maximum_BHTA[0, :, :, 0].T.detach(), tp_group),
        _gather_teacher_heads(total_BHTA[0, :, :, 0].T.detach(), tp_group),
        metadata.cu_seq_q,
        metadata.cu_seq_k,
        padding_T,
        module.num_heads,
        module.num_kernel_heads,
        module.softmax_scale,
    )
    return module.aux_loss.inject(raw_sum, carrier=carrier, denominator=denominator)
