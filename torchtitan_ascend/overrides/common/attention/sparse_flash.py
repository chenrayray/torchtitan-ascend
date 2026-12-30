# SPDX-License-Identifier: BSD-3-Clause
"""Shared packed CANN sparse flash attention and its latent-gradient sum."""

from __future__ import annotations

import torch
import torch.nn.functional as F

__all__ = [
    "AscendSparseFlashAttention",
    "sparse_flash_attention",
]

# T = packed tokens, H = heads, R = kv_lora_rank, P = rotary dim, K = top-k, D = documents.

# CANN npu_sparse_flash_attention constants.
_TOKEN_BLOCK = 1
_ABSORBED_MLA = 2
_CAUSAL = 3

# CANN absorbed-MLA kernel alignment requirements (Ascend 950).
_SFA_LATENT_DIM = 512
_SFA_ROPE_DIM = 64
_SFA_TOPK_BLOCK = 1024
_SFA_MAX_TOPK = 8192


class AscendSparseFlashAttention(torch.autograd.Function):
    """CANN absorbed MLA sparse attention; all tensor inputs live on device.

    ``scale`` is a host Python float; no host tensors or Python length lists
    are passed to the kernel. ``q`` and ``kv`` use packed TND layout, tails
    hold rotary channels, and ``indices`` are document-local key positions
    with ``-1`` for unused slots. ``cu_q`` and ``cu_k`` are cumulative
    document end offsets without a leading zero.
    """

    @staticmethod
    def forward(ctx, q, kv, q_tail, k_tail, indices, cu_q, cu_k, scale):
        import torch_npu

        out, maximum, total = torch_npu.npu_sparse_flash_attention(
            q,
            kv,
            kv,
            indices,
            scale,
            actual_seq_lengths_query=cu_q,
            actual_seq_lengths_kv=cu_k,
            query_rope=q_tail,
            key_rope=k_tail,
            sparse_block_size=_TOKEN_BLOCK,
            layout_query="TND",
            layout_kv="TND",
            sparse_mode=_CAUSAL,
            attention_mode=_ABSORBED_MLA,
            return_softmax_lse=True,
        )
        ctx.save_for_backward(
            q, kv, q_tail, k_tail, indices, cu_q, cu_k, out, maximum, total
        )
        ctx.scale = scale
        ctx.mark_non_differentiable(maximum, total)
        return out, maximum, total

    @staticmethod
    def backward(ctx, d_out, _d_maximum, _d_total):
        import torch_npu

        (
            q,
            kv,
            q_tail,
            k_tail,
            indices,
            cu_q,
            cu_k,
            out,
            maximum,
            total,
        ) = ctx.saved_tensors
        dq, dk, dv, dq_tail, dk_tail = torch_npu.npu_sparse_flash_attention_grad(
            q,
            kv,
            kv,
            indices,
            d_out.contiguous(),
            out,
            maximum,
            total,
            ctx.scale,
            _TOKEN_BLOCK,
            query_rope=q_tail,
            key_rope=k_tail,
            actual_seq_qlen=cu_q,
            actual_seq_kvlen=cu_k,
            layout="TND",
            sparse_mode=_CAUSAL,
            attention_mode=_ABSORBED_MLA,
        )
        # Passing value=None on CANN 9.2 and 9.3 drops the value contribution.
        dkv = (dk.float() + dv.float()).to(kv.dtype)
        return dq, dkv, dq_tail, dk_tail, None, None, None, None


def sparse_flash_attention(
    q_THR: torch.Tensor,
    kv_T1R: torch.Tensor,
    q_rope_THP: torch.Tensor,
    k_rope_T1P: torch.Tensor,
    indices_TK: torch.Tensor,
    cu_ends_D: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Invoke CANN absorbed-MLA sparse flash attention with operator alignment.

    All tensor inputs live on device in packed TND layout; ``scale`` is a host
    Python float. Enforces Ascend 950 kernel bounds and aligns smaller debug
    latent/rope/top-k dimensions inside the operator wrapper rather than in
    model definitions.
    """
    if q_THR.device.type != "npu" or q_THR.dtype not in (
        torch.bfloat16,
        torch.float16,
    ):
        raise ValueError("SFA requires BF16 or FP16 Ascend tensors.")
    kv_rank = q_THR.size(-1)
    rope_dim = q_rope_THP.size(-1)
    topk = indices_TK.size(1)
    if kv_rank > _SFA_LATENT_DIM or rope_dim > _SFA_ROPE_DIM:
        raise ValueError(
            f"Ascend SFA requires kv_lora_rank<={_SFA_LATENT_DIM}, "
            f"qk_rope_head_dim<={_SFA_ROPE_DIM}."
        )
    if not (_SFA_TOPK_BLOCK <= topk <= _SFA_MAX_TOPK) or topk % _SFA_TOPK_BLOCK != 0:
        raise ValueError(
            f"Ascend SFA requires index_topk to be a multiple of {_SFA_TOPK_BLOCK} "
            f"in [{_SFA_TOPK_BLOCK}, {_SFA_MAX_TOPK}], got {topk}."
        )

    empty_T = indices_TK.lt(0).all(dim=-1)
    safe_indices_TK = indices_TK
    if empty_T.any():
        # CANN sparse_mode=3 requires every slot <= doc-local position to be valid.
        starts_D = F.pad(cu_ends_D[:-1], (1, 0), value=0)
        lengths_D = cu_ends_D - starts_D
        doc_starts_T = torch.repeat_interleave(starts_D, lengths_D)
        local_pos_T = (
            torch.arange(
                indices_TK.size(0), device=indices_TK.device, dtype=torch.int32
            )
            - doc_starts_T
        )
        slots_K = torch.arange(topk, device=indices_TK.device, dtype=torch.int32)
        causal_safe_TK = slots_K.expand(safe_indices_TK.shape).masked_fill(
            slots_K[None, :] > local_pos_T[:, None], -1
        )
        safe_indices_TK = torch.where(empty_T[:, None], causal_safe_TK, safe_indices_TK)

    if kv_rank < _SFA_LATENT_DIM:
        pad_r = _SFA_LATENT_DIM - kv_rank
        q_THR = F.pad(q_THR, (0, pad_r))
        kv_T1R = F.pad(kv_T1R, (0, pad_r))
    if rope_dim < _SFA_ROPE_DIM:
        pad_p = _SFA_ROPE_DIM - rope_dim
        q_rope_THP = F.pad(q_rope_THP, (0, pad_p))
        k_rope_T1P = F.pad(k_rope_T1P, (0, pad_p))

    out_THR, _, _ = AscendSparseFlashAttention.apply(
        q_THR.contiguous(),
        kv_T1R.contiguous(),
        q_rope_THP.contiguous(),
        k_rope_T1P.contiguous(),
        safe_indices_TK.int().unsqueeze(1).contiguous(),
        cu_ends_D.contiguous(),
        cu_ends_D.contiguous(),
        scale,
    )
    if kv_rank < _SFA_LATENT_DIM:
        out_THR = out_THR[..., :kv_rank]
    if empty_T.any():
        out_THR = out_THR.masked_fill(empty_T[:, None, None], 0)
    return out_THR
