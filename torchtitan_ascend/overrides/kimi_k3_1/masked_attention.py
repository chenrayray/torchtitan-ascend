# SPDX-License-Identifier: BSD-3-Clause
"""Kimi DSA with expanded K/V and a per-query Top-K FlashAttention mask.

T and S are packed query and key positions, H is the head, K is a Top-K
slot, N and R are the content and shared query/key channels, V is the value
channel, and L is the compressed KV channel.
"""

from dataclasses import dataclass

import torch
from torchtitan.config import derive, override

from torchtitan_ascend.models.kimi_k3_1.dsa import KimiDSALatentAttention

from .indexer_kl_replay import auxiliary_loss
from .lig_kl import AscendLIGAttention


def _selected_key_mask(indices_TK, *, num_keys):
    valid_TK = indices_TK >= 0
    empty_T = ~valid_TK.any(dim=-1)
    # Use a sentinel column so repeated invalid slots cannot mask a valid key 0.
    mask_TS = torch.ones(
        (indices_TK.size(0), num_keys + 1), dtype=torch.bool, device=indices_TK.device
    )
    mask_TS.scatter_(1, indices_TK.masked_fill(~valid_TK, num_keys).long(), False)
    # Give FA a finite softmax for empty rows. The caller zeros their outputs.
    mask_TS[:, 0] &= ~empty_T
    return mask_TS[:, :num_keys].contiguous(), empty_T


@torch.library.custom_op("torchtitan_ascend::masked_dsa_attention", mutates_args=())
def masked_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor, scale: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    import torch_npu

    out, maximum, total, *_ = torch_npu.npu_fusion_attention(
        q,
        k,
        v,
        q.size(2),
        "BSND",
        atten_mask=mask,
        scale=scale,
        keep_prob=1.0,
        sparse_mode=0,
        next_tockens=0,
    )
    return out, maximum, total


@masked_attention.register_fake
def _fake(q, k, v, mask, scale):
    stat = (q.size(0), q.size(2), q.size(1), 8)
    return (
        q.new_empty((*q.shape[:-1], v.size(-1))),
        q.new_empty(stat, dtype=torch.float32),
        q.new_empty(stat, dtype=torch.float32),
    )


def _setup_context(ctx, inputs, output):
    q, k, v, mask, ctx.scale = inputs
    out, maximum, total = output
    ctx.mark_non_differentiable(maximum, total)
    ctx.save_for_backward(q, k, v, mask, out, maximum, total)


def _backward(ctx, grad_out, _grad_maximum, _grad_total):
    import torch_npu

    q, k, v, mask, out, maximum, total = ctx.saved_tensors
    dq, dk, dv, *_ = torch_npu.npu_fusion_attention_grad(
        q,
        k,
        v,
        grad_out.contiguous(),
        q.size(2),
        "BSND",
        atten_mask=mask,
        scale_value=ctx.scale,
        softmax_max=maximum,
        softmax_sum=total,
        attention_in=out,
        keep_prob=1.0,
        sparse_mode=0,
        next_tockens=0,
    )
    return dq, dk, dv, None, None


masked_attention.register_autograd(_backward, setup_context=_setup_context)


class AscendMaskedDSAAttention(AscendLIGAttention):
    @dataclass(kw_only=True, slots=True)
    class Config(AscendLIGAttention.Config):
        pass

    def forward(
        self,
        q_THE,
        kv_latent_TL,
        k_shared_TR,
        *,
        topk_indices_TK,
        topk_scores_TK,
        attention_metadata=None,
        aux_loss_denominator=None,
        padding_mask_T=None,
        indexer_features=None,
    ):
        if topk_indices_TK.size(-1) == 0:
            return q_THE.new_zeros((*q_THE.shape[:2], self.v_head_dim))
        heads = q_THE.size(1)
        kv_THP = self.wkv_b(kv_latent_TL).unflatten(-1, (heads, -1))
        k_THN, v_THV = kv_THP.split((self.qk_nope_head_dim, self.v_head_dim), dim=-1)
        k_THE = torch.cat((k_THN, k_shared_TR[:, None].expand(-1, heads, -1)), dim=-1)
        mask_TS, empty_T = _selected_key_mask(topk_indices_TK, num_keys=k_THE.size(0))
        out_BTHV, maximum, total = masked_attention(
            q_THE.unsqueeze(0).contiguous(),
            k_THE.unsqueeze(0),
            v_THV.unsqueeze(0).contiguous(),
            mask_TS,
            self.softmax_scale,
        )
        out_THV = out_BTHV[0].masked_fill(empty_T[:, None, None], 0)
        if self.training and self.aux_loss is not None:
            if attention_metadata is None or indexer_features is None:
                raise ValueError(
                    "Masked DSA training requires packed metadata and indexer features"
                )
            if aux_loss_denominator is None:
                raise ValueError("SparseIndexerLoss requires aux_loss_denominator.")
            out_THV = auxiliary_loss(
                self,
                q_THE,
                kv_latent_TL,
                k_shared_TR,
                topk_indices_TK,
                maximum,
                total,
                indexer_features,
                attention_metadata,
                padding_mask_T,
                out_THV,
                aux_loss_denominator,
            )
        return out_THV


@override(
    target=KimiDSALatentAttention.Config,
    exact=True,
    description="Expanded Kimi DSA with masked NPU FA and fused indexer KL",
)
def npu_masked_dsa_attention(config: KimiDSALatentAttention.Config):
    return derive(config, AscendMaskedDSAAttention.Config)
