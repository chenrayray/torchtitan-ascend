# Copyright (c) 2026 Tianjin University
# SPDX-License-Identifier: BSD-3-Clause
# Operator composition adapted from flash-linear-attention-npu's GDN example.
# See LICENSE.

"""Ascend GDN kernels and fused QKV projection for fixed-length documents."""

from dataclasses import dataclass
from importlib import import_module

import torch
import torch.nn.functional as F
from torchtitan.config import derive, override
from torchtitan.models.base.module import Module
from torchtitan.models.common.attention.gdn import GDN, GDNKernel, InnerGDN
from torchtitan.models.common.attention.linear_attention import LinearAttentionMetadata

from torchtitan_ascend.device import require_device
from torchtitan_ascend.models.common.linear_attention import causal_conv1d


def _chunk_indices(offsets, chunk_size):
    if offsets is None:
        return None
    return [
        index
        for seq, (begin, end) in enumerate(zip(offsets[:-1], offsets[1:], strict=True))
        for chunk in range((end - begin + chunk_size - 1) // chunk_size)
        for index in (seq, chunk)
    ]


class _ChunkGDN(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, g, beta, offsets, layout):
        from fla_npu.ops import ascendc

        # The AscendC training operators require 64-token chunks.
        ctx.options = dict(
            layout=layout,
            chunk_size=64,
            cu_seqlens=offsets,
            chunk_indices=_chunk_indices(offsets, 64),
            use_qk_l2norm_in_kernel=True,
        )
        ctx.scale = q.shape[-1] ** -0.5
        (
            out,
            _,
            cumulative_g,
            inverse,
            _,
            _,
            q_hat,
            k_hat,
            q_rstd,
            k_rstd,
        ) = ascendc.chunk_gated_delta_rule_fwd(
            q, k, v, g, beta, scale=ctx.scale, **ctx.options
        )
        ctx.save_for_backward(
            q_hat, k_hat, v, cumulative_g, beta, inverse, q_rstd, k_rstd
        )
        return out

    @staticmethod
    def backward(ctx, grad_output):
        from fla_npu.ops import ascendc

        q, k, v, g, beta, inverse, q_rstd, k_rstd = ctx.saved_tensors
        dq, dk, dv, dbeta, dg, *_ = ascendc.chunk_gated_delta_rule_bwd(
            q,
            k,
            v,
            g,
            beta,
            inverse,
            grad_output.contiguous(),
            ctx.scale,
            q_rstd=q_rstd,
            k_rstd=k_rstd,
            **ctx.options,
        )
        return dq, dk, dv, dg, dbeta, None, None


class AscendGDNKernel(GDNKernel):
    @dataclass(kw_only=True, slots=True)
    class Config(GDNKernel.Config):
        pass

    def __init__(self, config: Config):
        require_device("Ascend950", feature="fla-npu GDN")
        # Register the selected operator package before model initialization.
        import_module("fla_npu")
        # GDNKernel.__init__ requires attn_gym GDN kernels, replaced on NPU.
        Module.__init__(self)

    def forward(self, q, k, v, g, beta, *, cu_seqlens=None, head_first=False):
        if head_first:
            if cu_seqlens is not None:
                raise ValueError("BNSD GDN does not support cu_seqlens")
            return _ChunkGDN.apply(
                q.contiguous(), k.contiguous(), v.contiguous(), g, beta, None, "BNSD"
            )
        offsets = cu_seqlens.tolist() if cu_seqlens is not None else None
        tensors = [
            t.unsqueeze(0).contiguous() for t in (q, k, v, g.float(), beta.float())
        ]
        return _ChunkGDN.apply(*tensors, offsets, "BSND").squeeze(0)


class AscendBSNDGDNKernel(GDNKernel):
    """Run the FSDPTurbo AscendC kernel with sequence-major inputs."""

    @dataclass(kw_only=True, slots=True)
    class Config(GDNKernel.Config):
        pass

    def __init__(self, config: Config):
        require_device("Ascend950", feature="FSDPTurbo GDN")
        # GDNKernel.__init__ requires attn_gym GDN kernels, replaced on NPU.
        Module.__init__(self)

    def forward(self, q, k, v, g, beta, *, cu_seqlens=None, head_first=False):
        from fsdp_turbo.ops.chunk_gated_delta_rule.chunk_gated_delta_rule_ascendc import (
            chunk_gated_delta_rule_ascendc,
        )

        if head_first:
            q, k, v = (x.transpose(1, 2).contiguous() for x in (q, k, v))
        else:
            q, k, v, g, beta = (x.unsqueeze(0) for x in (q, k, v, g, beta))
        output, _ = chunk_gated_delta_rule_ascendc(
            q,
            k,
            v,
            g.float(),
            beta.float(),
            cu_seqlens=cu_seqlens,
            use_qk_l2norm_in_kernel=True,
        )
        return output if head_first else output.squeeze(0)


class AscendInnerGDN(InnerGDN):
    kernel: torch.nn.Module

    @dataclass(kw_only=True, slots=True)
    class Config(InnerGDN.Config):
        pass

    def __init__(self, config: Config):
        require_device("Ascend950", feature="fla-npu GDN convolution")
        # Build the NPU subtree without the upstream CUDA kernel requirements.
        Module.__init__(self)
        self.kernel = config.kernel.build()

    def forward(
        self,
        query_TC,
        key_TC,
        value_TC,
        a_TH,
        b_TH,
        conv_q_weight_C1W,
        conv_k_weight_C1W,
        conv_v_weight_C1W,
        A_log_H,
        dt_bias_H,
        *,
        key_head_dim,
        value_head_dim,
        attention_metadata: LinearAttentionMetadata | None,
    ):
        if (
            attention_metadata is not None
            and type(attention_metadata) is not LinearAttentionMetadata
        ):
            raise NotImplementedError(
                "fla-npu GDN does not support context-parallel attention metadata"
            )
        return super().forward(
            query_TC,
            key_TC,
            value_TC,
            a_TH,
            b_TH,
            conv_q_weight_C1W,
            conv_k_weight_C1W,
            conv_v_weight_C1W,
            A_log_H,
            dt_bias_H,
            key_head_dim=key_head_dim,
            value_head_dim=value_head_dim,
            attention_metadata=attention_metadata,
        )

    def short_convolution(
        self, x_TC, weight_C1W, initial_state=None, *, cu_seqlens, routing
    ):
        if initial_state is not None or routing is not None:
            raise NotImplementedError(
                "fla-npu GDN convolution does not support cached state or context parallelism"
            )
        return causal_conv1d(x_TC, weight_C1W, cu_seqlens)


@override(
    target=InnerGDN.Config,
    exact=True,
    description="AscendC GDN convolution and selected recurrent kernel",
)
def npu_gated_delta_net(
    cfg: InnerGDN.Config, *, turbo_gdn: bool = False
) -> AscendInnerGDN.Config:
    kernel = AscendBSNDGDNKernel if turbo_gdn else AscendGDNKernel
    return derive(cfg, AscendInnerGDN.Config, kernel=derive(cfg.kernel, kernel.Config))


class AscendFusedQKVGDN(GDN):
    """Fuse QKV projection and convolution without changing checkpoint parameters.

    B: documents, L: document length, T: tokens, H: heads, K: head width,
    D: model width, C: combined channels, W: convolution width.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(GDN.Config):
        seq_len: int

        def __post_init__(self):
            GDN.Config.__post_init__(self)
            if self.seq_len <= 0:
                raise ValueError("Fused GDN requires a positive seq_len")
            q, k, v = self.in_proj_q, self.in_proj_k, self.in_proj_v
            if (
                q.bias
                or k.bias
                or v.bias
                or self.key_head_dim <= 0
                or self.key_head_dim != self.value_head_dim
                or q.out_features != k.out_features
                or q.out_features % self.key_head_dim
                or v.out_features != self.n_heads * self.value_head_dim
            ):
                raise ValueError(
                    "Fused GDN requires bias-free QKV with equal head widths"
                )

    def __init__(self, config: Config):
        super().__init__(config)
        self.seq_len = config.seq_len
        self.qkv_heads = (
            config.in_proj_q.out_features // config.key_head_dim,
            config.in_proj_k.out_features // config.key_head_dim,
            config.n_heads,
        )

    def forward(self, x_TD, attention_metadata=None):
        from fsdp_turbo.ops.npu.causal_conv1d_ascendc import AscendCCausalConv1dFunction

        qkv_TC = F.linear(
            x_TD,
            torch.cat(
                (self.in_proj_q.weight, self.in_proj_k.weight, self.in_proj_v.weight)
            ),
        )
        gate_THK = self.in_proj_z(x_TD).unflatten(
            -1, (self.qkv_heads[-1], self.value_head_dim)
        )
        a_TH, b_TH = self.in_proj_a(x_TD), self.in_proj_b(x_TD)
        weight_CW = torch.cat(
            (self.conv_q.weight, self.conv_k.weight, self.conv_v.weight)
        ).squeeze(1)
        # Keep the head-first convolution output for the BNSD kernel.
        qkv_BHLK, _ = AscendCCausalConv1dFunction.apply(
            qkv_TC.unflatten(0, (-1, self.seq_len)),
            weight_CW.to(qkv_TC.dtype),
            sum(self.qkv_heads),
            None,
            None,
            None,
            "silu",
        )
        g_TH = -self.A_log.float().exp() * F.softplus(a_TH.float() + self.dt_bias)
        beta_TH = b_TH.sigmoid().float()
        output_BLHK = self.inner_attention.kernel(
            *qkv_BHLK.split(self.qkv_heads, dim=1),
            g_TH.unflatten(0, (-1, self.seq_len)),
            beta_TH.unflatten(0, (-1, self.seq_len)),
            head_first=True,
        )
        output_THK = self.norm(output_BLHK.flatten(0, 1), gate_THK)
        return self.out_proj(output_THK.flatten(1))
