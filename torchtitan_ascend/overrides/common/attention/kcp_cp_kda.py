# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""KDA context parallelism with fla_npu state-summary operators.

T denotes tokens, H heads, K/V state dimensions (both 128), C channels,
W convolution width, N local documents and R CP ranks. D concatenates the
emission and transition columns of an affine summary. Model tokens are
[1, T, H, K/V]. Prepare reads TND and emits NTD [H, T, K/V]; state/summary operators
take a singleton BNSD batch view without transposing tokens and heads.
"""

from dataclasses import dataclass

import spmd_types as spmd
import torch
import torch.distributed as dist
from attn_gym.linear.context_parallel import ContextParallelPlan
from torchtitan.config import derive, override
from torchtitan.distributed.context_parallel import get_token_fragments
from torchtitan.distributed.parallelism_context import MeshAxisName
from torchtitan.distributed.spmd_types import spmd_mesh_group
from torchtitan.models.common.attention.cp_kda import ContextParallelInnerKDA
from torchtitan.models.common.attention.cp_linear_attention import (
    ContextParallelLinearAttentionMetadata,
)
from torchtitan.models.common.attn_gym import (
    context_parallel_conv_history,
    ContextParallelRouting,
)

from torchtitan_ascend.models.common.linear_attention import causal_conv1d
from torchtitan_ascend.overrides.common.attention.kda import (
    AscendInnerKDA,
    AscendKDAKernel,
)


_CHUNK_SIZE = 64


@dataclass(frozen=True)
class _KCPRouting(ContextParallelRouting):
    cu_seqlens_cpu: list[int]
    chunk_indices: list[int]
    document_slices: tuple[slice, ...]
    conv_offsets: list[int]
    conv_output_slices: tuple[slice, ...]
    num_previous_ranks: int
    num_next_ranks: int


def _allgather_boundary_states(summary_NHKD, routing, group, *, forward):
    """Gather one boundary summary per rank and fold its document's chain."""
    from fla_npu.ops import ascendc

    gathered_RHKD = summary_NHKD.new_empty(group.size(), *summary_NHKD.shape[1:])
    dist.all_gather_into_tensor(gathered_RHKD, summary_NHKD.contiguous(), group=group)
    states_NHKV = summary_NHKD.new_zeros(
        len(routing.cu_seqlens_cpu) - 1, summary_NHKD.shape[1], 128, 128
    )
    num_ranks = routing.num_previous_ranks if forward else routing.num_next_ranks
    if num_ranks:
        ascendc.npu_merge_fwd_bwd_kernel(
            states_NHKV[0 if forward else -1],
            gathered_RHKD,
            num_ranks,
            group.rank(),
            forward=forward,
            state_v_first=False,
        )
    return states_NHKV


def _p2p_boundary_states(summary_NHKD, routing, group, *, forward):
    """Scan packed-document boundary summaries on Titan's existing CP group."""
    from fsdp_turbo.distributed.context_parallel.kda_hybrid.p2p import KdaCPContext

    offsets = routing.cu_seqlens_cpu
    context = KdaCPContext(group, group.rank(), group.size(), offsets[-1], zigzag=False)
    num_neighbors = routing.num_previous_ranks if forward else routing.num_next_ranks
    # A rank can propagate an incoming state through to its outgoing summary
    # only if both ends belong to the same continuous document. Keep E when
    # resetting the affine map [E | M], since it is the local contribution.
    if len(offsets) > 2 or not num_neighbors:
        emission_NHKV, transition_NHKK = summary_NHKD.chunk(2, dim=-1)
        summary_NHKD = torch.cat(
            (emission_NHKV, torch.zeros_like(transition_NHKK)), dim=-1
        )
    boundary_NHKV = (
        context.compute_initial_states(summary_NHKD)
        if forward
        else context.compute_terminal_gradients(summary_NHKD)
    )
    states_NHKV = boundary_NHKV.new_zeros(len(offsets) - 1, *boundary_NHKV.shape[1:])
    if num_neighbors:
        states_NHKV[0 if forward else -1] = boundary_NHKV[0]
    return states_NHKV


class _KCPChunkKDA(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q,
        k,
        v,
        raw_g,
        raw_beta,
        A_log,
        dt_bias,
        lower_bound,
        routing,
        group,
        use_p2p,
    ):
        from fla_npu.ops import ascendc

        ctx.input_dtypes = [x.dtype for x in (q, k, v, raw_g, raw_beta, A_log, dt_bias)]
        ctx.bias_shape = dt_bias.shape
        q, k, v, raw_g, raw_beta = (
            x.squeeze(0).contiguous() for x in (q, k, v, raw_g, raw_beta)
        )
        A_log, dt_bias = A_log.float(), dt_bias.float().reshape(-1)
        offsets = routing.cu_seqlens_cpu
        chunk_indices = routing.chunk_indices
        scale = q.shape[-1] ** -0.5
        (
            gk,
            aqk,
            akk,
            w,
            u,
            qg,
            kg,
            qg_scaled,
            q_hat,
            k_hat,
            q_rstd,
            k_rstd,
            beta_eff,
        ) = ascendc.npu_chunk_kda_fwd_prepare(
            q,
            k,
            v,
            raw_g,
            raw_beta,
            scale,
            layout="TND",
            cu_seqlens=offsets,
            chunk_indices=chunk_indices,
            chunk_size=_CHUNK_SIZE,
            safe_gate=True,
            lower_bound=lower_bound,
            use_gate_in_kernel=True,
            A_log=A_log,
            dt_bias=dt_bias,
            use_qk_l2norm_in_kernel=True,
            use_beta_sigmoid_in_kernel=True,
            use_exp2=True,
            backward_mode="save",
        )
        # KDA summaries consume the already gated key, as does ChunkFwdH.
        summary = ascendc.npu_pre_process_fwd_kernel_merged(
            kg.unsqueeze(0),
            w.unsqueeze(0),
            u.unsqueeze(0),
            gk=gk.unsqueeze(0),
            cu_seqlens=offsets[-2:],
            chunk_size=_CHUNK_SIZE,
        )
        ctx.boundary_states = (
            _p2p_boundary_states if use_p2p else _allgather_boundary_states
        )
        initial_state = ctx.boundary_states(summary, routing, group, forward=True)
        h, v_new, _ = ascendc.npu_chunk_fwd_h(
            kg.unsqueeze(0),
            w.unsqueeze(0),
            u.unsqueeze(0),
            gk=gk.unsqueeze(0),
            initial_state=initial_state,
            cu_seqlens=offsets,
            chunk_indices=chunk_indices,
            chunk_size=_CHUNK_SIZE,
            use_exp2=True,
            state_v_first=False,
            save_new_value=True,
        )
        h, v_new = h.squeeze(0), v_new.squeeze(0)
        output = ascendc.npu_chunk_kda_fwd_finalize(
            qg_scaled,
            aqk,
            v_new,
            # Forward Finalize retains B even for packed NTD token inputs.
            h.unsqueeze(0),
            output_layout="TND",
            cu_seqlens=offsets,
            chunk_indices=chunk_indices,
            state_v_first=False,
        )
        ctx.save_for_backward(
            q_hat,
            k_hat,
            v,
            raw_g,
            beta_eff,
            A_log,
            dt_bias,
            gk,
            aqk,
            akk,
            w,
            qg,
            kg,
            v_new,
            h,
            q_rstd,
            k_rstd,
        )
        ctx.routing, ctx.group = routing, group
        ctx.scale, ctx.lower_bound = scale, lower_bound
        return output.unsqueeze(0)

    @staticmethod
    def backward(ctx, grad_output):
        from fla_npu.ops import ascendc

        (
            q,
            k,
            v,
            raw_g,
            beta_eff,
            A_log,
            dt_bias,
            gk,
            aqk,
            akk,
            w,
            qg,
            kg,
            v_new,
            h,
            q_rstd,
            k_rstd,
        ) = ctx.saved_tensors
        offsets = ctx.routing.cu_seqlens_cpu
        chunk_indices = ctx.routing.chunk_indices
        # Prepare, the boundary summary and DHU share the head-major output gradient.
        do = grad_output.squeeze(0).transpose(0, 1).contiguous()
        d_aqk, dv_local, dq_raw = ascendc.npu_chunk_kda_bwd_prepare(
            aqk,
            v_new,
            do,
            h,
            scale=ctx.scale,
            layout="NTD",
            cu_seqlens=offsets,
            chunk_indices=chunk_indices,
        )
        # This summary API requires the vector gate in the token input dtype.
        summary = ascendc.npu_pre_process_bwd_kernel_merged(
            qg.unsqueeze(0),
            kg.unsqueeze(0),
            w.unsqueeze(0),
            do.unsqueeze(0),
            dv_local.unsqueeze(0),
            ctx.scale,
            _CHUNK_SIZE,
            gk=gk.to(qg.dtype).unsqueeze(0),
            cu_seqlens=offsets[:2],
        )
        dht = ctx.boundary_states(
            summary.unsqueeze(0), ctx.routing, ctx.group, forward=False
        )
        dh, _, dv_scan = ascendc.npu_chunk_gated_delta_rule_bwd_dhu(
            qg.unsqueeze(0),
            kg.unsqueeze(0),
            w.unsqueeze(0),
            do.unsqueeze(0),
            dv_local.unsqueeze(0),
            ctx.scale,
            _CHUNK_SIZE,
            gK=gk.unsqueeze(0),
            # KCP already propagates boundary dh0; DHU requires BF16 dht.
            dht=dht.to(qg.dtype),
            cu_seqlens=offsets,
            chunk_indices=chunk_indices,
            use_exp2=True,
            transpose_state_layout=False,
        )
        # Finalize accepts head-major saved inputs and emits token-major gradients.
        dq, dk, dv, db, dg, dA, dbias = ascendc.npu_chunk_kda_bwd_finalize(
            q,
            k,
            v.transpose(0, 1).contiguous(),
            gk,
            raw_g.transpose(0, 1).contiguous(),
            beta_eff,
            A_log,
            dt_bias.reshape(q.shape[0], 128),
            akk,
            v_new,
            h,
            dh.squeeze(0),
            dv_scan.squeeze(0),
            d_aqk,
            dq_raw,
            scale=ctx.scale,
            lower_bound=ctx.lower_bound,
            output_layout="TND",
            q_rstd=q_rstd,
            k_rstd=k_rstd,
            cu_seqlens=offsets,
            chunk_indices=chunk_indices,
        )
        beta_TH = beta_eff.transpose(0, 1)
        db = db.float() * beta_TH * (1 - beta_TH)
        gradients = [
            *(x.unsqueeze(0) for x in (dq, dk, dv, dg, db)),
            dA,
            dbias.reshape(ctx.bias_shape),
        ]
        return (
            *[
                x.to(dtype)
                for x, dtype in zip(gradients, ctx.input_dtypes, strict=True)
            ],
            None,
            None,
            None,
            None,
        )


spmd.register_local_autograd_function(_KCPChunkKDA)


class AscendKCPInnerKDA(ContextParallelInnerKDA):
    """Keep heads local and exchange recurrent states across contiguous CP shards."""

    head_dim: int
    kernel: AscendKDAKernel
    run_stages = AscendInnerKDA.run_stages

    @dataclass(kw_only=True, slots=True)
    class Config(ContextParallelInnerKDA.Config):
        concat_qkv: bool = True
        use_p2p: bool = False

    def __init__(self, config: Config):
        AscendInnerKDA.__init__(self, derive(config, AscendInnerKDA.Config))
        self.use_p2p = config.use_p2p
        if self.head_dim != 128:
            raise ValueError("Ascend KCP requires head_dim == 128.")
        if self.kernel.lower_bound is None or not -5 <= self.kernel.lower_bound < 0:
            raise ValueError("Ascend KCP requires -5 <= lower_bound < 0.")

    @staticmethod
    def prepare_cp_metadata(attention_metadata, *, permutation):
        if permutation is not None:
            raise ValueError(
                "Ascend KCP requires contiguous CP sharding without a load balancer."
            )
        if attention_metadata.varlen is None:
            raise ValueError("Ascend KCP requires global packed-sequence metadata.")
        group = spmd_mesh_group(MeshAxisName.CP)
        if group is None:
            raise RuntimeError("Ascend KCP requires an active CP group.")
        cu_seqlens = attention_metadata.varlen.cu_seq_q
        boundaries = cu_seqlens.tolist()
        # Padded metadata can repeat the final boundary; plans need nonempty documents.
        boundaries = [
            boundaries[0],
            *[
                end
                for begin, end in zip(boundaries[:-1], boundaries[1:], strict=True)
                if end != begin
            ],
        ]
        plan = ContextParallelPlan.from_fragments(
            boundaries,
            get_token_fragments(boundaries[-1], cp_size=group.size(), permutation=None),
            group.rank(),
        )
        conv_history = attention_metadata.num_conv_history_tokens
        routing = plan.routing(cu_seqlens.device, conv_history=conv_history)
        offsets = list(plan.cu_seqlens)
        document_bounds = tuple(zip(offsets[:-1], offsets[1:], strict=True))
        # FLA NPU expects flat (document, chunk) pairs in document order.
        chunk_indices = [
            index
            for document, (begin, end) in enumerate(document_bounds)
            for chunk in range((end - begin + _CHUNK_SIZE - 1) // _CHUNK_SIZE)
            for index in (document, chunk)
        ]
        # Each document is prefixed with its fixed-width convolution history.
        conv_offsets = [
            offset + document * conv_history for document, offset in enumerate(offsets)
        ]
        return ContextParallelLinearAttentionMetadata(
            varlen=attention_metadata.varlen,
            num_conv_history_tokens=conv_history,
            cp_routing=_KCPRouting(
                **vars(routing),
                cu_seqlens_cpu=offsets,
                chunk_indices=chunk_indices,
                document_slices=tuple(
                    slice(begin, end) for begin, end in document_bounds
                ),
                conv_offsets=conv_offsets,
                conv_output_slices=tuple(
                    slice(begin + conv_history, end)
                    for begin, end in zip(
                        conv_offsets[:-1], conv_offsets[1:], strict=True
                    )
                ),
                num_previous_ranks=len(plan.predecessors[0]),
                num_next_ranks=len(plan.successors[0]),
            ),
        )

    def short_convolution(
        self, qkv_1TC, conv_weight_C1W, initial_state=None, *, cu_seqlens, routing
    ):
        if initial_state is not None:
            raise ValueError(
                "Ascend KCP constructs convolution history from the CP shards."
            )
        group = spmd_mesh_group(MeshAxisName.CP)
        if group is None:
            raise RuntimeError("Ascend KCP requires an active CP group.")
        histories_NWC = context_parallel_conv_history(qkv_1TC, routing, group)
        offsets = routing.cu_seqlens_cpu
        if histories_NWC is None:
            return causal_conv1d(
                qkv_1TC.squeeze(0), conv_weight_C1W, offsets
            ).unsqueeze(0)
        # Prefix each local document with its halo, so ordinary packed convolution
        # handles both output and history gradients without mutable state buffers.
        segments = []
        for document, token_slice in enumerate(routing.document_slices):
            segments.extend((histories_NWC[document], qkv_1TC[0, token_slice]))
        convolved_TC = causal_conv1d(
            torch.cat(segments), conv_weight_C1W, routing.conv_offsets
        )
        return torch.cat(
            [convolved_TC[token_slice] for token_slice in routing.conv_output_slices]
        ).unsqueeze(0)

    def kda_core(
        self,
        q_1THK,
        k_1THK,
        v_1THV,
        raw_gate_1THK,
        raw_beta_1TH,
        A_log_H,
        dt_bias_HK,
        *,
        cu_seqlens,
        routing
    ):
        group = spmd_mesh_group(MeshAxisName.CP)
        if group is None:
            raise RuntimeError("Ascend KCP requires an active CP group.")
        routing.validate(q_1THK, group)
        return _KCPChunkKDA.apply(
            q_1THK,
            k_1THK,
            v_1THV,
            raw_gate_1THK,
            raw_beta_1TH,
            A_log_H,
            dt_bias_HK,
            self.kernel.lower_bound,
            routing,
            group,
            self.use_p2p,
        )


@override(
    target=ContextParallelInnerKDA.Config,
    exact=True,
    description="KDA CP on Ascend: KCP with fla-npu state-summary operators",
)
def npu_cp_kda(
    cfg: ContextParallelInnerKDA.Config,
    *,
    concat_qkv: bool = True,
    use_p2p: bool = False
) -> AscendKCPInnerKDA.Config:
    return derive(
        cfg,
        AscendKCPInnerKDA.Config,
        concat_qkv=concat_qkv,
        use_p2p=use_p2p,
        kernel=derive(cfg.kernel, AscendKDAKernel.Config),
    )
