# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Copyright (c) 2026 Tianjin University
# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Ascend implementations of Kimi Delta Attention components.

The model uses [1, T, H, D], with a singleton batch and packed tokens T.
The FLA interface uses TND ([T, H, D]) for packed inputs and head-major
([H, T, ...]) saved caches. Graph boundary shapes use T (tokens), H (heads),
K/V (head dimensions), C (64-token chunk width), and N (number of chunks).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from importlib import import_module

import torch
import spmd_types as spmd  # usort: skip  # must import after torch on NPU
from torch._subclasses.fake_tensor import FakeTensor
from torch.fx.experimental.proxy_tensor import get_proxy_mode
from torchtitan.config import derive, override
from torchtitan.models.base.module import Module
from torchtitan.models.common.attention.kda import InnerKDA, KDAKernel
from torchtitan.models.common.attention.linear_attention import LinearAttentionMetadata

from torchtitan_ascend.device import require_device
from torchtitan_ascend.models.common.linear_attention import get_causal_conv1d

__all__ = [
    "AscendInnerKDA",
    "AscendKDAKernel",
    "AscendChunkKDAFunction",
    "chunk_kda",
    "npu_kda",
]


def _is_tracing(*tensors: torch.Tensor | None) -> bool:
    if (
        torch.compiler.is_compiling()
        or get_proxy_mode() is not None
        or spmd.is_type_checking()
    ):
        return True
    return any(isinstance(t, FakeTensor) for t in tensors if t is not None)


def _l2norm(x):
    """Normalize the last dimension using FLA's FP32 semantics and epsilon."""
    x_f = x.float()
    return (x_f * torch.rsqrt(x_f.pow(2).sum(-1, keepdim=True) + 1e-6)).type_as(x)


def _normalize_cu_seqlens(
    cu_seqlens: torch.Tensor | None, num_tokens: int
) -> list[int]:
    """Convert runtime boundary tensor to FLA's host list with empty docs stripped."""
    if cu_seqlens is None:
        return [0, num_tokens]
    if cu_seqlens.device.type != "cpu":
        cu_seqlens = cu_seqlens.detach().cpu()
    offsets = [int(x) for x in cu_seqlens.tolist()]
    if len(offsets) < 2:
        raise ValueError(
            "cu_seqlens must contain at least the start and end boundaries."
        )
    # Remove empty documents while preserving nonempty sequence boundaries.
    return [
        offsets[0],
        *[
            end
            for start, end in zip(offsets[:-1], offsets[1:], strict=True)
            if end != start
        ],
    ]


def _normalize_chunk_indices(chunk_indices: torch.Tensor | None):
    if chunk_indices is None:
        return None
    if chunk_indices.device.type != "cpu":
        chunk_indices = chunk_indices.detach().cpu()
    return chunk_indices.tolist()


if hasattr(torch.ops.torchtitan_ascend, "kda_fwd"):
    _kda_fwd = torch.ops.torchtitan_ascend.kda_fwd
    _kda_bwd = torch.ops.torchtitan_ascend.kda_bwd
else:

    # Explicit schemas preserve FLA's optional outputs; infer_schema cannot infer
    # optional tensor returns in the selected PyTorch version. Tensor arguments
    # must be positional in custom-op schemas, but callers can still name them.
    @torch.library.custom_op(
        "torchtitan_ascend::kda_fwd",
        mutates_args=(),
        schema=(
            "(Tensor q_THK, Tensor k_THK, Tensor v_THV, Tensor g_THK, Tensor beta_TH, "
            "Tensor? initial_state, bool output_final_state, Tensor? cu_seqlens, "
            "Tensor? chunk_indices, bool safe_gate, float? lower_bound, bool use_gate_in_kernel, "
            "Tensor A_log_H, Tensor dt_bias_HK, float scale, int chunk_size, "
            "bool use_qk_l2norm_in_kernel, bool use_beta_sigmoid_in_kernel) "
            "-> (Tensor, Tensor?, Tensor?, Tensor?, Tensor?, Tensor?, Tensor?, Tensor?, "
            "Tensor?, Tensor?, Tensor?, Tensor?, Tensor?, Tensor?, Tensor?, Tensor?)"
        ),
    )
    def _kda_fwd(
        q_THK: torch.Tensor,
        k_THK: torch.Tensor,
        v_THV: torch.Tensor,
        g_THK: torch.Tensor,
        beta_TH: torch.Tensor,
        initial_state: torch.Tensor | None,
        output_final_state: bool,
        cu_seqlens: torch.Tensor | None,
        chunk_indices: torch.Tensor | None,
        safe_gate: bool,
        lower_bound: float | None,
        use_gate_in_kernel: bool,
        A_log_H: torch.Tensor,
        dt_bias_HK: torch.Tensor,
        scale: float,
        chunk_size: int,
        use_qk_l2norm_in_kernel: bool,
        use_beta_sigmoid_in_kernel: bool,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        from fla_npu.ops import ascendc

        # FLA exports normalized Q/K, their inverse norms, and effective beta
        # head-major ([H, T, ...]) even for TND inputs. Allocate them inside the
        # pure custom op so make_fx / functionalization see zero input mutations.
        q_head_shape = q_THK.transpose(0, 1).shape
        k_head_shape = k_THK.transpose(0, 1).shape
        beta_head_shape = beta_TH.transpose(0, 1).shape
        q_hat_out = q_THK.new_empty(q_head_shape) if use_qk_l2norm_in_kernel else None
        k_hat_out = k_THK.new_empty(k_head_shape) if use_qk_l2norm_in_kernel else None
        q_rstd_out = (
            torch.empty(q_head_shape[:-1], dtype=torch.float32, device=q_THK.device)
            if use_qk_l2norm_in_kernel
            else None
        )
        k_rstd_out = (
            torch.empty(k_head_shape[:-1], dtype=torch.float32, device=k_THK.device)
            if use_qk_l2norm_in_kernel
            else None
        )
        beta_eff_out = (
            torch.empty(beta_head_shape, dtype=torch.float32, device=beta_TH.device)
            if use_beta_sigmoid_in_kernel
            else None
        )
        # FLA updates its initial state in place. Return an updated copy so the
        # dispatcher sees a pure op; the Function copies it back when provided.
        initial_state = None if initial_state is None else initial_state.clone()
        (
            o,
            final_state,
            gk,
            Aqk,
            Akk,
            w,
            _,
            qg,
            kg,
            v_new,
            h,
            initial_state_out,
        ) = ascendc.npu_chunk_kda_fwd(
            q_THK,
            k_THK,
            v_THV,
            g_THK,
            beta_TH,
            layout="TND",
            initial_state=initial_state,
            output_final_state=output_final_state,
            cu_seqlens=_normalize_cu_seqlens(cu_seqlens, q_THK.shape[0]),
            chunk_indices=_normalize_chunk_indices(chunk_indices),
            safe_gate=safe_gate,
            lower_bound=lower_bound,
            use_gate_in_kernel=use_gate_in_kernel,
            A_log=A_log_H,
            dt_bias=dt_bias_HK,
            disable_recompute=True,
            scale=scale,
            chunk_size=chunk_size,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
            use_exp2=True,
            q_hat_out=q_hat_out,
            k_hat_out=k_hat_out,
            q_rstd_out=q_rstd_out,
            k_rstd_out=k_rstd_out,
            beta_eff_out=beta_eff_out,
        )
        return (
            o,
            final_state,
            gk,
            Aqk,
            Akk,
            w,
            qg,
            kg,
            v_new,
            h,
            initial_state_out,
            q_hat_out,
            k_hat_out,
            q_rstd_out,
            k_rstd_out,
            beta_eff_out,
        )

    @_kda_fwd.register_fake
    def _kda_fwd_fake(
        q_THK,
        k_THK,
        v_THV,
        g_THK,
        beta_TH,
        initial_state,
        output_final_state,
        cu_seqlens,
        chunk_indices,
        safe_gate,
        lower_bound,
        use_gate_in_kernel,
        A_log_H,
        dt_bias_HK,
        scale,
        chunk_size,
        use_qk_l2norm_in_kernel,
        use_beta_sigmoid_in_kernel,
    ):
        tokens, heads, key_dim = q_THK.shape
        value_dim = v_THV.shape[-1]
        num_chunks = (
            (tokens + chunk_size - 1) // chunk_size
            if cu_seqlens is None
            else torch.library.get_ctx().new_dynamic_size()
        )
        state_dims = (key_dim, value_dim)
        key_shape = (heads, tokens, key_dim)
        value_shape = (heads, tokens, value_dim)
        matrix_shape = (heads, tokens, chunk_size)
        final_state = (
            q_THK.new_empty(
                (
                    1
                    if cu_seqlens is None
                    else torch.library.get_ctx().new_dynamic_size(),
                    heads,
                    *state_dims,
                ),
                dtype=torch.float32,
            )
            if output_final_state
            else None
        )
        return (
            q_THK.new_empty((tokens, heads, value_dim)),  # o (T, H, V)
            final_state,
            q_THK.new_empty(key_shape, dtype=torch.float32),  # gk
            q_THK.new_empty(matrix_shape),  # Aqk
            q_THK.new_empty(matrix_shape),  # Akk
            q_THK.new_empty(key_shape),  # w
            q_THK.new_empty(key_shape),  # qg
            q_THK.new_empty(key_shape),  # kg
            q_THK.new_empty(value_shape),  # v_new
            q_THK.new_empty((num_chunks, heads, *state_dims)),  # h (N, H, K, V)
            torch.empty_like(initial_state) if initial_state is not None else None,
            q_THK.new_empty(key_shape) if use_qk_l2norm_in_kernel else None,
            k_THK.new_empty(key_shape) if use_qk_l2norm_in_kernel else None,
            q_THK.new_empty((heads, tokens), dtype=torch.float32)
            if use_qk_l2norm_in_kernel
            else None,
            k_THK.new_empty((heads, tokens), dtype=torch.float32)
            if use_qk_l2norm_in_kernel
            else None,
            beta_TH.new_empty((heads, tokens), dtype=torch.float32)
            if use_beta_sigmoid_in_kernel
            else None,
        )

    @torch.library.custom_op(
        "torchtitan_ascend::kda_bwd",
        mutates_args=(),
        schema=(
            "(Tensor q_in, Tensor k_in, Tensor v_THV, Tensor beta_TH, Tensor? gk_HTK, "
            "Tensor? Aqk_HTC, Tensor? Akk_HTC, Tensor? w_HTK, Tensor? qg_HTK, "
            "Tensor? kg_HTK, Tensor? v_new_HTV, Tensor? h_NHKV, Tensor do_THV, float scale, "
            "Tensor? raw_g, Tensor? A_log, Tensor? dt_bias, int chunk_size, bool safe_gate, "
            "float? lower_bound, bool use_gate_in_kernel, Tensor? cu_seqlens, "
            "Tensor? chunk_indices, Tensor? q_rstd, Tensor? k_rstd) "
            "-> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor?, Tensor?, Tensor?)"
        ),
    )
    def _kda_bwd(
        q_in: torch.Tensor,
        k_in: torch.Tensor,
        v_THV: torch.Tensor,
        beta_TH: torch.Tensor,
        gk_HTK: torch.Tensor | None,
        Aqk_HTC: torch.Tensor | None,
        Akk_HTC: torch.Tensor | None,
        w_HTK: torch.Tensor | None,
        qg_HTK: torch.Tensor | None,
        kg_HTK: torch.Tensor | None,
        v_new_HTV: torch.Tensor | None,
        h_NHKV: torch.Tensor | None,
        do_THV: torch.Tensor,
        scale: float,
        raw_g: torch.Tensor | None,
        A_log: torch.Tensor | None,
        dt_bias: torch.Tensor | None,
        chunk_size: int,
        safe_gate: bool,
        lower_bound: float | None,
        use_gate_in_kernel: bool,
        cu_seqlens: torch.Tensor | None,
        chunk_indices: torch.Tensor | None,
        q_rstd: torch.Tensor | None,
        k_rstd: torch.Tensor | None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        from fla_npu.ops import ascendc

        outputs = ascendc.npu_chunk_kda_bwd(
            q_in,
            k_in,
            v_THV,
            beta_TH,
            gk_HTK,
            Aqk_HTC,
            Akk_HTC,
            w_HTK,
            qg_HTK,
            kg_HTK,
            v_new_HTV,
            h_NHKV,
            do_THV,
            scale,
            raw_g=raw_g,
            A_log=A_log,
            dt_bias=dt_bias,
            chunk_size=chunk_size,
            safe_gate=safe_gate,
            lower_bound=lower_bound,
            use_gate_in_kernel=use_gate_in_kernel,
            cu_seqlens=_normalize_cu_seqlens(cu_seqlens, v_THV.shape[0]),
            chunk_indices=_normalize_chunk_indices(chunk_indices),
            disable_recompute=True,
            use_exp2=True,
            state_v_first=False,
            implementation="optimized",
            q_rstd=q_rstd,
            k_rstd=k_rstd,
            layout="TND",
        )
        # Real AscendC kernels always return fresh device outputs. On CPU,
        # unit-test mocks may echo input tensors directly, which custom_op forbids.
        if v_THV.device.type == "cpu":
            outputs = tuple(
                out.clone() if isinstance(out, torch.Tensor) else out for out in outputs
            )
        return outputs

    @_kda_bwd.register_fake
    def _kda_bwd_fake(
        q_in,
        k_in,
        v_THV,
        beta_TH,
        gk_HTK,
        Aqk_HTC,
        Akk_HTC,
        w_HTK,
        qg_HTK,
        kg_HTK,
        v_new_HTV,
        h_NHKV,
        do_THV,
        scale,
        raw_g,
        A_log,
        dt_bias,
        chunk_size,
        safe_gate,
        lower_bound,
        use_gate_in_kernel,
        cu_seqlens,
        chunk_indices,
        q_rstd,
        k_rstd,
    ):
        # Optimized V2 TND backward returns token-major dq/dk/dv/db matching
        # their inputs, dg matching raw_g, and dA/dbias in float32. q_in/k_in
        # may be head-major when use_qk_l2norm_in_kernel=True, so derive (T, H)
        # from v_THV.
        tokens, heads, value_dim = v_THV.shape
        key_dim = q_in.shape[-1]
        return (
            q_in.new_empty((tokens, heads, key_dim)),
            k_in.new_empty((tokens, heads, key_dim)),
            v_THV.new_empty((tokens, heads, value_dim)),
            torch.empty_like(beta_TH, memory_format=torch.contiguous_format),
            q_in.new_empty(
                (tokens, heads, key_dim),
                dtype=raw_g.dtype if raw_g is not None else torch.float32,
            ),
            None,
            q_in.new_empty((heads,), dtype=torch.float32)
            if use_gate_in_kernel and A_log is not None
            else None,
            torch.empty_like(
                dt_bias, dtype=torch.float32, memory_format=torch.contiguous_format
            )
            if use_gate_in_kernel and dt_bias is not None
            else None,
        )


class AscendChunkKDAFunction(torch.autograd.Function):
    """Fused KDA forward/backward with Q/K L2Norm and beta sigmoid.

    Backward supports head dimension 128.
    """

    @staticmethod
    def forward(
        ctx,
        q,
        k,
        v,
        g,
        beta,
        scale,
        initial_state,
        output_final_state,
        state_v_first,
        cu_seqlens,
        chunk_indices,
        chunk_size,
        safe_gate,
        lower_bound,
        use_gate_in_kernel,
        A_log,
        dt_bias,
        use_qk_l2norm_in_kernel,
        use_beta_sigmoid_in_kernel,
    ):
        """Run fused KDA through the public AscendC interface for varlen inputs."""
        tracing = _is_tracing(q, k, v, g, beta, cu_seqlens, chunk_indices)
        if cu_seqlens is not None:
            if not torch.is_tensor(cu_seqlens):
                cu_seqlens = torch.tensor(cu_seqlens, dtype=torch.int64, device="cpu")
            elif not tracing and cu_seqlens.device.type != "cpu":
                # Convert device boundaries to host once in Eager so backward
                # reuses the saved CPU tensor without a second D2H sync.
                cu_seqlens = cu_seqlens.detach().cpu()
        if chunk_indices is not None:
            if not torch.is_tensor(chunk_indices):
                chunk_indices = torch.tensor(
                    chunk_indices, dtype=torch.int64, device="cpu"
                )
            elif not tracing and chunk_indices.device.type != "cpu":
                chunk_indices = chunk_indices.detach().cpu()

        # aclnn rejects bf16 gate params with 161002; the ascendc kernels
        # consume A_log/dt_bias in fp32.
        A_log_in_dt, dt_bias_in_dt = A_log.dtype, dt_bias.dtype
        A_log = A_log.float()
        dt_bias = dt_bias.float()

        ctx.num_heads = q.shape[2]
        ctx.g_in_dt, ctx.beta_in_dt = g.dtype, beta.dtype
        q, k, v, g, beta = (x.squeeze(0).contiguous() for x in (q, k, v, g, beta))

        (
            o,
            final_state,
            gk,
            Aqk,
            Akk,
            w,
            qg,
            kg,
            v_new,
            h,
            initial_state_out,
            q_hat,
            k_hat,
            q_rstd,
            k_rstd,
            beta_eff,
        ) = _kda_fwd(
            q,
            k,
            v,
            g,
            beta,
            initial_state=initial_state,
            output_final_state=output_final_state,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            safe_gate=safe_gate,
            lower_bound=lower_bound,
            use_gate_in_kernel=use_gate_in_kernel,
            A_log_H=A_log,
            dt_bias_HK=dt_bias,
            scale=float(scale),
            chunk_size=chunk_size,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
        )
        if initial_state is not None:
            initial_state.copy_(initial_state_out)

        q_n = q_hat if use_qk_l2norm_in_kernel else q
        k_n = k_hat if use_qk_l2norm_in_kernel else k
        beta_f = beta_eff if use_beta_sigmoid_in_kernel else beta

        ctx.save_for_backward(
            q_n,
            k_n,
            v,
            gk,
            g,
            beta_f,
            A_log,
            dt_bias,
            Aqk,
            Akk,
            w,
            qg,
            kg,
            v_new,
            h,
            q_rstd,
            k_rstd,
            cu_seqlens,
            chunk_indices,
        )
        ctx.chunk_size = chunk_size
        ctx.safe_gate = safe_gate
        ctx.lower_bound = lower_bound
        ctx.scale = scale
        ctx.use_gate_in_kernel = use_gate_in_kernel
        ctx.use_beta_sigmoid_in_kernel = use_beta_sigmoid_in_kernel
        ctx.A_log_in_dt = A_log_in_dt
        ctx.dt_bias_in_dt = dt_bias_in_dt
        ctx.dt_bias_shape = dt_bias.shape
        return o.unsqueeze(0).type_as(q), final_state

    @staticmethod
    def backward(ctx, do, dht):
        (
            q_n,
            k_n,
            v,
            gk,
            g,
            beta_f,
            A_log,
            dt_bias,
            Aqk,
            Akk,
            w,
            qg,
            kg,
            v_new,
            h,
            q_rstd,
            k_rstd,
            cu_seqlens,
            chunk_indices,
        ) = ctx.saved_tensors

        head_dim = q_n.shape[-1]
        assert head_dim == 128, "NPU KDA backward requires head_dim == 128"

        # Only the saved sigmoid output needs conversion to token-major.
        beta_TH = (
            beta_f.transpose(0, 1).contiguous()
            if ctx.use_beta_sigmoid_in_kernel
            else beta_f
        )
        dq, dk, dv, db, dg, dh0, dA, dbias = _kda_bwd(
            q_n,
            k_n,
            v,
            beta_TH,
            gk,
            Aqk,
            Akk,
            w,
            qg,
            kg,
            v_new,
            h,
            do.squeeze(0).contiguous(),
            float(ctx.scale),
            raw_g=g if ctx.use_gate_in_kernel else None,
            A_log=A_log,
            dt_bias=(
                dt_bias.reshape(ctx.num_heads, head_dim)
                if dt_bias is not None
                else None
            ),
            chunk_size=ctx.chunk_size,
            safe_gate=ctx.safe_gate,
            lower_bound=ctx.lower_bound,
            use_gate_in_kernel=ctx.use_gate_in_kernel,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            q_rstd=q_rstd,
            k_rstd=k_rstd,
        )

        # Apply the sigmoid derivative using the forward beta result.
        if ctx.use_beta_sigmoid_in_kernel:
            db = db.float() * beta_TH * (1 - beta_TH)

        dq, dk, dv, dg, db = (x.unsqueeze(0) for x in (dq, dk, dv, dg, db))

        return (
            dq.to(q_n),
            dk.to(k_n),
            dv.to(v),
            dg.to(ctx.g_in_dt),
            db.to(ctx.beta_in_dt),
            None,  # scale
            None,  # initial_state
            None,  # output_final_state
            None,  # state_v_first
            None,  # cu_seqlens
            None,  # chunk_indices
            None,  # chunk_size
            None,  # safe_gate
            None,  # lower_bound
            None,  # use_gate_in_kernel
            dA.to(ctx.A_log_in_dt) if dA is not None else None,  # A_log
            dbias.reshape(ctx.dt_bias_shape).to(ctx.dt_bias_in_dt)
            if dbias is not None
            else None,  # dt_bias
            None,  # use_qk_l2norm_in_kernel
            None,  # use_beta_sigmoid_in_kernel
        )


# KDA runs on rank-local heads inside InnerKDA's local SPMD region.
# Register its autograd function for debug.spmd_typechecking.
spmd.register_local_autograd_function(AscendChunkKDAFunction)


def chunk_kda(
    q,
    k,
    v,
    g,
    beta,
    scale=None,
    initial_state=None,
    output_final_state=False,
    use_qk_l2norm_in_kernel=False,
    use_gate_in_kernel=False,
    use_beta_sigmoid_in_kernel=False,
    allow_neg_eigval=False,
    safe_gate=False,
    lower_bound=None,
    chunk_size=64,
    disable_recompute=False,
    return_intermediate_states=False,
    state_v_first=False,
    cu_seqlens=None,
    cu_seqlens_cpu=None,
    cp_context=None,
    **kwargs,
):
    """Run AscendC KDA on packed [1, T, H, 128] inputs.

    Without cu_seqlens, all tokens belong to one packed sequence.
    """
    if allow_neg_eigval:
        raise ValueError("NPU KDA backend does not support allow_neg_eigval=True.")
    if cp_context is not None:
        raise ValueError("NPU KDA backend does not support cp_context.")
    A_log = kwargs.pop("A_log", None)
    dt_bias = kwargs.pop("dt_bias", None)
    if kwargs:
        raise ValueError(
            f"NPU KDA backend got unsupported arguments: {', '.join(sorted(kwargs))}."
        )
    if q.ndim != 4 or q.shape[0] != 1:
        raise ValueError("NPU KDA expects packed inputs with shape [1, T, H, D].")
    if q.shape[-1] != 128:
        raise ValueError(
            f"NPU KDA backend requires head_dim == 128, got {q.shape[-1]}."
        )
    if initial_state is not None or output_final_state:
        raise ValueError("KDA training does not support initial or final states.")
    if disable_recompute is not False:
        raise ValueError("NPU KDA backend always disables recompute.")
    if return_intermediate_states:
        raise ValueError("NPU KDA backend does not support intermediate states.")
    # Keep boundaries as tensor inputs until the custom op's real execution so
    # FakeTensor capture records runtime-varying packed document boundaries.
    if cu_seqlens_cpu is not None:
        cu_seqlens = cu_seqlens_cpu
    if cu_seqlens is not None:
        if torch.is_tensor(cu_seqlens):
            if cu_seqlens.numel() < 2:
                raise ValueError(
                    "cu_seqlens must contain at least the start and end boundaries."
                )
        elif len(cu_seqlens) < 2:
            raise ValueError(
                "cu_seqlens must contain at least the start and end boundaries."
            )
    chunk_indices = None
    # The backend derives the canonical sequence-major chunk table;
    # let it select the ordering by passing None.
    o, final_state = AscendChunkKDAFunction.apply(
        q,
        k,
        v,
        g,
        beta,
        scale if scale is not None else q.shape[-1] ** -0.5,
        initial_state,
        output_final_state,
        state_v_first,
        cu_seqlens,
        chunk_indices,
        chunk_size,
        safe_gate,
        lower_bound,
        use_gate_in_kernel,
        A_log,
        dt_bias,
        use_qk_l2norm_in_kernel,
        use_beta_sigmoid_in_kernel,
    )
    return o, final_state


class AscendKDAKernel(KDAKernel):
    """``KDAKernel`` using fla_npu AscendC kernels with head_dim=128."""

    @dataclass(kw_only=True, slots=True)
    class Config(KDAKernel.Config):
        pass

    def __init__(self, config: Config):
        require_device("Ascend950", feature="fla-npu KDA")
        import_module("fla_npu")
        # KDAKernel.__init__ requires attn_gym chunk_kda, replaced on NPU.
        Module.__init__(self)
        self.lower_bound = config.lower_bound

    def forward(
        self,
        q_1THK: torch.Tensor,
        k_1THK: torch.Tensor,
        v_1THV: torch.Tensor,
        raw_gate_1THK: torch.Tensor,
        raw_beta_1TH: torch.Tensor,
        A_log_H: torch.Tensor,
        dt_bias_HK: torch.Tensor,
        *,
        cu_seqlens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run KDA with the gate, Q/K normalization, and beta sigmoid fused."""
        output_1THV, _ = chunk_kda(
            q_1THK,
            k_1THK,
            v_1THV,
            raw_gate_1THK,
            raw_beta_1TH,
            A_log=A_log_H,
            dt_bias=dt_bias_HK.reshape(-1),
            use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=True,
            use_beta_sigmoid_in_kernel=True,
            safe_gate=self.lower_bound is not None,
            lower_bound=self.lower_bound,
            cu_seqlens=cu_seqlens,
        )
        return output_1THV

    def prepare_inputs(
        self,
        q_1THK: torch.Tensor,
        k_1THK: torch.Tensor,
        raw_gate_1THK: torch.Tensor,
        raw_beta_1TH: torch.Tensor,
        A_log_H: torch.Tensor,
        dt_bias_HK: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Eager preprocessing shared by local and CP KDA cores.

        ``lower_bound * sigmoid(exp(A_log) * (raw_gate + dt_bias))`` in FP32 is
        the bounded gate transform; the Q/K L2 norm is the standard per-head
        normalization. The local kernel path folds both in itself; this
        composite stays for the context-parallel core.
        """
        gate_1THK = self.lower_bound * torch.sigmoid(
            torch.exp(A_log_H.float()).unsqueeze(-1).unsqueeze(0)
            * (raw_gate_1THK.float() + dt_bias_HK.float())
        )
        return (
            _l2norm(q_1THK),
            _l2norm(k_1THK),
            gate_1THK,
            raw_beta_1TH.float().sigmoid(),
        )


class AscendInnerKDA(InnerKDA):
    """``InnerKDA`` with the Ascend short convolution."""

    head_dim: int
    kernel: torch.nn.Module
    kda_core = InnerKDA.kda_core

    @dataclass(kw_only=True, slots=True)
    class Config(InnerKDA.Config):
        concat_qkv: bool = True
        fused_conv_silu_grad: bool = False
        graph_capture: bool = False

        def build_attention_metadata(self, positions, **kwargs):
            metadata = InnerKDA.Config.build_attention_metadata(
                self, positions, **kwargs
            )
            # GraphTrainer shares the device-to-host copy inside the graph.
            # Ulysses borrows this method without the graph_capture option.
            if getattr(self, "graph_capture", False):
                return metadata

            varlen = metadata.varlen
            assert varlen is not None
            # Copy rank-local boundaries once. The model annotates the host offsets.
            with spmd.no_typecheck():
                offsets = varlen.cu_seq_q.cpu()
            return replace(
                metadata, varlen=varlen._replace(cu_seq_q=offsets, cu_seq_k=offsets)
            )

    def __init__(self, config: Config):
        require_device("Ascend950", feature="fla-npu KDA convolution")
        # InnerKDA.__init__ requires attn_gym causal_conv1d, replaced on NPU.
        Module.__init__(self)
        self.head_dim = config.head_dim
        self.concat_qkv = config.concat_qkv
        self.fused_conv_silu_grad = config.fused_conv_silu_grad
        self._causal_conv1d = get_causal_conv1d(graph_capture=config.graph_capture)
        self.kernel = config.kernel.build()

    def forward(
        self,
        query_TC: torch.Tensor,
        key_TC: torch.Tensor,
        value_TC: torch.Tensor,
        raw_gate_THK: torch.Tensor,
        raw_beta_TH: torch.Tensor,
        conv_q_weight_C1W: torch.Tensor,
        conv_k_weight_C1W: torch.Tensor,
        conv_v_weight_C1W: torch.Tensor,
        A_log_H: torch.Tensor,
        dt_bias_HK: torch.Tensor,
        *,
        attention_metadata: LinearAttentionMetadata | None,
    ) -> torch.Tensor:
        if (
            attention_metadata is not None
            and type(attention_metadata) is not LinearAttentionMetadata
        ):
            raise NotImplementedError(
                "fla-npu KDA does not support context-parallel attention metadata"
            )
        return super().forward(
            query_TC,
            key_TC,
            value_TC,
            raw_gate_THK,
            raw_beta_TH,
            conv_q_weight_C1W,
            conv_k_weight_C1W,
            conv_v_weight_C1W,
            A_log_H,
            dt_bias_HK,
            attention_metadata=attention_metadata,
        )

    def short_convolution(
        self, qkv_1TC, conv_weight_C1W, initial_state=None, *, cu_seqlens, routing
    ):
        if initial_state is not None or routing is not None:
            raise NotImplementedError(
                "fla-npu KDA convolution does not support cached state "
                "or context parallelism"
            )
        return self._causal_conv1d(
            qkv_1TC.squeeze(0),
            conv_weight_C1W,
            cu_seqlens,
            fused_silu_grad=self.fused_conv_silu_grad,
        ).unsqueeze(0)

    def run_stages(
        self,
        query_TC,
        key_TC,
        value_TC,
        raw_gate_THK,
        raw_beta_TH,
        conv_q_weight_C1W,
        conv_k_weight_C1W,
        conv_v_weight_C1W,
        A_log_H,
        dt_bias_HK,
        *,
        cu_seqlens,
        routing,
    ):
        if self.concat_qkv:
            return InnerKDA.run_stages(
                self,
                query_TC,
                key_TC,
                value_TC,
                raw_gate_THK,
                raw_beta_TH,
                conv_q_weight_C1W,
                conv_k_weight_C1W,
                conv_v_weight_C1W,
                A_log_H,
                dt_bias_HK,
                cu_seqlens=cu_seqlens,
                routing=routing,
            )
        q_1THK, k_1THK, v_1THV = (
            self.short_convolution(
                x_TC.unsqueeze(0), weight_C1W, cu_seqlens=cu_seqlens, routing=routing
            ).unflatten(-1, (-1, self.head_dim))
            for x_TC, weight_C1W in zip(
                (query_TC, key_TC, value_TC),
                (conv_q_weight_C1W, conv_k_weight_C1W, conv_v_weight_C1W),
                strict=True,
            )
        )
        return self.kda_core(
            q_1THK,
            k_1THK,
            v_1THV,
            raw_gate_THK.unsqueeze(0),
            raw_beta_TH.unsqueeze(0),
            A_log_H,
            dt_bias_HK,
            cu_seqlens=cu_seqlens,
            routing=routing,
        ).squeeze(0)


@override(
    target=InnerKDA.Config,
    exact=True,
    description="KDA on Ascend: fla-npu causal convolution + AscendC chunk KDA",
)
def npu_kda(
    cfg: InnerKDA.Config,
    *,
    concat_qkv: bool = True,
    fused_conv_silu_grad: bool = False,
    graph_capture: bool = False,
) -> AscendInnerKDA.Config:
    """Select the short convolution layout for local KDA. CP has its own override.

    ``InnerKDA.Config`` owns ``kernel: KDAKernel.Config``, and torchtitan rejects
    an override that claims a node whose ancestor another override already claims
    (nested overrides are order-dependent). So the nested kernel config is derived
    here rather than by a second ``@override``.
    """
    return derive(
        cfg,
        AscendInnerKDA.Config,
        concat_qkv=concat_qkv,
        fused_conv_silu_grad=fused_conv_silu_grad,
        graph_capture=graph_capture,
        kernel=derive(cfg.kernel, AscendKDAKernel.Config),
    )
