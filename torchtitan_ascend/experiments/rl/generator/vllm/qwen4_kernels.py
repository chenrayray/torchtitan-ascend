# SPDX-License-Identifier: BSD-3-Clause
"""Qwen4 TP4 kernels for the dedicated vLLM-Ascend generator."""

import torch

from torchtitan_ascend.experiments.rl.qwen4_native.consistent_qsa import (
    project_qkv_gate,
)


class _RecurrentPrefill:
    # Only the prefill branch of the A5 BF16 path calls these two functions.
    # Keep raw gates until the recurrent kernel, matching decode's rounding.
    @staticmethod
    def fused_gdn_gating(a_log, a, b, dt_bias):
        return (a, a_log, dt_bias), b.unsqueeze(0)

    @staticmethod
    def fla_gdn_prefill(
        *, q, k, v, g, beta, initial_state, scale, prebuilt_meta, fused_fwd
    ):
        from fla_npu.ops.ascendc import recurrent_gated_delta_rule

        a, a_log, dt_bias = g
        starts = torch.tensor(
            prebuilt_meta.cu_seqlens_host, device=q.device, dtype=torch.int32
        )
        # vLLM gathers one state per request and scatters the returned states.
        # The recurrent operator reserves state slot zero and takes per-token IDs.
        scratch = torch.cat((torch.zeros_like(initial_state[:1]), initial_state))
        lengths = torch.cat((starts[:1], starts.diff()))
        indices = torch.repeat_interleave(
            torch.arange(1, len(starts), device=q.device, dtype=torch.int32),
            lengths[1:].long(),
            output_size=q.size(1),
        )
        out = recurrent_gated_delta_rule(
            *(x.squeeze(0).contiguous() for x in (q, k, v)),
            scratch,
            g=a.contiguous(),
            beta=beta.squeeze(0).contiguous(),
            scale=scale,
            actual_seq_lengths=lengths,
            ssm_state_indices=indices,
            use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=True,
            use_beta_sigmoid_in_kernel=True,
            A_log=a_log,
            dt_bias=dt_bias.float(),
        )
        return out.unsqueeze(0), scratch[1:]


def _project_qkv_gate(layer, qkv, positions):
    return project_qkv_gate(
        qkv.contiguous(),
        layer.q_norm.weight,
        layer.k_norm.weight,
        layer.rotary_emb.cos_sin_cache.bfloat16(),
        positions.reshape(-1, qkv.size(0))[0].int().contiguous(),
        layer.q_norm.variance_epsilon,
    )


def apply_rollout_kernels():
    """Install once per generator process after vLLM has selected its device."""
    from vllm_ascend.attention import gdn

    if not gdn._supports_fused_recurrent_gdn() or gdn._get_fla_gdn_prefill_op() is None:
        raise RuntimeError(
            "Qwen4 requires Ascend 950 fused recurrent GDN and FLA prefill"
        )

    from torchtitan_ascend._setup import setup_qwen4_rollout
    from torchtitan_ascend.experiments.rl.qwen4_native.sparse import qsa_gbsa_attention

    setup_qwen4_rollout(
        prefill=_RecurrentPrefill,
        projection=_project_qkv_gate,
        attention=qsa_gbsa_attention,
    )
