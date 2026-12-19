# SPDX-License-Identifier: BSD-3-Clause
"""Run TorchTitan KDA with vLLM-Ascend's convolution and recurrent cache."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from fla_npu.ops.ascendc import causal_conv1d_fn, causal_conv1d_update
from torchtitan.models.common.attention.kda import KDA
from torchtitan.rl.generator.vllm.kda import VLLMInnerKDA
from vllm.forward_context import get_forward_context
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
from vllm_ascend.ops.gdn_attn_builder import AscendGDNHostMetadataBackend
from vllm_ascend.ops.kda import run_chunk_kda, run_recurrent_kda

if TYPE_CHECKING:
    from torch import Tensor


def make_paged_kda_config(attn, *, layer_index):
    if not isinstance(attn, KDA.Config):
        raise TypeError(
            f"Unsupported linear rollout attention: {type(attn).__qualname__}"
        )
    return AscendPagedKDA.Config(
        num_heads=attn.n_heads,
        head_dim=attn.head_dim,
        conv_kernel_size=attn.conv_kernel_size,
        lower_bound=attn.inner_attention.kernel.lower_bound,
        layer_index=layer_index,
    )


def _cache_slots(block_table):
    return block_table.reshape(block_table.shape[0], -1)[:, 0].contiguous()


class AscendPagedKDA(VLLMInnerKDA):
    """Keep upstream KDA projections and state specs, and execute Ascend kernels."""

    kv_cache: tuple[Tensor, Tensor]
    local_num_heads: int
    head_dim: int
    lower_bound: float

    @dataclass(kw_only=True, slots=True)
    class Config(VLLMInnerKDA.Config):
        if TYPE_CHECKING:
            num_heads: int
            head_dim: int
            conv_kernel_size: int = 4
            lower_bound: float = -5.0
            layer_index: int = 0

    def get_attn_backend(self):
        return AscendGDNHostMetadataBackend

    def _forward(
        self,
        mixed_qkv_TC,
        raw_gate_THK,
        raw_beta_TH,
        conv_weight_CW,
        A_log_H,
        dt_bias_HK,
        output_THK,
    ):
        # T = tokens, C = channels, H = heads, K = head width, W = conv width.
        layers = get_forward_context().attn_metadata
        if layers is None:
            return
        metadata = layers[self.prefix]
        tokens = metadata.num_actual_tokens
        if not tokens:
            return
        conv_state, recurrent_state = self.kv_cache
        projected_TC = mixed_qkv_TC[:tokens]
        conv_weight_WC = conv_weight_CW.T.contiguous()
        prefill = metadata.non_spec_prefill_metadata
        if metadata.num_prefills:
            conv = prefill.causal_conv1d
            projected_TC = causal_conv1d_fn(
                projected_TC,
                conv_weight_WC,
                None,
                conv_states=conv_state,
                query_start_loc=conv.query_start_loc,
                cache_indices=_cache_slots(conv.cache_indices),
                has_initial_state=conv.initial_state_mode,
                activation="silu",
                pad_slot_id=PAD_SLOT_ID,
                null_block_id=0,
            )
        else:
            decode = metadata.non_spec_decode_metadata.causal_conv1d
            projected_TC = causal_conv1d_update(
                projected_TC,
                conv_state,
                conv_weight_WC,
                bias=None,
                activation="silu",
                conv_state_indices=_cache_slots(decode.cache_indices),
                query_start_loc=decode.query_start_loc,
                max_query_len=1,
                null_block_id=0,
                out=projected_TC.new_empty(projected_TC.shape),
            )
        q_1THK, k_1THK, v_1THK = (
            part.reshape(1, tokens, self.local_num_heads, self.head_dim)
            for part in projected_TC.chunk(3, dim=-1)
        )
        gate_1THK = raw_gate_THK[:tokens].unsqueeze(0)
        beta_1TH = raw_beta_TH[:tokens].float().sigmoid().unsqueeze(0)
        # FLA expects FP32 gate parameters and a flat per-channel bias.
        A_log_H = A_log_H.float()
        dt_bias_C = dt_bias_HK.flatten().float()
        decode_tokens = metadata.num_decode_tokens
        if decode_tokens:
            output_THK[:decode_tokens].copy_(
                run_recurrent_kda(
                    q_1THK[:, :decode_tokens],
                    k_1THK[:, :decode_tokens],
                    v_1THK[:, :decode_tokens],
                    gate_1THK[:, :decode_tokens],
                    beta_1TH[:, :decode_tokens],
                    recurrent_state,
                    metadata.non_spec_query_start_loc[: metadata.num_decodes + 1],
                    metadata.non_spec_state_indices_tensor[: metadata.num_decodes],
                    A_log_H,
                    dt_bias_C,
                    lower_bound=self.lower_bound,
                )[0]
            )
        if metadata.num_prefills:
            chunk = prefill.chunk
            state_indices = metadata.prefill_state_indices
            has_initial_state = metadata.prefill_has_initial_state
            if chunk.keep_meta is not None:
                state_indices = state_indices[chunk.keep_meta]
                has_initial_state = has_initial_state[chunk.keep_meta]
            state_indices = state_indices.long()
            # A newly allocated block may still contain another request's state.
            initial = recurrent_state.index_select(0, state_indices)
            initial.masked_fill_(~has_initial_state.reshape(-1, 1, 1, 1), 0)
            out_1THK, final = run_chunk_kda(
                q_1THK[:, decode_tokens:],
                k_1THK[:, decode_tokens:],
                v_1THK[:, decode_tokens:],
                gate_1THK[:, decode_tokens:],
                beta_1TH[:, decode_tokens:],
                initial,
                (
                    chunk.cu_seqlens_host
                    if chunk.cu_seqlens_kern is None
                    else chunk.cu_seqlens_kern
                ),
                chunk.chunk_indices_chunk64_host,
                A_log_H,
                dt_bias_C,
                lower_bound=self.lower_bound,
            )
            recurrent_state.index_copy_(
                0, state_indices, final.to(recurrent_state.dtype)
            )
            output_THK[decode_tokens:tokens].copy_(out_1THK[0])
