# SPDX-License-Identifier: BSD-3-Clause
"""Eager Qwen4 TP4 adapters for dedicated vLLM-Ascend generator processes."""

import sys
from contextlib import contextmanager
from functools import cache
from unittest import mock

import torch

from torchtitan_ascend.patches import patch


@contextmanager
def skip_context_proxies(dispatcher):
    # _rebind_impls calls vars() on every module global looking for kernel
    # owners. Looking up __dict__ on an unbound LocalProxy raises RuntimeError.
    # Scope the override to the dispatcher's globals during registration.
    def instance_vars(obj):
        proxy = getattr(sys.modules.get("werkzeug.local"), "LocalProxy", None)
        if proxy is not None and issubclass(type(obj), proxy):
            raise TypeError("Context proxies do not own kernels")
        return vars(obj)

    with mock.patch.object(dispatcher, "vars", instance_vars, create=True):
        yield


def _residual_mix(mix):
    def bounded_mix(layer, hidden_states):
        if len(hidden_states) <= 128:
            return mix(layer, hidden_states)
        pieces = [mix(layer, part) for part in hidden_states.split(128)]
        mixed = torch.cat([part[1] for part in pieces])
        gate = torch.cat([part[2] for part in pieces]) if layer.use_combine else None
        return hidden_states, mixed, gate

    return bounded_mix


def _qsa_metadata(build):
    def packed_metadata(
        builder, common_prefix_len, common_attn_metadata, *args, **kwargs
    ):
        # CANN 9.3 UnionSparseGen does not handle four-token groups. Use the
        # builder's packed BF16 path, retaining the actual query boundaries.
        phases = common_attn_metadata.is_prefilling
        if phases is not None and phases.any().item():
            common_attn_metadata = common_attn_metadata.replace(
                is_prefilling=torch.zeros_like(phases)
            )
        return build(builder, common_prefix_len, common_attn_metadata, *args, **kwargs)

    return packed_metadata


@cache
def rollout_patches(*, prefill, projection, attention):
    """Register only after the generator has validated its runtime and kernels."""
    return (
        patch(target="vllm_ascend.attention.gdn:DeviceOperator", kind="replace")(
            lambda original: prefill
        ),
        patch(
            target="vllm_ascend.models.qwen4_exp.hc_fused:AscendTextGatedResidual.mix"
        )(_residual_mix),
        patch(target="vllm_ascend.models.qwen4_exp.qsa:AscendQSAMetadataBuilder.build")(
            _qsa_metadata
        ),
        patch(
            target="vllm_ascend.models.qwen4_exp.qsa:AscendQwen4ExpQSAAttention._project_qkv_gate",
            kind="replace",
        )(lambda original: projection),
        patch(
            target="vllm_ascend.models.qwen4_exp.qsa:qsa_gbsa_attention", kind="replace"
        )(lambda original: attention),
    )
