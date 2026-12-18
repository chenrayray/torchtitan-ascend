# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# TorchTitan portions retain BSD-3-Clause (see LICENSE).

"""HuggingFace to native Hy4 state-dict conversion, including grouped experts."""

from collections.abc import Callable
from typing import Any, TYPE_CHECKING

from torchtitan.models.base.state_dict_adapter import StateDictAdapter

if TYPE_CHECKING:
    from .model import Hy4Model


_SIMPLE_LAYER_MAP = {
    "self_attn.q_a_proj.weight": "attention.wq_a.weight",
    "self_attn.q_a_layernorm.weight": "attention.q_norm.weight",
    "self_attn.q_b_proj.weight": "attention.wq_b.weight",
    "self_attn.kv_a_proj_with_mqa.weight": "attention.wkv_a.weight",
    "self_attn.kv_a_layernorm.weight": "attention.kv_norm.weight",
    "self_attn.kv_b_proj.weight": "attention.inner_attention.wkv_b.weight",
    "self_attn.o_proj.weight": "attention.wo.weight",
    "input_layernorm.weight": "attention_norm.weight",
    "post_attention_layernorm.weight": "ffn_norm.weight",
    "mlp.gate.weight": "feed_forward.router.gate.weight",
    "mlp.gate.e_score_correction_bias": "feed_forward.expert_bias_E",
    "mlp.gate_proj.weight": "feed_forward.w1.weight",
    "mlp.up_proj.weight": "feed_forward.w3.weight",
    "mlp.down_proj.weight": "feed_forward.w2.weight",
    "mlp.shared_experts.gate_proj.weight": "feed_forward.shared_experts.w1.weight",
    "mlp.shared_experts.up_proj.weight": "feed_forward.shared_experts.w3.weight",
    "mlp.shared_experts.down_proj.weight": "feed_forward.shared_experts.w2.weight",
}
_TO_HF_LAYER_MAP = {native: hf for hf, native in _SIMPLE_LAYER_MAP.items()}


def _is_packed_ffn_key(key: str) -> bool:
    return key.endswith(
        (
            ".feed_forward.routed_experts.w13.weight",
            ".feed_forward.routed_experts.w2.weight",
        )
    )


def _is_hf_ffn_key(key: str) -> bool:
    return key.endswith(
        (
            ".mlp.experts.gate_up_proj",
            ".mlp.experts.down_proj",
        )
    )


class Hy4StateDictAdapter(StateDictAdapter):
    """Convert projection names and fused FFN layouts without value changes.

    Dense and shared-expert ``w13`` stacks go through the base-class
    fused-linear helpers; the routed experts keep Hy4's fused HF layout
    (``experts.gate_up_proj`` as the zero-copy ``[E, 2, F, D]`` view of the
    native ``w13`` weight).
    """

    model_config: "Hy4Model.Config"

    if TYPE_CHECKING:
        # Inherited from TorchTitan's StateDictAdapter; redeclared because
        # Pyrefly resolves the base class as Any in the isolated lint env.
        _native_fused_linears_to_hf: Callable[..., dict[str, Any]]
        _native_fused_linears_from_hf: Callable[..., dict[str, Any]]

    @staticmethod
    def _from_hf_generic(key: str) -> str:
        if key == "model.embed_tokens.weight":
            return "tok_embeddings.weight"
        if key == "model.norm.weight":
            return "norm.weight"
        if key.startswith("model.hc_head."):
            return key[len("model.") :]
        if key == "lm_head.weight":
            return key
        if not key.startswith("model.layers."):
            raise ValueError(f"Unsupported HuggingFace Hy4 key: {key}")
        remainder = key[len("model.layers.") :]
        layer_id, suffix = remainder.split(".", 1)
        suffix = _SIMPLE_LAYER_MAP.get(suffix, suffix)
        suffix = suffix.replace("self_attn.", "attention.", 1)
        suffix = suffix.replace("mlp.", "feed_forward.", 1)
        return f"layers.{layer_id}.{suffix}"

    @staticmethod
    def _to_hf_generic(key: str) -> str:
        if key == "tok_embeddings.weight":
            return "model.embed_tokens.weight"
        if key == "norm.weight":
            return "model.norm.weight"
        if key.startswith("hc_head."):
            return f"model.{key}"
        if key == "lm_head.weight":
            return key
        if not key.startswith("layers."):
            raise ValueError(f"Unsupported native Hy4 key: {key}")
        remainder = key[len("layers.") :]
        layer_id, suffix = remainder.split(".", 1)
        suffix = _TO_HF_LAYER_MAP.get(suffix, suffix)
        suffix = suffix.replace("attention.", "self_attn.", 1)
        suffix = suffix.replace("feed_forward.", "mlp.", 1)
        return f"model.layers.{layer_id}.{suffix}"

    def from_hf(
        self, hf_state_dict: dict[str, Any], *, is_quantized_layout: bool = False
    ) -> dict[str, Any]:
        if is_quantized_layout:
            raise NotImplementedError("Quantized Hy4 checkpoints are not supported")
        normalized_hf = {}
        for key, value in hf_state_dict.items():
            if key != "lm_head.weight" and not key.startswith("model."):
                key = f"model.{key}"
            normalized_hf[key] = value
        hf_state_dict = normalized_hf

        native = {}
        for key, value in hf_state_dict.items():
            if _is_hf_ffn_key(key):
                continue
            native[self._from_hf_generic(key)] = value
        native = self._native_fused_linears_from_hf(native)

        for layer_id, layer in enumerate(self.model_config.layers):
            if hasattr(layer.feed_forward, "pre_expert_proj"):
                hf_prefix = f"model.layers.{layer_id}.mlp"
                native_prefix = f"layers.{layer_id}.feed_forward"
                gate_up = hf_state_dict[f"{hf_prefix}.experts.gate_up_proj"]
                native[f"{native_prefix}.routed_experts.w13.weight"] = gate_up.view(
                    gate_up.shape[0], 2, -1, gate_up.shape[-1]
                )
                native[f"{native_prefix}.routed_experts.w2.weight"] = hf_state_dict[
                    f"{hf_prefix}.experts.down_proj"
                ]
        return native

    def to_hf(
        self, state_dict: dict[str, Any], *, to_quantized_layout: bool = False
    ) -> dict[str, Any]:
        if to_quantized_layout:
            raise NotImplementedError("Quantized Hy4 checkpoints are not supported")
        state_dict = self._native_fused_linears_to_hf(state_dict)
        hf = {}
        for key, value in state_dict.items():
            if _is_packed_ffn_key(key):
                continue
            hf[self._to_hf_generic(key)] = value

        for layer_id, layer in enumerate(self.model_config.layers):
            if hasattr(layer.feed_forward, "pre_expert_proj"):
                native_prefix = f"layers.{layer_id}.feed_forward"
                hf_prefix = f"model.layers.{layer_id}.mlp"
                grouped = state_dict[f"{native_prefix}.routed_experts.w13.weight"]
                hf[f"{hf_prefix}.experts.gate_up_proj"] = grouped.flatten(1, 2)
                hf[f"{hf_prefix}.experts.down_proj"] = state_dict[
                    f"{native_prefix}.routed_experts.w2.weight"
                ]
        return hf


__all__ = ["Hy4StateDictAdapter"]
