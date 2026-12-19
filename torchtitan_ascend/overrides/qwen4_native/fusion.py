# SPDX-License-Identifier: BSD-3-Clause
"""Qwen4 pretraining on Ascend 950. T: tokens, D: hidden size, V: vocabulary."""
from dataclasses import dataclass

import torch
from torchtitan.components.loss import (
    ChunkedLossWrapper,
    CrossEntropyLoss,
    IGNORE_INDEX,
)
from torchtitan.config import derive, override
from torchtitan.models.base.module import Module
from torchtitan.models.common.attention.gdn import GDN
from torchtitan.models.common.linear import Linear

from torchtitan_ascend.device import require_device
from torchtitan_ascend.models.qwen3_8_flash_next.attention import QSAAttention
from torchtitan_ascend.models.qwen4_native import Qwen38FlashNextModel
from torchtitan_ascend.overrides.common.attention.gdn import (
    AscendFusedQKVGDN,
    npu_gated_delta_net,
)

from .layers import TritonGatedRMSNorm
from .qsa import validate_documents


class AscendQwen4Model(Qwen38FlashNextModel):
    """Share one rotary lookup across the QSA attention and indexer layers."""

    @dataclass(kw_only=True, slots=True)
    class Config(Qwen38FlashNextModel.Config):
        def __post_init__(self):
            Qwen38FlashNextModel.Config.__post_init__(self)
            if not all(
                isinstance(layer.attention, (GDN.Config, QSAAttention.Config))
                for layer in self.layers
            ):
                raise ValueError("Only Qwen4 GDN and QSA layers are supported")

    def __init__(self, config: Config):
        require_device("Ascend950", feature="Qwen4 multimodal training")
        super().__init__(config)
        layers = [
            (name, layer.attention)
            for name, layer in self.layers.items()
            if isinstance(layer.attention, QSAAttention)
        ]
        if not layers:
            raise ValueError("Expected Qwen4 QSA layers")
        self._rope_layer = layers[0][0]
        reference = layers[0][1].rope.config
        if any(
            rope.config != reference
            for _, attn in layers
            for rope in (attn.rope, attn.indexer.rope)
        ):
            raise ValueError("Shared rotary input requires identical QSA RoPE configs")

    def preprocess_inputs(self, input_dict, **kwargs):
        validate_documents(
            input_dict["positions"],
            seq_len=self.config.max_context_length,
            padding_mask=input_dict.get("padding_mask"),
        )
        return super().preprocess_inputs(input_dict, **kwargs)

    def _forward_streams(self, x_TC, positions, attention_metadata, **kwargs):
        if positions is None:
            raise ValueError("QSA requires explicit rotary positions")
        if positions.shape == (x_TC.size(0), 3):
            rope = self.layers[self._rope_layer].attention.rope
            positions = rope._compute_mrope_cache(positions)
        elif positions.shape != (x_TC.size(0),):
            raise ValueError("Expected text [T] or multimodal [T, 3] position IDs")
        return super()._forward_streams(x_TC, positions, attention_metadata, **kwargs)


@override(target=GDN.Config, exact=True, description="Qwen4 fused QKV GDN")
def npu_qwen4_gdn(cfg: GDN.Config, *, seq_len: int, turbo_gdn: bool = False):
    return derive(
        cfg,
        AscendFusedQKVGDN.Config,
        seq_len=seq_len,
        inner_attention=npu_gated_delta_net(cfg.inner_attention, turbo_gdn=turbo_gdn),
        norm=derive(cfg.norm, TritonGatedRMSNorm.Config),
    )


class _CCEHead(Module):
    """Expose the two CCE inputs through the chunk wrapper's FSDP hooks."""

    @dataclass(kw_only=True, slots=True)
    class Config(Linear.Config):
        pass

    def __init__(self, config: Config):
        super().__init__()
        self.weight = torch.nn.Parameter(
            torch.empty(config.out_features, config.in_features)
        )

    def forward(self, input):
        return input.view_as(input), self.weight.view_as(self.weight)


class AscendChunkCrossEntropy(CrossEntropyLoss):
    @dataclass(kw_only=True, slots=True)
    class Config(CrossEntropyLoss.Config):
        vt: int = 8192
        store_logits: bool = True

    def __init__(self, config: Config):
        super().__init__(config)
        self.vt = config.vt
        self.store_logits = config.store_logits

    def __call__(self, pred, labels, global_loss_token_counts=None, **kwargs):
        if not isinstance(pred, tuple):
            raise ValueError("Qwen4 CCE requires hidden states and head weight")
        from fsdp_turbo.memory.chunk_loss.chunkloss_cce_fused import (
            chunk_loss_cce_fused,
        )

        hidden_TD, weight_VD = pred
        if hidden_TD.dtype != torch.bfloat16 or weight_VD.dtype != torch.bfloat16:
            raise TypeError("Qwen4 CCE requires BF16 activations and weights")
        loss = chunk_loss_cce_fused(
            hidden_TD,
            weight_VD,
            labels,
            vt=self.vt,
            ignore_index=IGNORE_INDEX,
            store_logits=self.store_logits,
        )
        if global_loss_token_counts is not None:
            loss = loss / global_loss_token_counts
        return loss, {}


def chunked_cross_entropy(model, loss):
    """Pair the CCE head and loss so neither is a standalone Linear override."""
    if (
        type(loss) is not ChunkedLossWrapper.Config
        or type(loss.loss_fn) is not CrossEntropyLoss.Config
        or type(model.lm_head) is not Linear.Config
        or model.lm_head.bias
        or model.lm_head.num_linears != 1
        or model.enable_weight_tying
    ):
        raise ValueError(
            "CCE requires the native chunked CE and untied bias-free LM head"
        )
    return derive(model.lm_head, _CCEHead.Config), derive(
        loss,
        ChunkedLossWrapper.Config,
        loss_fn=derive(loss.loss_fn, AscendChunkCrossEntropy.Config),
    )
