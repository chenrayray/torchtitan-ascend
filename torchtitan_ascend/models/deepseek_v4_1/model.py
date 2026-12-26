# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This code is based on the DeepSeekV4 implementations from the DeepSeek AI team.
# https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro
#
# Modification points:
# 1. Implement V4.1 block and model forward with cross-layer CSA2 state;
# 2. Remove HcHead and MTP, and disable unsupported PP/CP paths;
# 3. Route attention metadata, aux-loss denominators and model FLOPs.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""DeepSeek V4.1 packed decoder with an optional image encoder.

Both the transformer block and the model inherit upstream V4
(``torchtitan.models.deepseek_v4.model``). The block reuses V4's submodule
structure (HC pre/post mixing around attention and the MoE feed-forward)
and overrides ``forward`` for V4.1's single-pass mHC and the cross-layer
sparse-indexer state. The model reuses V4's skeleton (optimizer hooks, the
FSDP application, TP/CP validation, document metadata construction and the
decoder config fields) and overrides the pieces V4.1 does not share: no
HcHead merge, no MTP stack.

The whole stream is packed ``[T, *]``: tokens/positions/padding are
``[T]``, the mHC stream is ``[T, hc, D]`` and the attention core is the
packed ``[T, H, Dk]`` stream. Document offsets come from upstream
``VarlenAttentionMetadata`` (``cu_seq_q``); compressed consumers derive their
per-ratio pool offsets with ``compressed_cu_seqlens(cu_q, ratio)``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import cast, TYPE_CHECKING

import spmd_types as spmd
import torch
import torch_remat as remat
from torch import nn
from torchtitan.config import TrainingConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.parallelism_context import ParallelismContext
from torchtitan.models.base.module import ModuleList
from torchtitan.models.common.attention import (
    AttentionMetadataMap,
    VarlenAttentionMetadata,
)
from torchtitan.models.common.decoder import Decoder
from torchtitan.models.common.multimodal import MultimodalModel
from torchtitan.models.deepseek_v4.mhc import HcHead
from torchtitan.models.deepseek_v4.model import (
    DeepSeekV4Model,
    DeepSeekV4TransformerBlock,
)

from .engram import EngramLayer, NgramHashState
from .indexer import (  # noqa: F401  (re-exported for flavors)
    IndexerFeatures,
    IndexerMode,
)
from .mhc import HcPost, HcPre
from .state_dict_adapter import DeepSeekV41StateDictAdapter
from .vision import ImageBatch, VisionEmbeddings

if TYPE_CHECKING:
    from torchtitan.models.common.moe import MoE

    from .attention import Attention
    from .indexer import HierarchicalIndexer


def compression_alignment(compress_ratios: tuple[int, ...]) -> int:
    """The ``A`` a packed document length must be a multiple of, ``1`` when none."""
    alignment = 1
    for ratio in compress_ratios:
        if ratio > 0:
            alignment = math.lcm(alignment, ratio)
    return alignment


if TYPE_CHECKING:
    from torchtitan.models.base.module import Module, ModuleDict
    from torchtitan.models.common import Embedding, Linear, RMSNorm


class DeepSeekV41TransformerBlock(DeepSeekV4TransformerBlock):
    """V4.1 block: inherits V4's Config/__init__, overrides forward.

    V4.1 threads the mHC pre-mixing coefficients and the sparse-indexer
    state (compressed KV, index keys, top-k selection, candidate pool)
    across layers, so forward takes and returns them explicitly.

    Blocks at ``engram_layer_ids`` (1 and 14 in the released model) own an
    ``EngramLayer`` -- the conditional n-gram memory -- which runs at the
    very start of the block, on the hc residual streams, before the mHC
    attention sublayer (upstream ``Transformer.forward`` call order). The
    residual add lives inside the engram layer.
    """

    hc_attn_pre: HcPre
    hc_ffn_pre: HcPre
    hc_post: HcPost
    attention: Attention
    attention_norm: RMSNorm
    ffn_norm: RMSNorm
    feed_forward: MoE
    engram: EngramLayer | None

    @dataclass(kw_only=True, slots=True)
    class Config(DeepSeekV4TransformerBlock.Config):
        attention: "Attention.Config"
        feed_forward: "MoE.Config"
        hc_attn_pre: HcPre.Config
        hc_ffn_pre: HcPre.Config
        hc_post: HcPost.Config
        engram: "EngramLayer.Config | None" = None

        if TYPE_CHECKING:
            # Inherited from TorchTitan; keep runtime dataclass fields unchanged.
            attention_norm: Module.Config
            ffn_norm: Module.Config

    def __init__(self, config: Config):
        DeepSeekV4TransformerBlock.__init__(self, config)
        self.engram = None if config.engram is None else config.engram.build()

    def forward(
        self,
        x: torch.Tensor,
        attention_metadata: VarlenAttentionMetadata | None,
        positions: torch.Tensor | None = None,
        cmp_k: torch.Tensor | None = None,
        idx_k: torch.Tensor | None = None,
        topk_indices: torch.Tensor | None = None,
        topk_scores: torch.Tensor | None = None,
        indexer_query: torch.Tensor | None = None,
        indexer_weights: torch.Tensor | None = None,
        candidates: torch.Tensor | None = None,
        *,
        pre_mix: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
        aux_loss_denominator: torch.Tensor | None = None,
        engram_hashes: torch.Tensor | None = None,
        engram_token_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ...]:
        """Return the hidden stream, pre-mix and available CSA2 state in input order."""
        if self.engram is not None:
            if engram_hashes is None:
                raise ValueError(
                    f"layer {self.engram.layer_id} owns an engram layer but the "
                    "model passed no engram_hashes; the model-level "
                    "NgramHashState must be built (engram_tokenizer_path)"
                )
            # the Module __call__ surface is opaque to the type checker
            x = cast(nn.Module, self.engram)(
                x,
                engram_hashes[:, self.engram.layer_hash_index, :],
                engram_token_mask,
            )
        residual = x
        x, attn_pre, post, comb = self.hc_attn_pre(x, pre_mix)
        # Rebuild the fused KL inputs from the flat checkpoint boundary.
        # The indexer's key is the same tensor as the shared index keys.
        indexer_features = None
        if indexer_query is not None:
            assert idx_k is not None and indexer_weights is not None
            indexer_features = IndexerFeatures(indexer_query, idx_k, indexer_weights)
        (
            x,
            cmp_k,
            idx_k,
            topk_indices,
            topk_scores,
            candidates,
            indexer_features,
        ) = self.attention(
            self.attention_norm(x),
            attention_metadata,
            positions,
            aux_loss_denominator=aux_loss_denominator,
            padding_mask=padding_mask,
            cmp_k=cmp_k,
            idx_k=idx_k,
            topk_indices=topk_indices,
            topk_scores=topk_scores,
            candidates=candidates,
            indexer_features=indexer_features,
        )
        remat.recompute_needs_tensor(x)
        x = self.hc_post(x, residual, post, comb)

        residual = x
        x, ffn_pre, post, comb = self.hc_ffn_pre(x, attn_pre)
        x = self.feed_forward(
            self.ffn_norm(x),
            padding_mask_T=padding_mask,
            aux_loss_denominator=aux_loss_denominator,
        )
        remat.recompute_needs_tensor(x)
        x = self.hc_post(x, residual, post, comb)
        # torch_remat requires a flat tensor tuple. The first KV source also
        # produces index keys and top-k. The candidate pool may appear later.
        if cmp_k is None:
            return x, ffn_pre
        assert (
            idx_k is not None
            and topk_indices is not None
            and topk_scores is not None
            and indexer_features is not None
        )
        outputs = (
            x,
            ffn_pre,
            cmp_k,
            idx_k,
            topk_indices,
            topk_scores,
            indexer_features.query,
            indexer_features.weights,
        )
        return outputs if candidates is None else (*outputs, candidates)

    if TYPE_CHECKING:
        __call__ = forward


class DeepSeekV41Model(MultimodalModel, DeepSeekV4Model):
    """DeepSeek-V4.1 backbone: CSA2 policy over the packed varlen contract.

    Inherits upstream V4's model for the shared skeleton (optimizer hooks,
    the FSDP application, TP/CP validation, document metadata construction
    via ``VarlenAttentionMetadata`` and the decoder config fields). V4.1 has no
    HcHead merge and no MTP stack, so ``Config.hc_head`` is optional and
    ``__init__``/``forward`` are overridden for the single-pass mHC chain
    and the cross-layer sparse-indexer state on the packed ``[T, *]``
    stream.
    """

    tok_embeddings: Embedding | None
    norm: RMSNorm | None
    lm_head: Linear | None
    layers: ModuleDict[DeepSeekV41TransformerBlock]
    engram_hash: NgramHashState | None
    _skip_lm_head: bool

    state_dict_adapter_cls = DeepSeekV41StateDictAdapter
    multimodal_encoder_fqns = ("vision",)
    supports_pipeline_parallel = False

    @dataclass(kw_only=True, slots=True)
    class Config(DeepSeekV4Model.Config):
        # V4 compiles fused activation regions that pull in inductor's
        # flex_attention kernels, which the NPU torch build does not ship;
        # V4.1 keeps the decoder default (no local compile regions).
        local_compile_regions: list[str] = field(default_factory=list)
        hc_head: HcHead.Config | None = None
        kv_source_layers: tuple[int, ...] = ()
        index_source_layers: tuple[int, ...] = ()
        candidate_source_layer: int = 20
        candidate_topk_blocks: int = 2048
        candidate_block_size: int = 8
        vision: VisionEmbeddings.Config | None = None
        # the model-level engram hasher, shared by every engram layer
        engram_hash: "NgramHashState.Config | None" = None

        def get_nparams_and_flops(
            self, model: nn.Module, seq_len: int
        ) -> tuple[int, int]:
            """Estimate V4.1 model FLOPs per token using TorchTitan's MFU convention."""
            from typing import cast

            from torchtitan.models.common.flops import (
                get_nparams_and_active_nparams,
                quadratic_attention_flops_per_token,
            )

            deepseek_v4_1_model = cast("DeepSeekV41Model", model)
            nparams, active_nparams = get_nparams_and_active_nparams(
                deepseek_v4_1_model,
                modules_excluded_from_active_params=(deepseek_v4_1_model.vision,),
            )

            num_flops_per_token = 6 * active_nparams
            for layer in self.layers:
                attention = layer.attention
                num_flops_per_token += quadratic_attention_flops_per_token(
                    num_heads=attention.n_heads,
                    qk_head_dim=attention.head_dim,
                    v_head_dim=attention.head_dim,
                    seq_len=seq_len,
                    sliding_window_size=attention.inner_attention.window_size,
                )
                if attention.compress_ratio > 0:
                    compressed_seq_len = seq_len // attention.compress_ratio
                    num_flops_per_token += quadratic_attention_flops_per_token(
                        num_heads=attention.n_heads,
                        qk_head_dim=attention.head_dim,
                        v_head_dim=attention.head_dim,
                        seq_len=min(
                            cast(
                                "HierarchicalIndexer.Config", attention.indexer
                            ).index_topk,
                            compressed_seq_len,
                        ),
                        sliding_window_size=0,
                    )
            return nparams, num_flops_per_token

        if TYPE_CHECKING:
            # Inherited from TorchTitan; keep runtime dataclass fields unchanged.
            max_context_length: int
            dim: int
            vocab_size: int
            lm_head: Linear.Config
            tok_embeddings: Embedding.Config
            norm: RMSNorm.Config
            layers: list[DeepSeekV41TransformerBlock.Config]
            enable_weight_tying: bool = False
            hc_mult: int = 4
            n_mtp_layers: int = 0
            compress_ratios: tuple[int, ...] = (1, 1, 4, 4)
            n_layers: int = 4
            norm_eps: float = 1e-06
            mtp_layers: list["MTPBlock.Config"] | None = None

    def _apply_fsdp(
        self,
        *,
        parallelism_context: ParallelismContext,
        training: TrainingConfig,
        parallelism: ParallelismConfig,
    ) -> None:
        """Select FSDP without changing the model's computation."""
        backend = getattr(parallelism, "fsdp_backend", "torch")
        if self.vision is not None and (
            backend != "torch" or parallelism_context.ep > 1
        ):
            raise ValueError("DeepSeek V4.1 vision requires native FSDP with EP=1")
        if backend == "torch":
            super()._apply_fsdp(
                parallelism_context=parallelism_context,
                training=training,
                parallelism=parallelism,
            )
            return
        if backend != "hyper_parallel":
            raise ValueError(f"Unsupported FSDP backend: {backend}")
        # Keep HyperParallel optional for the native FSDP path.
        from torchtitan_ascend.models.deepseek_v4_1.hp_fsdp import (
            apply_hyper_parallel_fsdp,
        )

        apply_hyper_parallel_fsdp(
            self,
            parallelism_context=parallelism_context,
            training=training,
            parallelism=parallelism,
        )

    def __init__(self, config: Config):
        # Reuse upstream V4's TP/CP validation, then init as a plain decoder:
        # V4's __init__ would also build the HcHead merge and the MTP stack,
        # neither of which V4.1 has (hc_head is None, mtp_layers is empty).
        from torchtitan.distributed.spmd_types import spmd_mesh_size

        tp = spmd_mesh_size("tp")
        if config.vision is not None:
            if tp > 1:
                raise ValueError("DeepSeek V4.1 vision requires TP=1")
            if config.vision.image_token_id >= config.vocab_size:
                raise ValueError(
                    "DeepSeek V4.1 image token must be inside the vocabulary"
                )
        if tp > 1:
            for layer in config.layers[: config.n_layers]:
                num_heads = layer.attention.n_heads
                if num_heads % tp != 0:
                    raise ValueError(
                        f"n_heads ({num_heads}) must be divisible by tp ({tp})"
                    )
                num_groups = layer.attention.n_groups
                if num_groups % tp != 0:
                    raise ValueError(
                        f"n_groups ({num_groups}) must be divisible by tp ({tp})"
                    )
        if spmd_mesh_size("cp") > 1:
            raise NotImplementedError(
                "Context Parallel is not yet supported for DeepSeek V4.1 sparse attention."
            )
        Decoder.__init__(self, config)
        cfg = config
        self.hc_mult = cfg.hc_mult
        self.n_mtp_layers = 0
        self.n_main_layers = cfg.n_layers
        self.compress_ratios = tuple(cfg.compress_ratios)
        self.mtp_layers = ModuleList()
        self.vision = (
            cfg.vision.build(decoder_dim=cfg.dim) if cfg.vision is not None else None
        )
        self.engram_hash = None if cfg.engram_hash is None else cfg.engram_hash.build()

    def _engram_hashes(
        self,
        tokens: torch.Tensor,
        positions: torch.Tensor | None,
        padding_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Hash the step's n-grams once, upstream ``Transformer.forward`` order.

        Returns ``(hashes [T, n_engram_layers, n_hash_cols], token_mask)``;
        look-back never crosses a document boundary or a masked position.
        """
        if self.engram_hash is None:
            return None, None
        if positions is not None:
            doc_ids = torch.cumsum(positions.eq(0).long(), 0) - 1
        else:
            doc_ids = torch.zeros(
                tokens.shape[0], dtype=torch.int64, device=tokens.device
            )
        token_mask = None if padding_mask is None else ~padding_mask.to(torch.bool)
        if self.config.vision is not None:
            # Image spans break n-gram history and must not receive a gated
            # update. Their reserved ID can exceed the tokenizer lookup table.
            text_T = tokens.ne(self.config.vision.image_token_id)
            token_mask = text_T if token_mask is None else token_mask & text_T
            tokens = tokens.masked_fill(~token_mask, 0)
        hashes = cast(nn.Module, self.engram_hash)(tokens, doc_ids, token_mask)
        return hashes, token_mask

    def _embedded_inputs(
        self,
        tokens: torch.Tensor,
        *,
        input_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return the input embedding stream of one forward."""
        tok_embeddings = self.tok_embeddings
        if input_embeds is not None:
            return input_embeds
        if tok_embeddings is None:
            return tokens
        return tok_embeddings(tokens)

    def forward(
        self,
        tokens: torch.Tensor,
        positions: torch.Tensor | None = None,
        attention_metadata: AttentionMetadataMap | None = None,
        padding_mask: torch.Tensor | None = None,
        aux_loss_denominators: torch.Tensor | None = None,
        *,
        input_embeds: torch.Tensor | None = None,
        images: ImageBatch | None = None,
    ):
        """Run the packed V4.1 stack with single-pass mHC and CSA2 state."""
        hidden = self._embedded_inputs(tokens, input_embeds=input_embeds)
        if images is not None and (self.vision is None or input_embeds is not None):
            raise ValueError(
                "Image inputs require the vision tower and token embeddings"
            )
        if self.vision is not None:
            hidden = self.vision(hidden, images=images)
        if hidden.ndim == 2:
            hidden = hidden.unsqueeze(1).repeat(1, self.hc_mult, 1)

        engram_hashes, engram_token_mask = self._engram_hashes(
            tokens, positions, padding_mask
        )
        pre_mix = HcPre.identity_pre_mix(hidden, self.hc_mult)
        sparse_state: list[torch.Tensor] = []
        with spmd.no_typecheck():
            aux_loss_denominator = (
                None if aux_loss_denominators is None else aux_loss_denominators[0]
            )
        for layer in self.layers.values():
            layer_attention_metadata = (
                None
                if attention_metadata is None
                else attention_metadata.get(type(layer.attention.inner_attention))
            )
            hidden, pre_mix, *sparse_state = layer(
                hidden,
                layer_attention_metadata,
                positions,
                *sparse_state,
                pre_mix=pre_mix,
                padding_mask=padding_mask,
                aux_loss_denominator=aux_loss_denominator,
                engram_hashes=engram_hashes,
                engram_token_mask=engram_token_mask,
            )

        main_hidden = HcPre.collapse(hidden, pre_mix)
        main_hidden = self.norm(main_hidden) if self.norm is not None else main_hidden
        if self._skip_lm_head or self.lm_head is None:
            return main_hidden
        return self.lm_head(main_hidden)
