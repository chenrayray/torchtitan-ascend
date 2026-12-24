# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Qwen3.8-Flash-Next's hybrid multimodal decoder."""

from dataclasses import dataclass, field
from typing import Any, cast, TYPE_CHECKING
from weakref import ref, ReferenceType

import spmd_types as spmd

import torch
import torch.distributed as dist
import torch.nn.functional as F
import torch_remat as remat
from torchtitan.config import TrainingConfig

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.parallelism_context import ParallelismContext
from torchtitan.distributed.spmd_types import (
    annotate_input_spmd_types,
    current_spmd_mesh,
    set_current_spmd_mesh,
    spmd_dense_sp_enabled,
    spmd_local_context,
    spmd_redistribute_per_axis,
)
from torchtitan.models.base import BaseModel
from torchtitan.models.common.activation import Softmax
from torchtitan.models.common.attention import AttentionMetadata, AttentionMetadataMap
from torchtitan.models.common.decoder import TransformerBlock
from torchtitan.models.common.decoder_sharding import (
    replicated_activation_placement,
    residual_activation_placement,
    token_id_placement,
)
from torchtitan.models.common.linear import Linear, maybe_gather_tp_input
from torchtitan.models.common.moe import MoE, TokenChoiceTopKRouter
from torchtitan.models.common.nn_modules import Identity
from torchtitan.models.qwen3_5.model import Qwen35Model

from .attention import QSAAttention, QSAIndexMetadata
from .embedding import NGramEmbedding, NGramTable, PLELayer
from .residual import GatedResidual
from .row_sharded_embedding import RowShardedEmbeddingMetadata
from .state_dict_adapter import Qwen38FlashNextStateDictAdapter

# T = packed tokens, D = model dimension, S = residual streams, C = S * D.
# E = experts, K = selected experts.


def replicate_to_residual(x: torch.Tensor) -> torch.Tensor:
    """Return ``x`` in the residual-stream layout.

    With sequence parallelism the residual stream is TP sequence-sharded while
    PLE and the embedding scatter produce TP-Replicate activations. Without SP
    the residual stream is already TP-invariant, so this is the identity.
    """
    if not spmd_dense_sp_enabled():
        return x
    return spmd_redistribute_per_axis(
        x,
        current_spmd_mesh(),
        replicated_activation_placement(),
        residual_activation_placement(enable_sp=True),
        async_op=False,
    )


class Float32Softmax(Softmax):
    """Apply FP32 softmax to logits materialized in the activation dtype."""

    @dataclass(kw_only=True, slots=True)
    class Config(Softmax.Config):
        pass

    if TYPE_CHECKING:
        # Inherited from TorchTitan's Softmax.
        dim: int

    def __call__(self, input_TE: torch.Tensor, **kwargs) -> torch.Tensor:
        return F.softmax(input_TE, dim=self.dim, dtype=torch.float32)


class FlashNextRouter(TokenChoiceTopKRouter):
    """Shared routing and auxiliary objectives with reference gating dtype."""

    @dataclass(kw_only=True, slots=True)
    class Config(TokenChoiceTopKRouter.Config):
        # Keep the reference gate GEMM in the activation dtype; the shared
        # router expects HiMidLoLinear's FP32 logits.
        gate: Linear.Config

    def forward(
        self, x_TD: torch.Tensor, expert_bias_E: torch.Tensor | None = None, **kwargs
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        scores_TK, indices_TK, routing_TE = super().forward(
            x_TD, expert_bias_E, **kwargs
        )
        remat.recompute_needs_tensor(scores_TK)
        return scores_TK.to(x_TD.dtype), indices_TK, routing_TE


class Qwen38FlashNextBlock(TransformerBlock):
    """Lexical injection followed by gated attention and MoE residual writes."""

    if TYPE_CHECKING:
        # Inherited from TorchTitan's TransformerBlock.
        def __call__(self, *args: Any, **kwargs: Any) -> Any:
            ...

    @dataclass(kw_only=True, slots=True)
    class Config(TransformerBlock.Config):
        attn_hyper_connection: GatedResidual.Config
        mlp_hyper_connection: GatedResidual.Config
        ple: PLELayer.Config | None = None

    def __init__(self, config: Config):
        super().__init__()
        self.attention = config.attention.build()
        self.feed_forward = config.feed_forward.build()
        self.attention_norm = config.attention_norm.build()
        self.ffn_norm = config.ffn_norm.build()
        self.attn_hyper_connection = config.attn_hyper_connection.build()
        self.mlp_hyper_connection = config.mlp_hyper_connection.build()
        self.ple = config.ple.build() if config.ple is not None else None

    @staticmethod
    def _apply_ple(ple: PLELayer, x_TC: torch.Tensor, **kwargs) -> torch.Tensor:
        # PLE runs TP-replicated. Restore the residual layout on the update.
        update_TC = ple(maybe_gather_tp_input(ple, x_TC), **kwargs)
        return x_TC + replicate_to_residual(update_TC)

    def forward(
        self,
        x_TC: torch.Tensor,
        attention_metadata: AttentionMetadata | None,
        positions: torch.Tensor | None,
        *,
        ple_input_ids_T: torch.Tensor,
        document_positions_T: torch.Tensor,
        ple_routing: RowShardedEmbeddingMetadata | None = None,
        padding_mask_T: torch.Tensor | None = None,
        aux_loss_denominator: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.ple is not None:
            x_TC = self._apply_ple(
                self.ple,
                x_TC,
                input_ids_T=ple_input_ids_T,
                document_positions_T=document_positions_T,
                routing=ple_routing,
                padding_mask_T=padding_mask_T,
            )
        mixed_TD, residual_TC, write_TS = self.attn_hyper_connection(x_TC)
        mixed_TD = self.attention_norm(mixed_TD)
        if isinstance(self.attention, QSAAttention):
            update_TD = cast(Any, self.attention)(
                mixed_TD,
                cast(QSAIndexMetadata | None, attention_metadata),
                positions,
                document_positions_T=document_positions_T,
                padding_mask_T=padding_mask_T,
                aux_loss_denominator=aux_loss_denominator,
            )
        else:
            update_TD = self.attention(mixed_TD, attention_metadata)
        remat.recompute_needs_tensor(update_TD, write_TS)
        x_TC = self.attn_hyper_connection.residual_update(
            update_TD, residual_TC, write_TS
        )
        mixed_TD, residual_TC, write_TS = self.mlp_hyper_connection(x_TC)
        mixed_TD = self.ffn_norm(mixed_TD)
        if isinstance(self.feed_forward, MoE):
            update_TD = self.feed_forward(
                mixed_TD,
                padding_mask_T=padding_mask_T,
                aux_loss_denominator=aux_loss_denominator,
            )
        else:
            update_TD = self.feed_forward(mixed_TD)
        remat.recompute_needs_tensor(update_TD, write_TS)
        return self.mlp_hyper_connection.residual_update(
            update_TD, residual_TC, write_TS
        )


class Qwen38FlashNextModel(Qwen35Model):
    """Four-stream Flash-Next text decoder sharing Qwen3.5's training lifecycle.

    ``Qwen38FlashNextMultimodalModel`` adds the vision encoder.
    """

    if TYPE_CHECKING:
        # Inherited from TorchTitan's Qwen35Model.
        tok_embeddings: Any
        vision_encoder: Any
        norm: Any
        lm_head: Any
        layers: Any
        _skip_lm_head: bool

        def modules(self) -> Any:
            ...

        def _prepare_multimodal_embeds(self, *args: Any, **kwargs: Any) -> Any:
            ...

    @dataclass(kw_only=True, slots=True)
    class Config(Qwen35Model.Config):
        layers: list[Qwen38FlashNextBlock.Config]
        num_streams: int
        hyper_connection_mixer: GatedResidual.Config
        norm: Identity.Config
        # Qwen3.5's regions plus the gated residual stream read and write.
        local_compile_regions: list[str] = field(
            default_factory=lambda: [
                "loss",
                "fused_binary_activation",
                "gated_rmsnorm",
                "gdn_split_in_proj",
                "offset_rmsnorm",
                "partial_rope",
                "shared_expert_gate",
                "fp32_to_bf16_split",
                "gated_residual",
                "indexer_scores",
            ]
        )

        def __post_init__(self) -> None:
            parent_post_init = getattr(Qwen35Model.Config, "__post_init__", None)
            if parent_post_init is not None:
                parent_post_init(self)
            if sum(layer.ple is not None for layer in self.layers) != 1:
                raise ValueError("Flash-Next requires exactly one PLE layer")

    state_dict_adapter_cls = Qwen38FlashNextStateDictAdapter
    pipeline_last_stage_module_fqns = ("hyper_connection_mixer",)

    def __init__(self, config: Config):
        super().__init__(config)
        self.num_streams = config.num_streams
        self.hyper_connection_mixer = config.hyper_connection_mixer.build()
        self._ple_embedding_ref: ReferenceType[NGramEmbedding] | None = None

    def pipeline(self, **kwargs: Any) -> tuple[Any, list[BaseModel], bool, bool]:
        pp_mesh = kwargs["parallelism_context"].get_mesh("pp")
        if dist.get_backend(pp_mesh.get_group("pp")) == "fake":
            # Fake process groups do not describe Flash-Next's wide residual
            # stream, so reject rather than build misleading stage metadata.
            raise ValueError(
                "Flash-Next does not support pipeline parallelism on a fake "
                "process group"
            )
        result = super().pipeline(**kwargs)
        model_parts = result[1]
        first = cast("Qwen38FlashNextModel", model_parts[0])
        embedding = next(
            (
                module
                for part in model_parts
                for module in part.modules()
                if isinstance(module, NGramEmbedding)
            ),
            None,
        )
        if embedding is not None:
            first._ple_embedding_ref = ref(embedding)
        return result

    def _apply_fsdp(
        self,
        *,
        parallelism_context: ParallelismContext,
        training: TrainingConfig,
        parallelism: ParallelismConfig,
    ) -> None:
        from torch.distributed.fsdp import fully_shard

        for table in self.modules():
            if isinstance(table, NGramTable) and table.row_mesh is not None:
                # An ignored-only FSDP child keeps ancestor FSDP units from
                # gathering this parameter, while retaining their lifecycle.
                fully_shard(
                    table,
                    mesh=table.row_mesh,
                    ignored_params={table.get_parameter("weight")},
                )
        super()._apply_fsdp(
            parallelism_context=parallelism_context,
            training=training,
            parallelism=parallelism,
        )

    def preprocess_inputs(
        self,
        input_dict: dict[str, Any],
        *,
        parallelism_context: ParallelismContext,
        parallelism: ParallelismConfig,
        **kwargs: Any,
    ) -> tuple[
        torch.Tensor | tuple[torch.Tensor, ...],
        torch.Tensor | tuple[torch.Tensor, ...],
        dict[str, Any],
        dict[str, Any],
    ]:
        # PLE needs original token history; multimodal rotary coordinates cannot
        # recover token IDs or one-dimensional document positions.
        lexical_inputs = {
            "ple_input_ids": input_dict["input"],
            "document_positions": input_dict["positions"],
        }
        inputs_T, labels_T, model_kwargs, loss_kwargs = super().preprocess_inputs(
            input_dict,
            parallelism_context=parallelism_context,
            parallelism=parallelism,
            **kwargs,
        )
        lexical_inputs = annotate_input_spmd_types(
            parallelism_context,
            lexical_inputs,
            {name: token_id_placement() for name in lexical_inputs},
        )
        if self._ple_embedding_ref is not None:
            embedding = self._ple_embedding_ref()
            assert embedding is not None
            embeddings = [embedding]
        else:
            embeddings = []
            for module in self.layers.values():
                layer = cast(Qwen38FlashNextBlock, module)
                if layer.ple is not None:
                    embeddings.append(layer.ple.ple_embedding)
        for embedding in embeddings:
            table = embedding.ngram_embedding
            if table.row_mesh is not None:
                with spmd.no_typecheck():
                    routing = embedding.prepare_routing(
                        lexical_inputs["ple_input_ids"],
                        document_positions_T=lexical_inputs["document_positions"],
                    )
                with set_current_spmd_mesh(parallelism_context.spmd_dense_mesh()):
                    spmd.assert_type(
                        routing.input_ids,
                        spmd.SpmdType(
                            {"dp": spmd.V, "cp": spmd.V, "tp": spmd.R},
                            spmd.PartitionSpec(("dp", "cp"), None),
                        ),
                    )
                    for tensor in (
                        routing.local_row_ids,
                        routing.inverse_indices,
                    ):
                        spmd.assert_type(
                            tensor, {"dp": spmd.V, "cp": spmd.V, "tp": spmd.R}
                        )
                model_kwargs["ple_routing"] = routing
        model_kwargs.update(lexical_inputs)
        return inputs_T, labels_T, model_kwargs, loss_kwargs

    def forward(
        self,
        tokens: torch.Tensor,
        *,
        document_positions: torch.Tensor,
        ple_input_ids: torch.Tensor,
        ple_routing: RowShardedEmbeddingMetadata | None = None,
        positions: torch.Tensor | None = None,
        pixel_values: torch.Tensor | None = None,
        pixel_values_videos: torch.Tensor | None = None,
        grid_thw: torch.Tensor | None = None,
        grid_thw_videos: torch.Tensor | None = None,
        attention_metadata: AttentionMetadataMap | None = None,
        padding_mask: torch.Tensor | None = None,
        special_tokens: dict[str, int] | None = None,
        image_vision_bank_indices_T: torch.Tensor | None = None,
        video_vision_bank_indices_T: torch.Tensor | None = None,
        aux_loss_denominators: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.tok_embeddings is not None:
            # v0.4.0's Qwen35Model carries the vision encoder on the same
            # class; ``_prepare_multimodal_embeds`` is a plain embedding
            # lookup when ``vision_encoder`` is None.
            def _embed() -> torch.Tensor:
                return self._prepare_multimodal_embeds(
                    tokens,
                    pixel_values=pixel_values,
                    pixel_values_videos=pixel_values_videos,
                    grid_thw=grid_thw,
                    grid_thw_videos=grid_thw_videos,
                    special_tokens=special_tokens,
                    image_vision_bank_indices_T=image_vision_bank_indices_T,
                    video_vision_bank_indices_T=video_vision_bank_indices_T,
                )

            if self.vision_encoder is None:
                # Text-only TP needs the embedding output in the global
                # context so it records its DP shard.
                x_TD = _embed()
            else:
                with spmd_local_context("dp"):
                    x_TD = _embed()
            x_TC = x_TD.repeat(1, self.num_streams)
            x_TC = replicate_to_residual(x_TC)
        else:
            x_TC = tokens
        return self._forward_streams(
            x_TC,
            positions,
            attention_metadata,
            document_positions=document_positions,
            ple_input_ids=ple_input_ids,
            ple_routing=ple_routing,
            padding_mask=padding_mask,
            aux_loss_denominators=aux_loss_denominators,
        )

    def _forward_streams(
        self,
        x_TC: torch.Tensor,
        positions: torch.Tensor | None,
        attention_metadata: AttentionMetadataMap | None,
        *,
        document_positions: torch.Tensor,
        ple_input_ids: torch.Tensor,
        ple_routing: RowShardedEmbeddingMetadata | None,
        padding_mask: torch.Tensor | None,
        aux_loss_denominators: torch.Tensor | None,
    ) -> torch.Tensor:
        """Run the layers, the final mixer and the LM head on the residual streams."""
        if spmd.is_type_checking():
            spmd.assert_type(
                x_TC,
                residual_activation_placement(enable_sp=spmd_dense_sp_enabled()),
            )
        with spmd.no_typecheck():
            denominator = (
                None if aux_loss_denominators is None else aux_loss_denominators[0]
            )
        for module in self.layers.values():
            layer = cast(Qwen38FlashNextBlock, module)
            x_TC = layer(
                x_TC,
                attention_metadata.get(type(layer.attention.inner_attention))
                if attention_metadata
                else None,
                positions,
                ple_input_ids_T=ple_input_ids,
                document_positions_T=document_positions,
                ple_routing=ple_routing,
                padding_mask_T=padding_mask,
                aux_loss_denominator=denominator,
            )
        if self.hyper_connection_mixer is None:
            # Non-final pipeline stages send all residual streams.
            return x_TC
        # The vocab-sharded lm_head, or the chunked loss, needs TP-Replicate input.
        x_TD = maybe_gather_tp_input(
            self.norm, self.norm(self.hyper_connection_mixer(x_TC))
        )
        if self._skip_lm_head:
            return x_TD
        return self.lm_head(x_TD) if self.lm_head is not None else x_TD


# v0.4.0 keeps the vision encoder on Qwen35Model, so the text and multimodal
# variants share one implementation.
Qwen38FlashNextMultimodalModel = Qwen38FlashNextModel
