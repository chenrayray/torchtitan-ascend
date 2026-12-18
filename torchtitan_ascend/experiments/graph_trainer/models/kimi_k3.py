# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from dataclasses import dataclass

from torch.utils import _pytree
from torchtitan.distributed.spmd_types import annotate_replicated_parameters
from torchtitan.experiments.graph_trainer.model import GraphTrainerModel
from torchtitan.models.common.attention import LinearAttentionMetadata
from torchtitan.models.kimi_k3 import KimiK3Model


def register_linear_attention_metadata() -> None:
    if LinearAttentionMetadata not in _pytree.SUPPORTED_NODES:
        _pytree.register_dataclass(
            LinearAttentionMetadata,
            serialized_type_name=(
                "torchtitan.models.common.attention.linear_attention.LinearAttentionMetadata"
            ),
        )


class GraphTrainerKimiK3Model(GraphTrainerModel, KimiK3Model):
    @dataclass(kw_only=True, slots=True)
    class Config(KimiK3Model.Config):
        @staticmethod
        def wrap_graph_trainer_fsdp_bucketing(pass_fn):
            from .kimi_k3_fsdp import wrap_kimi_k3_bucketing

            return wrap_kimi_k3_bucketing(pass_fn)

    def __init__(self, config: Config):
        register_linear_attention_metadata()
        super().__init__(config)

    def parallelize(self, *, parallelism_context, **kwargs):
        # K3 has parameters without their own ShardingConfig. Preserve the
        # replicated annotations from KimiK3Model.parallelize, then let the
        # GraphTrainer mixin apply SimpleFSDP and configure whole-step tracing.
        with parallelism_context.activate_spmd():
            annotate_replicated_parameters(self, parallelism_context)
            return super().parallelize(
                parallelism_context=parallelism_context,
                **kwargs,
            )

    def pipeline(self, **kwargs):
        # K3 passes block_residual_TND across stages in addition to h_TD.
        # GraphTrainerModel.pipeline does not implement K3's eager PP protocol.
        raise NotImplementedError(
            "Kimi K3 GraphTrainer pipeline parallelism is not adapted yet"
        )
