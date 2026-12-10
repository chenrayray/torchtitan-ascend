# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Declarative sharding for residual mixing, lexical embeddings, and QSA.

The Ascend debug port starts without TP/CP, so activation-level SPMD layouts
and ``local_spmd`` wrappers are omitted. Parameter layouts needed by FSDP/EP
are retained. The upstream declarations can be restored when TP/SP lands.
"""

import spmd_types as spmd
from spmd_types import SpmdType

from torchtitan.distributed.parallelism_context import MeshAxisName
from torchtitan.models.base.sharding import ShardingConfig
from torchtitan.models.common.decoder_sharding import replicated_state_sharding_config

DP = MeshAxisName.DP
CP = MeshAxisName.CP
TP = MeshAxisName.TP


def unsharded_linear_sharding(layout: SpmdType) -> ShardingConfig:
    del layout
    return replicated_state_sharding_config("weight")


def grouped_norm_sharding(layout: SpmdType) -> ShardingConfig:
    del layout
    return replicated_state_sharding_config("weight")


def residual_mixer_sharding(*, enable_sp: bool, use_combine: bool) -> ShardingConfig:
    del enable_sp, use_combine
    return ShardingConfig()


def block_sharding(*, enable_sp: bool) -> ShardingConfig:
    del enable_sp
    return ShardingConfig()


def ngram_embedding_sharding() -> ShardingConfig:
    return replicated_state_sharding_config(
        "layer_multipliers",
        "ngram_heads_vocab_sizes",
        "ngram_heads_offsets",
    )


def ngram_table_sharding() -> ShardingConfig:
    return ShardingConfig(
        state_shardings={"weight": SpmdType({DP: spmd.S(0), CP: spmd.R, TP: spmd.R})},
    )


def ple_sharding() -> ShardingConfig:
    return ShardingConfig()


def indexer_sharding() -> ShardingConfig:
    return ShardingConfig()


def qsa_inner_sharding() -> ShardingConfig:
    return ShardingConfig()
