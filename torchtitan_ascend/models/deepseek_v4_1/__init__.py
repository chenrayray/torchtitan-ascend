# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This code is based on the DeepSeekV4 implementations from the DeepSeek AI team.
# https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro
#
# Modification points:
# 1. Expose only public V4.1 interfaces and move implementation details to flavors.py.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""DeepSeek V4.1 model flavors and public config builders."""

from .engram import EngramLayer, NgramHashState
from .flavors import (
    Attention,
    build_model_config,
    CANDIDATE_BLOCK_SIZE,
    DeepSeekV41Model,
    layer_policies,
    MODEL_FLAVORS,
    V41_CANDIDATE_SOURCE_LAYER,
    V41_FULL_COMPRESS_RATIOS,
    V41_FULL_INDEX_SOURCE_LAYERS,
    V41_KV_SOURCE_LAYERS,
    V41LayerPolicy,
    V41Spec,
)

__all__ = [
    "CANDIDATE_BLOCK_SIZE",
    "V41_CANDIDATE_SOURCE_LAYER",
    "V41_FULL_COMPRESS_RATIOS",
    "V41_FULL_INDEX_SOURCE_LAYERS",
    "V41_KV_SOURCE_LAYERS",
    "V41LayerPolicy",
    "V41Spec",
    "Attention",
    "DeepSeekV41Model",
    "EngramLayer",
    "MODEL_FLAVORS",
    "NgramHashState",
    "build_model_config",
    "layer_policies",
]
