# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from torchtitan.models.qwen3_8 import QWEN3_8_SPECIAL_TOKENS

from torchtitan_ascend.models.qwen3_8_flash_next.model import (
    Qwen38FlashNextModel,
    Qwen38FlashNextMultimodalModel,
)

from .flavors import build_model_config, enable_qsa_fusion, MODEL_FLAVORS

# Qwen4-MoE reuses the Qwen3.8 tokenizer and vision preprocessing.
QWEN4_SPECIAL_TOKENS = dict(QWEN3_8_SPECIAL_TOKENS)

__all__ = [
    "MODEL_FLAVORS",
    "QWEN4_SPECIAL_TOKENS",
    "build_model_config",
    "enable_qsa_fusion",
    "Qwen38FlashNextModel",
    "Qwen38FlashNextMultimodalModel",
]
