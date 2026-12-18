# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Muse Glimmer model flavors."""


# Multimodal special tokens for the Muse Glimmer debug flavor. The debug tokenizer asset
# (``./tests/assets/tokenizer``) already defines these (IDs 2004-2008, all <
# debugmodel_mm's vocab_size=2048), so no asset change is needed.
MUSE_GLIMMER_DEBUG_SPECIAL_TOKENS = {
    "image_token": "<|image_pad|>",
    "video_token": "<|video_pad|>",
    "vision_start_token": "<|vision_start|>",
    "vision_end_token": "<|vision_end|>",
    "pad_token": "<|endoftext|>",
}

# Multimodal special tokens of the released Muse Glimmer 30B tokenizer.
MUSE_GLIMMER_30B_SPECIAL_TOKENS = {
    "image_token": "<|patch|>",
    "video_token": "<|video|>",
    "vision_start_token": "<|image_start|>",
    "vision_end_token": "<|image_end|>",
    "pad_token": "<|finetune_right_pad|>",
}
