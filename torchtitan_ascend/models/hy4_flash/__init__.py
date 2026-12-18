# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.

"""Hy4 Flash text model and public Config builder."""

from .flavors import build_model_config, MODEL_FLAVORS
from .model import Hy4Model, Hy4TransformerBlock
from .spec import Hy4LayerPolicy, Hy4Spec, layer_policies

__all__ = [
    "Hy4LayerPolicy",
    "Hy4Model",
    "Hy4Spec",
    "Hy4TransformerBlock",
    "MODEL_FLAVORS",
    "build_model_config",
    "layer_policies",
]
