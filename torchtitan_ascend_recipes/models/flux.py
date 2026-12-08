# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
# Adapted from TorchTitan training recipes. See LICENSE-BSD-3-Clause.

"""FLUX debug model training recipe on Ascend."""

from torchtitan_recipes.tests.models.flux import flux_debugmodel


def flux_debugmodel_npu():
    """FLUX ``flux-debug`` recipe for Ascend.

    Keeps the upstream 10-step debug configuration unchanged and disables the
    model-local compile regions, matching the other Ascend recipes.
    """
    config = flux_debugmodel()
    config.model.local_compile_regions = []
    return config
