# SPDX-License-Identifier: BSD-3-Clause
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan_recipes.tests.models.qwen3 import qwen3_debugmodel


def qwen3_debugmodel_npu(*, parallelism: ParallelismConfig | None = None):
    config = qwen3_debugmodel(parallelism=parallelism)
    config.model.local_compile.regions = []
    return config
