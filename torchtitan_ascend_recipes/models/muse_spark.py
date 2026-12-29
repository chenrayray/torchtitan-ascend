# SPDX-License-Identifier: BSD-3-Clause
"""Muse Spark recipes that need Ascend-specific Dist-MoE overrides.

Unchanged debug / CP / multimodal / UltraData recipes stay on upstream
``torchtitan_recipes.tests.models.muse_spark``; launch those with
``MODULE=torchtitan_recipes.tests.models.muse_spark`` and
``ENTRYPOINT=torchtitan_ascend.train`` (grid_sample patch still applies).
"""

from __future__ import annotations

from torchtitan.trainer import Trainer

from torchtitan_ascend.config import override_target


def _muse_spark_npu_dist_moe_adapter(config: Trainer.Config) -> None:
    """Activate NPU Dist-MoE experts and runtime for Muse Spark only."""
    from torchtitan_ascend.overrides.muse_spark.dist_moe import (
        npu_dist_moe_experts,
        npu_dist_moe_runtime,
    )

    # NPU does not run CUDA graphs. Compile only loss to avoid a remat graph mismatch.
    config.training.disable_accelerator_graphs = True
    config.model.local_compile_regions = ["loss"]
    config.override.imports = [
        *config.override.imports,
        override_target(npu_dist_moe_runtime),
        override_target(npu_dist_moe_experts),
    ]


def muse_spark_debugmodel_dist_moe_bf16(
    seq_len: int | None = None,
) -> Trainer.Config:
    """Upstream Muse Dist-MoE bf16 debug recipe plus Ascend NPU overrides."""
    from torchtitan_recipes.tests.models.muse_spark import (
        muse_spark_debugmodel_dist_moe_bf16 as upstream,
    )

    config = upstream(seq_len)
    _muse_spark_npu_dist_moe_adapter(config)
    return config


__all__ = [
    "muse_spark_debugmodel_dist_moe_bf16",
]
