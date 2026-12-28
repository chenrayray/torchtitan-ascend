# SPDX-License-Identifier: BSD-3-Clause
"""Select vocabulary-parallel tables and compose the required component overrides."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, TYPE_CHECKING

from torchtitan.config.transform import apply_transforms

from torchtitan_ascend.config.override_utils import add_override, has_override
from torchtitan_ascend.overrides.vocab_parallel.host_vocab_optimizer import (
    npu_host_vocab_clipper,
    npu_host_vocab_optim,
    with_host_vocab_optim,
)
from torchtitan_ascend.overrides.vocab_parallel.plan import (
    prepare_vp_plan,
    VocabTableSelectionTransform,
)
from torchtitan_ascend.overrides.vocab_parallel.vocab_sharded_embedding import (
    npu_selected_vocab_parallel_embedding,
    npu_vocab_parallel_embedding,
)

if TYPE_CHECKING:
    from fsdp_turbo.fsdp_turbo_config import FSDPPlanConfig, VPPlanConfig
    from torchtitan.trainer import Trainer


def apply_vocab_parallel(
    config: Trainer.Config,
    *,
    vocab_parallel_size: int,
    vp_plan: VPPlanConfig | Mapping[str, Any] | None = None,
    vocab_fsdp_plan: FSDPPlanConfig | Mapping[str, Any] | None = None,
) -> Trainer.Config:
    """Select layer embeddings by default, or honor ordered Turbo patterns."""
    if any(
        has_override(config, factory)
        for factory in (
            npu_vocab_parallel_embedding,
            npu_selected_vocab_parallel_embedding,
            npu_host_vocab_optim,
            npu_host_vocab_clipper,
        )
    ):
        raise ValueError("Select all vocabulary tables in one VP plan")
    patterns, embedding_kwargs = prepare_vp_plan(
        vocab_parallel_size=vocab_parallel_size,
        vp_plan=vp_plan,
        vocab_fsdp_plan=vocab_fsdp_plan,
    )
    transforms = []
    factory = npu_vocab_parallel_embedding
    if patterns is not None:
        transforms.append(VocabTableSelectionTransform(patterns=patterns))
        factory = npu_selected_vocab_parallel_embedding

    result = apply_transforms(config, transforms)
    add_override(result, factory, kwargs=embedding_kwargs)
    if embedding_kwargs["vp_plan"].get("host_by_cpu"):
        result.optim = with_host_vocab_optim(result.optim)
        add_override(result, npu_host_vocab_clipper)
    return result
