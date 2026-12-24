# SPDX-License-Identifier: BSD-3-Clause
"""Select vocabulary-parallel tables and compose the required component overrides."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, TYPE_CHECKING

from torchtitan.components.optim import OptimizersContainer
from torchtitan.config import Configurable, derive
from torchtitan.config.transform import apply_transforms, ModelConfigTransform
from torchtitan.models.common.decoder import Decoder
from torchtitan.models.common.embedding import Embedding

from torchtitan_ascend.config.override_utils import add_override, has_override
from torchtitan_ascend.overrides.vocab_parallel import (
    npu_host_vocab_clipper,
    npu_host_vocab_optim,
    npu_vocab_parallel_embedding,
)
from torchtitan_ascend.overrides.vocab_parallel.vocab_sharded_embedding import (
    npu_selected_vocab_parallel_embedding,
    plan_kwargs,
    validate_vp_options,
    VocabParallelTarget,
)

if TYPE_CHECKING:
    from fsdp_turbo.fsdp_turbo_config import FSDPPlanConfig, VPPlanConfig
    from torchtitan.trainer import Trainer


@dataclass
class _SelectTables(ModelConfigTransform):
    patterns: list[str]

    def transform(self, model):
        from fsdp_turbo.utils.str_match import module_name_match

        nodes = list(model.traverse(Configurable.Config, recurse=True))
        selected = {}
        for pattern in self.patterns:
            matches = [item for item in nodes if module_name_match(pattern, item[0])]
            if not matches:
                raise ValueError(f"VP pattern matched no model config: {pattern!r}")
            for name, node, parent, attr in matches:
                if type(node) is not Embedding.Config:
                    raise ValueError(
                        f"VP target {name!r} requires plain Embedding.Config"
                    )
                if isinstance(model, Decoder.Config) and name == "tok_embeddings":
                    raise ValueError("Decoder.tok_embeddings is managed by Titan FSDP")
                selected[name] = (node, parent, attr)

        for index, (node, parent, attr) in enumerate(selected.values()):
            target = derive(node, VocabParallelTarget, selection_index=index)
            if isinstance(parent, list):
                parent[attr] = target
            else:
                setattr(parent, attr, target)
        return model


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
    options = plan_kwargs(vp_plan)
    fsdp_options = plan_kwargs(vocab_fsdp_plan)
    validate_vp_options(
        vocab_parallel_size=vocab_parallel_size,
        vp_plan=options,
        vocab_fsdp_plan=fsdp_options,
    )
    patterns = options.pop("apply_modules", None)
    fsdp_patterns = options.pop("apply_vfsdp_modules", None)
    if fsdp_patterns is not None and fsdp_patterns != patterns:
        raise ValueError("apply_vfsdp_modules must match apply_modules")
    transforms = []
    factory = npu_vocab_parallel_embedding
    if patterns is not None:
        if (
            not isinstance(patterns, list)
            or not patterns
            or not all(isinstance(p, str) and p for p in patterns)
        ):
            raise ValueError(
                "vp_plan.apply_modules must be a non-empty list of patterns"
            )
        transforms.append(_SelectTables(patterns))
        factory = npu_selected_vocab_parallel_embedding

    result = apply_transforms(config, transforms)
    add_override(
        result,
        factory,
        kwargs={
            "vocab_parallel_size": vocab_parallel_size,
            "vp_plan": options,
            "vocab_fsdp_plan": fsdp_options,
        },
    )
    if options.get("host_by_cpu"):
        if type(result.optim.optimizer) is not OptimizersContainer.Config:
            raise ValueError("Host VP requires the default OptimizersContainer")
        # Derive the parent before Titan collects claims on individual dense groups.
        result.optim.optimizer = npu_host_vocab_optim(result.optim.optimizer)
        add_override(result, npu_host_vocab_clipper)
    return result
