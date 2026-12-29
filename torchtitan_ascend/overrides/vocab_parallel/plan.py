# SPDX-License-Identifier: BSD-3-Clause
"""Validate Turbo vocabulary plans and select the embeddings they target."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, is_dataclass
from typing import Any, TYPE_CHECKING

from torchtitan.config import Configurable, derive
from torchtitan.config.transform import ModelConfigTransform
from torchtitan.models.base.module import Module
from torchtitan.models.common.decoder import Decoder
from torchtitan.models.common.embedding import VocabParallelEmbedding

if TYPE_CHECKING:
    from fsdp_turbo.fsdp_turbo_config import FSDPPlanConfig, VPPlanConfig


def plan_kwargs(plan) -> dict[str, Any]:
    """Copy a user plan without importing Turbo (which probes the active device)."""
    if plan is None:
        return {}
    if isinstance(plan, Mapping):
        return dict(plan)
    if is_dataclass(plan) and not isinstance(plan, type):
        return asdict(plan)
    raise ValueError("Expected a Turbo plan dataclass or a mapping")


_VP_FLAGS = {
    "host_by_cpu",
    "dedup",
    "prefetch",
    "prefetch_split",
    "async_offload",
    "device_merge",
    "device_sort",
}


def validate_vp_options(
    *,
    vocab_parallel_size: int,
    vp_plan: Mapping[str, Any],
    vocab_fsdp_plan: Mapping[str, Any],
) -> None:
    """Check the plan before selecting Host components or building a leaf."""
    if type(vocab_parallel_size) is not int or vocab_parallel_size <= 1:
        raise ValueError("Vocabulary parallelism requires vocab_parallel_size > 1")
    for name, value in vp_plan.items():
        if name in ("apply_modules", "apply_vfsdp_modules", "gradient_divide_factor"):
            continue
        if name not in _VP_FLAGS:
            raise ValueError(f"Unknown vp_plan option: {name}")
        if not isinstance(value, bool):
            raise ValueError(f"vp_plan.{name} must be a boolean")
    if not vp_plan.get("host_by_cpu", False) and (
        vp_plan.get("prefetch") or vp_plan.get("prefetch_split")
    ):
        raise ValueError("VP prefetch and prefetch_split require host_by_cpu")
    implementation = vocab_fsdp_plan.get("fsdp_implementation", "native")
    if implementation != "native" or vocab_fsdp_plan.get("hook_modules"):
        raise ValueError(
            "Vocabulary parallelism requires native FSDP without hook_modules"
        )
    for name in ("cast_forward_inputs", "cpu_offload", "pin_memory"):
        if name in vocab_fsdp_plan and not isinstance(vocab_fsdp_plan[name], bool):
            raise ValueError(f"vocab_fsdp_plan.{name} must be a boolean")
    for name in ("param_dtype", "reduce_dtype", "output_dtype"):
        dtype = vocab_fsdp_plan.get(name)
        if dtype is not None:
            # Integer casts detach the lookup result from autograd.
            from fsdp_turbo.utils.dtype import get_dtype

            if not isinstance(dtype, str) or not get_dtype(dtype).is_floating_point:
                raise ValueError(f"vocab_fsdp_plan.{name} must be floating point")
    factor = vp_plan.get("gradient_divide_factor")
    if isinstance(factor, bool) or factor not in (None, 1.0):
        raise ValueError("Titan vocabulary gradients require gradient_divide_factor=1")


def prepare_vp_plan(
    *,
    vocab_parallel_size: int,
    vp_plan: VPPlanConfig | Mapping[str, Any] | None,
    vocab_fsdp_plan: FSDPPlanConfig | Mapping[str, Any] | None,
) -> tuple[list[str] | None, dict[str, Any]]:
    """Separate model-wide selectors from the options passed to each embedding."""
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
    if patterns is not None and (
        not isinstance(patterns, list)
        or not patterns
        or not all(isinstance(p, str) and p for p in patterns)
    ):
        raise ValueError("vp_plan.apply_modules must be a non-empty list of patterns")
    return patterns, {
        "vocab_parallel_size": vocab_parallel_size,
        "vp_plan": options,
        "vocab_fsdp_plan": fsdp_options,
    }


@dataclass(kw_only=True, slots=True)
class VocabParallelTarget(VocabParallelEmbedding.Config):
    """An embedding selected in explicit recipe pattern order."""

    selection_index: int


@dataclass(kw_only=True, slots=True)
class VocabTableSelectionTransform(ModelConfigTransform):
    """Mark each matched embedding once, in Turbo plan order."""

    patterns: list[str]

    def transform(self, model: Module.Config) -> Module.Config:
        from fsdp_turbo.utils.str_match import module_name_match

        nodes = list(model.traverse(Configurable.Config, recurse=True))
        selected = {}
        for pattern in self.patterns:
            matches = [item for item in nodes if module_name_match(pattern, item[0])]
            if not matches:
                raise ValueError(f"VP pattern matched no model config: {pattern!r}")
            for name, node, parent, attr in matches:
                if type(node) is not VocabParallelEmbedding.Config:
                    raise ValueError(
                        f"VP target {name!r} requires a VocabParallelEmbedding.Config"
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
