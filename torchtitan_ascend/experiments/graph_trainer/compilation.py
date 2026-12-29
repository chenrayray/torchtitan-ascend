# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Ascend pass pipeline and Inductor compilation scope for GraphTrainer."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial, wraps
from typing import Any, Literal

from torchtitan.experiments.graph_trainer.configs import GraphTrainerCompileConfig
from torchtitan.experiments.graph_trainer.fsdp_passes import (
    joint_transformer_block_bucketing_reordering_pass,
)
from torchtitan.experiments.graph_trainer.inductor_passes import regional_inductor_pass
from torchtitan.experiments.graph_trainer.passes import (
    compile_time_passes,
    final_inductor_compile_passes,
)
from torchtitan.experiments.graph_trainer.registry import register_pass_pipeline

from .memory_policy import ASCEND_MEMORY_POLICY


@dataclass(kw_only=True, slots=True)
class AscendGraphTrainerCompileConfig(GraphTrainerCompileConfig):
    # External TorchTitan types are opaque to the isolated type checker. Keep
    # the fields used by local recipes visible without changing runtime layout.
    passes: list[str] = field(default_factory=list)
    inductor_compilation: Literal["regional", "full"] = "regional"
    enable_fsdp_ag_rs_overlap: bool = False
    precompile_artifact_dir: str = ""
    pass_pipeline: str = "ascend"
    # The upstream Literal describes the built-in choices. Ascend also uses
    # registered policy names selected in Python recipes.
    memory_policy: str = ASCEND_MEMORY_POLICY

    def __post_init__(self) -> None:
        if self.pass_pipeline == "ascend" and self.precompile_artifact_dir:
            raise ValueError(
                "The Ascend pass pipeline requires online compilation. "
                "Clear compile.precompile_artifact_dir."
            )


def _wrap_inductor_pass(pass_fn: Callable) -> Callable:
    from torch._dynamo.convert_frame import compile_lock

    from torchtitan_ascend.patches.inductor.split_with_sizes_copy import (
        split_with_sizes_copy_fallback,
    )

    compiler = getattr(pass_fn, "func", pass_fn)

    @wraps(compiler)
    def compile_with_ascend_scope(gm, example_inputs, *args, **kwargs):
        with compile_lock, split_with_sizes_copy_fallback():
            return pass_fn(gm, example_inputs, *args, **kwargs)

    return compile_with_ascend_scope


def _select_ascend_passes(compile_config: Any) -> list[Callable]:
    from .optimization_passes import (
        gradient_matmul_layout_pass,
        share_host_sequence_boundaries_pass,
    )

    available = {
        "share_host_sequence_boundaries_pass": (
            share_host_sequence_boundaries_pass,
            ("regional", "full"),
        ),
        "gradient_matmul_layout_pass": (gradient_matmul_layout_pass, ("full",)),
    }
    mode = compile_config.inductor_compilation
    disabled = set(getattr(compile_config, "disable_passes", ()) or ())
    requested = getattr(compile_config, "passes", ()) or ()
    selected: list[Callable] = []
    for name in dict.fromkeys(requested):
        spec = available.get(name)
        if spec is not None and name not in disabled and mode in spec[1]:
            selected.append(spec[0])
    return selected


def extend_final_inductor_compile_passes(
    compile_config: Any,
    upstream_passes: list[Callable],
) -> list[Callable]:
    """Insert Ascend FX passes immediately before the upstream terminal compiler."""
    selected = _select_ascend_passes(compile_config)
    if compile_config.inductor_compilation == "full":
        (compiler,) = upstream_passes
        return [*selected, _wrap_inductor_pass(compiler)]

    compiler_indices = [
        index
        for index, pass_fn in enumerate(upstream_passes)
        if getattr(pass_fn, "func", pass_fn) is regional_inductor_pass
    ]
    if len(compiler_indices) != 1:
        raise RuntimeError(
            "The Ascend pipeline requires exactly one Inductor compilation pass."
        )

    index = compiler_indices[0]
    return [
        *upstream_passes[:index],
        *selected,
        _wrap_inductor_pass(upstream_passes[index]),
        *upstream_passes[index + 1 :],
    ]


@register_pass_pipeline("ascend")
def ascend_pass_pipeline(traced, config, *, parallelism_context=None):
    if config.compile.precompile_artifact_dir:
        raise ValueError("The Ascend pass pipeline requires online compilation.")

    passes = compile_time_passes(
        traced,
        config,
        parallelism_context=parallelism_context,
        include_inductor=False,
    )
    adapt_bucketing = getattr(config.model, "wrap_graph_trainer_fsdp_bucketing", None)
    if adapt_bucketing is not None:
        passes = [
            partial(adapt_bucketing(fn.func), *fn.args, **fn.keywords)
            if isinstance(fn, partial)
            and fn.func is joint_transformer_block_bucketing_reordering_pass
            else fn
            for fn in passes
        ]

    terminal_passes = final_inductor_compile_passes(
        config.compile,
        use_cuda_graph=not config.training.disable_accelerator_graphs,
    )
    return passes + extend_final_inductor_compile_passes(
        config.compile, terminal_passes
    )
