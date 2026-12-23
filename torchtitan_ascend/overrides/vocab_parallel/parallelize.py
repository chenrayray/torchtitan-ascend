# SPDX-License-Identifier: BSD-3-Clause
"""Select internal vocabulary tables for TorchTitan's component overrides."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from typing import TYPE_CHECKING

from torchtitan.config import Configurable, derive
from torchtitan.models.common.decoder import Decoder
from torchtitan.models.common.embedding import Embedding

from torchtitan_ascend.config.override_utils import add_override

from .vocab_sharded_embedding import npu_vocab_parallel_embedding, VocabParallelTarget

if TYPE_CHECKING:
    from fsdp_turbo.fsdp_turbo_config import FSDPPlanConfig, VPPlanConfig
    from torchtitan.trainer import Trainer


def apply_vocab_parallel(
    config: Trainer.Config,
    *,
    vocab_parallel_size: int,
    vp_plan: VPPlanConfig,
    vocab_fsdp_plan: FSDPPlanConfig,
) -> Trainer.Config:
    """Return a recipe with selected tables marked for the NPU VP override."""
    from fsdp_turbo.utils.str_match import module_name_match

    _validate_config(
        config,
        vocab_parallel_size=vocab_parallel_size,
        vp_plan=vp_plan,
        vocab_fsdp_plan=vocab_fsdp_plan,
    )
    if config.model.local_compile_regions:
        raise ValueError("Vocabulary parallelism requires local compilation disabled")
    result = replace(
        config, model=deepcopy(config.model), override=replace(config.override)
    )
    if not add_override(result, npu_vocab_parallel_embedding):
        raise ValueError("Select all vocabulary tables in one VP plan")
    model = result.model
    nodes = list(model.traverse(Configurable.Config, recurse=True))
    selected = {}
    for pattern in vp_plan.apply_modules:
        matched = [
            (name, node, parent, attr)
            for name, node, parent, attr in nodes
            if module_name_match(pattern, name)
        ]
        if not matched:
            raise ValueError(f"VP pattern matched no model config: {pattern!r}")
        for name, node, parent, attr in matched:
            if type(node) is not Embedding.Config:
                raise ValueError(f"VP target {name!r} requires plain Embedding.Config")
            if isinstance(model, Decoder.Config) and name == "tok_embeddings":
                raise ValueError(
                    "Decoder.tok_embeddings is managed directly by Titan FSDP; "
                    "select an internal n-gram embedding instead"
                )
            selected[name] = (node, parent, attr)

    # Keep Turbo pattern order for initialization, independently of the order
    # in which Titan constructs and parallelizes the selected tables.
    for index, (node, parent, attr) in enumerate(selected.values()):
        target = derive(
            node,
            VocabParallelTarget,
            vocab_parallel_size=vocab_parallel_size,
            table_index=index,
            seed=config.debug.seed,
            vp_plan=vp_plan,
            fsdp_plan=vocab_fsdp_plan,
        )
        if isinstance(parent, list):
            parent[attr] = target
        else:
            setattr(parent, attr, target)

    if vp_plan.host_by_cpu:
        from .host_vocab_optimizer import npu_host_vocab_clipper, with_host_vocab_optim

        result.optim = with_host_vocab_optim(deepcopy(config.optim))
        add_override(result, npu_host_vocab_clipper)
        return _with_host_backend(result)
    return result


def _validate_config(
    config: Trainer.Config,
    *,
    vocab_parallel_size: int,
    vp_plan: VPPlanConfig,
    vocab_fsdp_plan: FSDPPlanConfig,
) -> None:
    if config.comm.backend in {"fake", "real_pp_fake_spmd"}:
        raise ValueError("Vocabulary parallelism requires real process groups")
    if vocab_parallel_size <= 1:
        raise ValueError("Vocabulary parallelism requires vocab_parallel_size > 1")
    if not vp_plan.apply_modules:
        raise ValueError("vp_plan.apply_modules must select embedding modules")
    if not vp_plan.host_by_cpu and (vp_plan.prefetch or vp_plan.prefetch_split):
        raise ValueError("VP prefetch and prefetch_split require host_by_cpu")
    if vp_plan.apply_vfsdp_modules not in (
        None,
        vp_plan.apply_modules,
    ):
        raise ValueError("apply_vfsdp_modules must match apply_modules")
    if vocab_fsdp_plan.fsdp_implementation != "native" or vocab_fsdp_plan.hook_modules:
        raise ValueError(
            "Vocabulary parallelism requires native FSDP without hook_modules"
        )
    if vp_plan.gradient_divide_factor not in (None, 1.0):
        raise ValueError("Titan vocabulary gradients require gradient_divide_factor=1")
    parallelism = config.parallelism
    if (
        parallelism.tensor_parallel_degree,
        parallelism.context_parallel_degree,
        parallelism.pipeline_parallel_degree,
    ) != (1, 1, 1):
        raise ValueError("Vocabulary parallelism currently requires TP=CP=PP=1")
    if not config.training.disable_cuda_graphs or config.optim.enable_cuda_graph:
        raise ValueError("Vocabulary parallelism requires graph execution disabled")
    if config.optim.ema is not None:
        raise ValueError("Vocabulary parallelism does not support EMA")
    if config.training.enable_cpu_offload:
        raise ValueError("Vocabulary parallelism requires Titan CPU offload disabled")
    if (
        config.create_seed_checkpoint
        or config.validator is not None
        or config.sdc_replayer is not None
    ):
        raise ValueError(
            "Vocabulary parallelism does not support seed checkpoints, validation, or SDC replay"
        )


def _with_host_backend(config: Trainer.Config) -> Trainer.Config:
    """Enable Gloo before Turbo's CPU replica groups inherit the default backend."""
    # As in Titan's LoRA transform, specialize the selected config's build
    # method without replacing its owner or changing other recipes.
    base = type(config)

    class HostVocabConfig(base):
        __slots__ = ()

        def build(self, **kwargs):
            _initialize_host_backend(self)
            return super().build(**kwargs)

    return derive(config, HostVocabConfig)


def _initialize_host_backend(config: Trainer.Config) -> None:
    import torch.distributed as dist
    from torchtitan.distributed import utils as dist_utils
    from torchtitan.tools import utils

    if config.comm.backend in {"fake", "real_pp_fake_spmd"}:
        raise ValueError("Host VP requires real process groups")
    device = utils.get_local_device()
    if device.type != "npu":
        raise RuntimeError("Host VP requires an Ascend NPU")
    utils.device_module.set_device(device)
    dist_utils.init_distributed(
        config.comm,
        enable_cpu_backend=True,
        base_folder=config.dump_folder,
        pipeline_parallel_degree=config.parallelism.pipeline_parallel_degree,
    )
    if "cpu:gloo" not in dist.get_backend_config().split(","):
        raise RuntimeError("Host VP requires CPU Gloo on the default process group")
