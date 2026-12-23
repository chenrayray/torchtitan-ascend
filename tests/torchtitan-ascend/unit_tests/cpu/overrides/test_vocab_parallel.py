# SPDX-License-Identifier: BSD-3-Clause
"""CPU contracts for vocabulary-parallel recipes."""

from dataclasses import replace

import pytest
import torch.distributed as dist

pytest.importorskip("fsdp_turbo")

from fsdp_turbo.fsdp_turbo_config import FSDPPlanConfig, VPPlanConfig
from torchtitan.components.optim import LRSchedulersContainer
from torchtitan.config import override
from torchtitan.config.override import apply_overrides
from torchtitan.models.common.embedding import Embedding

from torchtitan_ascend.config.override_utils import add_override
from torchtitan_ascend.overrides.vocab_parallel import apply_vocab_parallel
from torchtitan_ascend.overrides.vocab_parallel.host_vocab_optimizer import (
    _HostVocabGradientClipper,
)
from torchtitan_ascend.overrides.vocab_parallel.vocab_sharded_embedding import (
    AscendVocabParallelEmbedding,
)
from torchtitan_ascend_recipes.models.hy4_flash import hy4_flash_debugmodel

_TABLE = "layers.{*}.engram_layer.multi_head_embedding.embedding"


def test_device_vp_selects_only_engram_and_preserves_the_recipe():
    base = hy4_flash_debugmodel()
    plan = VPPlanConfig(apply_modules=[_TABLE, _TABLE])
    config = apply_vocab_parallel(
        base, vocab_parallel_size=2, vp_plan=plan, vocab_fsdp_plan=FSDPPlanConfig()
    )
    assert type(config) is type(base)
    assert not base.override.imports
    with pytest.raises(ValueError, match="one VP plan"):
        apply_vocab_parallel(
            config,
            vocab_parallel_size=2,
            vp_plan=plan,
            vocab_fsdp_plan=FSDPPlanConfig(),
        )
    apply_overrides(config.override, config)
    ((name, table, _, _),) = config.model.traverse(AscendVocabParallelEmbedding.Config)
    assert name.endswith(".engram_layer.multi_head_embedding.embedding")
    original = next(
        node for fqn, node, _, _ in base.model.traverse(Embedding.Config) if fqn == name
    )
    assert type(original) is Embedding.Config
    assert table.num_embeddings == original.num_embeddings
    assert table.table_index == 0
    assert table.vp_plan.apply_modules == [""]
    assert table.vp_plan.gradient_divide_factor == 1.0
    assert plan.apply_modules == [_TABLE, _TABLE]
    assert not dist.is_initialized()


@override(target=LRSchedulersContainer.Config)
def _short_warmup(config):
    return replace(config, warmup_steps=1)


@pytest.mark.parametrize("ep", [1, 2])
def test_host_vp_preserves_optim_and_composes_with_lr_override(ep):
    base = hy4_flash_debugmodel(ep=ep)
    host = apply_vocab_parallel(
        base,
        vocab_parallel_size=2,
        vp_plan=VPPlanConfig(apply_modules=[_TABLE], host_by_cpu=True),
        vocab_fsdp_plan=FSDPPlanConfig(),
    )
    add_override(host, _short_warmup)
    apply_overrides(host.override, host)
    assert host._owner is base._owner
    assert not dist.is_initialized()
    assert host.optim._owner is base.optim._owner
    assert host.optim.lr_scheduler.warmup_steps == 1
    assert base.optim.lr_scheduler.warmup_steps == 2
    assert type(host.optim.gradient_clipper) is _HostVocabGradientClipper.Config
    assert not isinstance(base.optim.gradient_clipper, _HostVocabGradientClipper.Config)


def test_invalid_device_vp_options():
    config = hy4_flash_debugmodel()
    plan = VPPlanConfig(apply_modules=[_TABLE])
    defaults = dict(
        vocab_parallel_size=2, vp_plan=plan, vocab_fsdp_plan=FSDPPlanConfig()
    )
    for changes, message in (
        ({"vp_plan": VPPlanConfig(apply_modules=["missing"])}, "matched no"),
        ({"vp_plan": VPPlanConfig(apply_modules=["tok_embeddings"])}, "tok_embeddings"),
        ({"vocab_parallel_size": 1}, "vocab_parallel_size"),
        ({"vp_plan": VPPlanConfig(apply_modules=[])}, "apply_modules"),
        ({"vp_plan": replace(plan, prefetch=True)}, "host_by_cpu"),
        ({"vp_plan": replace(plan, prefetch_split=True)}, "host_by_cpu"),
        (
            {"vp_plan": replace(plan, apply_vfsdp_modules=[])},
            "apply_vfsdp_modules",
        ),
        (
            {"vocab_fsdp_plan": FSDPPlanConfig(fsdp_implementation="custom")},
            "native FSDP",
        ),
        (
            {"vocab_fsdp_plan": FSDPPlanConfig(hook_modules=["embedding"])},
            "hook_modules",
        ),
        (
            {"vp_plan": replace(plan, gradient_divide_factor=2)},
            "gradient_divide_factor",
        ),
    ):
        with pytest.raises(ValueError, match=message):
            apply_vocab_parallel(config, **(defaults | changes))

    with pytest.raises(ValueError, match="CPU offload"):
        apply_vocab_parallel(
            replace(
                config,
                training=replace(config.training, enable_cpu_offload=True),
                debug=replace(config.debug, distinct_seed_mesh_axes=["dp_shard"]),
            ),
            **defaults,
        )
    with pytest.raises(ValueError, match="graph"):
        apply_vocab_parallel(
            replace(
                config, training=replace(config.training, disable_cuda_graphs=False)
            ),
            **defaults,
        )
    config.parallelism.pipeline_parallel_degree = 2
    with pytest.raises(ValueError, match="TP=CP=PP=1"):
        apply_vocab_parallel(config, **defaults)
