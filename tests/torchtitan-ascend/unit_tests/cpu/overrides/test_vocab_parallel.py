# SPDX-License-Identifier: BSD-3-Clause
"""CPU contracts for vocabulary-parallel component overrides."""

import json
import os
import subprocess
import sys
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch.distributed as dist
from torchtitan.components.optim import LRSchedulersContainer
from torchtitan.config import override
from torchtitan.config.override import apply_overrides, parse_cli_imports
from torchtitan.models.common.embedding import VocabParallelEmbedding

from torchtitan_ascend.config.override_utils import add_override, override_target
from torchtitan_ascend.overrides.vocab_parallel import (
    AscendVocabParallelEmbedding,
    npu_host_vocab_clipper,
    npu_host_vocab_optim,
    npu_vocab_parallel_embedding,
)
from torchtitan_ascend.overrides.vocab_parallel.host_vocab_optimizer import (
    _HostVocabGradientClipper,
)
from torchtitan_ascend.patches.distributed.host_cpu_backend import (
    _validate_vocab_parallel_engine_config,
)
from torchtitan_ascend_recipes.models.hy4_flash import hy4_flash_debugmodel
from torchtitan_ascend_recipes.models.vocab_parallel import apply_vocab_parallel


def _needs_gloo(config):
    return _validate_vocab_parallel_engine_config(
        SimpleNamespace(config=config, model_config=config.model)
    )


def test_incomplete_host_overrides():
    config = hy4_flash_debugmodel()
    add_override(config, npu_host_vocab_optim)
    apply_overrides(config.override, config)
    with pytest.raises(ValueError, match="together"):
        _needs_gloo(config)


def test_device_vp_selects_only_engram_and_preserves_the_recipe():
    base = hy4_flash_debugmodel()
    plan = {}
    config = apply_vocab_parallel(base, vocab_parallel_size=2, vp_plan=plan)
    assert type(config) is type(base)
    assert not base.override.imports
    with pytest.raises(ValueError, match="one VP plan"):
        apply_vocab_parallel(config, vocab_parallel_size=2)
    apply_overrides(config.override, config)
    assert not _needs_gloo(config)
    ((name, table, _, _),) = config.model.traverse(AscendVocabParallelEmbedding.Config)
    assert name.endswith(".engram_layer.multi_head_embedding.embedding")
    assert type(config.model.tok_embeddings) is VocabParallelEmbedding.Config
    original = next(
        node
        for fqn, node, _, _ in base.model.traverse(VocabParallelEmbedding.Config)
        if fqn == name
    )
    assert type(original) is VocabParallelEmbedding.Config
    assert table.num_embeddings == original.num_embeddings
    assert table.vp_plan["apply_modules"] == [""]
    assert table.vp_plan["apply_vfsdp_modules"] == [""]
    assert table.vp_plan["gradient_divide_factor"] == 1.0
    assert plan == {}
    assert not dist.is_initialized()


@override(target=LRSchedulersContainer.Config)
def _short_warmup(config):
    return replace(config, warmup_steps=1)


@pytest.mark.parametrize("ep", [1, 2])
def test_host_vp_preserves_optim_and_composes_with_lr_override(ep):
    base = hy4_flash_debugmodel(ep=ep)
    host = apply_vocab_parallel(
        base, vocab_parallel_size=2, vp_plan={"host_by_cpu": True}
    )
    add_override(host, _short_warmup)
    apply_overrides(host.override, host)
    assert _needs_gloo(host)
    assert host._owner is base._owner
    assert not dist.is_initialized()
    assert host.optim._owner is base.optim._owner
    assert host.optim.lr_scheduler.warmup_steps == 1
    assert base.optim.lr_scheduler.warmup_steps == 2
    assert type(host.optim.optimizer) is type(base.optim.optimizer)
    assert type(host.optim.gradient_clipper) is _HostVocabGradientClipper.Config
    assert not isinstance(base.optim.gradient_clipper, _HostVocabGradientClipper.Config)


@pytest.mark.parametrize(
    "options, message",
    [
        ({"vocab_parallel_size": 1}, "vocab_parallel_size"),
        ({"vp_plan": {"dedpu": True}}, "dedpu"),
        ({"vp_plan": {"apply_modules": []}}, "apply_modules"),
        ({"vp_plan": {"apply_vfsdp_modules": []}}, "apply_vfsdp_modules"),
        ({"vp_plan": {"gradient_divide_factor": True}}, "gradient_divide_factor"),
        ({"vp_plan": {"gradient_divide_factor": 2}}, "gradient_divide_factor"),
        ({"vp_plan": {"prefetch": True}}, "host_by_cpu"),
        ({"vp_plan": {"prefetch_split": True}}, "host_by_cpu"),
        ({"vocab_fsdp_plan": {"fsdp_implementation": "custom"}}, "native FSDP"),
        ({"vocab_fsdp_plan": {"hook_modules": ["embedding"]}}, "hook_modules"),
        ({"vp_plan": {"host_by_cpu": "false"}}, "host_by_cpu"),
    ],
)
def test_invalid_device_vp_options(options, message):
    config = hy4_flash_debugmodel()
    kwargs = {"vocab_parallel_size": 2, **options}
    with pytest.raises(ValueError, match=message):
        apply_vocab_parallel(config, **kwargs)
    config.override.imports = parse_cli_imports(
        [override_target(npu_vocab_parallel_embedding) + "=" + json.dumps(kwargs)]
    )
    with pytest.raises(ValueError, match=message):
        apply_overrides(config.override, config)


@pytest.mark.parametrize(
    "section, field, value, message",
    [
        ("parallelism", "fsdp_enable_cpu_offloading", True, "CPU offload"),
        ("training", "disable_accelerator_graphs", False, "graph"),
        ("parallelism", "pipeline_parallel_degree", 2, "TP=CP=PP=1"),
    ],
)
def test_vp_engine_rejects_unsupported_modes(section, field, value, message):
    cfg = apply_vocab_parallel(hy4_flash_debugmodel(), vocab_parallel_size=2)
    apply_overrides(cfg.override, cfg)
    setattr(getattr(cfg, section), field, value)
    with pytest.raises(ValueError, match=message):
        _needs_gloo(cfg)


def test_vp_cli_cold_application_in_fresh_worker():
    # A warm interpreter may have loaded Turbo via another optimizer test.
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from torchtitan_ascend import setup
setup()
setup()
from torchtitan.config.override import apply_overrides, parse_cli_imports
from torchtitan_ascend_recipes.models.hy4_flash import hy4_flash_debugmodel

target = "torchtitan_ascend.overrides.vocab_parallel.vocab_sharded_embedding.npu_vocab_parallel_embedding"
for args in ('{"vocab_parallel_size":2}', '{"vocab_parallel_size":2,"vp_plan":{"host_by_cpu":false}}'):
    config = hy4_flash_debugmodel()
    config.override.imports = parse_cli_imports([target + "=" + args])
    assert len(apply_overrides(config.override, config)) == 1
assert "fsdp_turbo.fsdp_turbo_config" not in sys.modules
assert "torch_npu" not in sys.modules
""",
        ],
        check=True,
        env={**os.environ, "TORCH_DEVICE_BACKEND_AUTOLOAD": "0"},
    )


def test_explicit_device_vp_must_match_even_with_other_overrides():
    from torchtitan_ascend.overrides.common.norm import npu_rmsnorm
    from torchtitan_ascend_recipes.models.qwen3 import qwen3_debugmodel_npu

    base = qwen3_debugmodel_npu()
    add_override(base, npu_rmsnorm)
    assert not _needs_gloo(base)
    cfg = apply_vocab_parallel(base, vocab_parallel_size=2)
    assert apply_overrides(cfg.override, cfg)
    with pytest.raises(ValueError, match="matched no"):
        _needs_gloo(cfg)


@pytest.mark.parametrize("host", [False, True])
def test_recipe_preserves_ordered_patterns_and_excludes_other_tables(host):
    ft = pytest.importorskip("fsdp_turbo.fsdp_turbo_config")
    base = hy4_flash_debugmodel()
    for index in (0, 3):
        base.model.layers[index].engram_layer = deepcopy(
            base.model.layers[1].engram_layer
        )
    suffix = "engram_layer.multi_head_embedding.embedding"
    patterns = [f"layers.3.{suffix}", f"layers.{{1-3}}.{suffix}"]
    plan = ft.VPPlanConfig(
        apply_modules=patterns, apply_vfsdp_modules=patterns, host_by_cpu=host
    )
    cfg = apply_vocab_parallel(
        base,
        vocab_parallel_size=2,
        vp_plan=plan,
        vocab_fsdp_plan=ft.FSDPPlanConfig(),
    )
    apply_overrides(cfg.override, cfg)
    selected = {
        name: table.selection_index
        for name, table, *_ in cfg.model.traverse(AscendVocabParallelEmbedding.Config)
    }
    assert selected == {f"layers.1.{suffix}": 1, f"layers.3.{suffix}": 0}
    assert _needs_gloo(cfg) is host
    assert (
        type(cfg.model.layers[0].engram_layer.multi_head_embedding.embedding)
        is VocabParallelEmbedding.Config
    )
    assert plan.apply_modules == patterns
    with pytest.raises(ValueError, match="matched no"):
        apply_vocab_parallel(
            base, vocab_parallel_size=2, vp_plan={"apply_modules": ["layers.*.typo"]}
        )


@pytest.mark.parametrize("host", [True, False])
def test_gloo_request_is_scoped_to_the_current_engine(host):
    from torchtitan_ascend.patches.distributed import host_cpu_backend

    cfg = hy4_flash_debugmodel()
    options = {"vocab_parallel_size": 2, "vp_plan": {"host_by_cpu": host}}
    add_override(cfg, npu_vocab_parallel_embedding, kwargs=options)
    if host:
        add_override(cfg, npu_host_vocab_optim)
        add_override(cfg, npu_host_vocab_clipper)
    apply_overrides(cfg.override, cfg)
    engine = SimpleNamespace(config=cfg, model_config=cfg.model)

    def runtime(current):
        comm = current.config.comm
        assert host_cpu_backend.needs_host_gloo(comm) is host
        assert not host_cpu_backend.needs_host_gloo(replace(comm))
        raise RuntimeError("init failed")

    wrap = host_cpu_backend._init_runtime_with_host_cpu_backend.__wrapped__
    with pytest.raises(RuntimeError, match="init failed"):
        wrap(runtime)(engine)
    assert not host_cpu_backend.needs_host_gloo(cfg.comm)
