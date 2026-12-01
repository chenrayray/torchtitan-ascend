# SPDX-License-Identifier: Apache-2.0
"""Recipe-level tests for the DSv4.1 DistMuon debug recipe.

Covers the use cases from the RFC: optimizer grouping (427 Muon params +
AdamW no-decay/decay fallback), per-parameter compute layouts, dense/expert
buckets, the conditional TP guard, and schedule round-trip through the
optimizer state dict.
"""

import dataclasses

import pytest
import torch

import torchtitan_ascend

torchtitan_ascend.setup()

from torchtitan.components.optim import AdamW, DistMuon, OptimizersContainer
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.flex_shard import BlockShard, Owned

from torchtitan_ascend.models.deepseek_v4_1 import build_model_config
from torchtitan_ascend_recipes.models.deepseek_v4_1 import (
    _build_muon_configs,
    deepseek_v4_1_debugmodel_hyper_npu,
    deepseek_v4_1_debugmodel_npu,
    npu_changes,
)


def _recipe_config(tp: int = 1, ep: int = 1):
    config = deepseek_v4_1_debugmodel_npu(tp=tp, ep=ep)
    npu_changes(config)
    return config


def test_debug_recipe_groups_params():
    """The optimizer block splits 427 Muon / 200 no-decay / 251 decay params."""
    config = _recipe_config()
    muon, no_decay, decay = config.optim.optimizer.optimizers
    assert isinstance(muon, DistMuon.Config)
    assert isinstance(no_decay, AdamW.Config)
    assert isinstance(decay, AdamW.Config)

    with torch.device("meta"):
        model = config.model.build()
    patterns = {
        "muon": muon.pattern,
        "no_decay": no_decay.pattern,
        "decay": decay.pattern,
    }
    import re

    counts = {"muon": 0, "no_decay": 0, "decay": 0}
    for name, param in model.named_parameters():
        for group, pattern in patterns.items():
            if re.search(pattern, name):
                counts[group] += 1
                break
        else:
            if param.requires_grad:
                raise AssertionError(f"unmatched parameter {name}")
    assert counts == {"muon": 427, "no_decay": 200, "decay": 251}, counts


def test_debug_recipe_muon_layouts():
    """Per-parameter compute layouts match the RFC table."""
    parallelism = ParallelismConfig()
    model = build_model_config("debugmodel", parallelism=parallelism)
    _, layouts, _ = _build_muon_configs(model, parallelism=parallelism)

    def sharding(fqn):
        return layouts[fqn].shardings_by_mesh_axis["dp_shard"]

    # fused projections: (nope, rope) block sequences per head
    for fqn in ("layers.0.attention.wq_b.weight", "layers.0.attention.wkv.weight"):
        assert sharding(fqn) == BlockShard(dim=0, block_sizes=(48, 16)), fqn
    assert sharding("layers.2.attention.compressor.wkv.weight") == BlockShard(
        dim=0, block_sizes=(48, 16)
    )
    for fqn in (
        "layers.2.attention.indexer.wq_b.weight",
        "layers.2.attention.indexer.wk.weight",
    ):
        assert sharding(fqn) == BlockShard(dim=0, block_sizes=(16, 16)), fqn
    # wo_a: one full matrix per group, no fused parts
    assert sharding("layers.0.attention.wo_a.weight") == BlockShard(
        dim=0, block_sizes=(128,)
    )
    # shared projections without head boundaries stay owned
    assert isinstance(sharding("layers.0.attention.wq_a.weight"), Owned)
    assert isinstance(
        sharding("layers.0.feed_forward.shared_experts.w13.weight"), Owned
    )


def test_debug_recipe_buckets():
    """Dense and expert buckets partition all 427 Muon FQNs."""
    parallelism = ParallelismConfig()
    model = build_model_config("debugmodel", parallelism=parallelism)
    _, layouts, buckets = _build_muon_configs(model, parallelism=parallelism)
    dense, expert = buckets
    assert dense.name == "dsv41-muon-dense"
    assert expert.name == "dsv41-muon-expert"
    assert len(dense.patterns) == 347
    assert len(expert.patterns) == 80
    all_patterns = set(dense.patterns) | set(expert.patterns)
    assert len(all_patterns) == 427
    assert not (set(dense.patterns) & set(expert.patterns))
    assert all_patterns == set(layouts.keys())


def test_tp_guard_rejects_muon_only():
    """tp>1 is rejected only when DistMuon is configured."""
    with pytest.raises(ValueError, match="tensor_parallel_degree=1"):
        deepseek_v4_1_debugmodel_npu(tp=2, ep=2)

    # a pure-AdamW variant with tp=2 must not trip the DistMuon guard
    config = deepseek_v4_1_debugmodel_npu(tp=1, ep=2)
    adamw = OptimizersContainer.Config(
        optimizers=[AdamW.Config(pattern=r".*", lr=8e-4)]
    )
    config = dataclasses.replace(
        config,
        optim=dataclasses.replace(config.optim, optimizer=adamw),
        parallelism=dataclasses.replace(
            config.parallelism,
            tensor_parallel_degree=2,
            enable_sequence_parallel=True,
        ),
    )
    assert config.parallelism.tensor_parallel_degree == 2


def test_hyper_recipe_stays_adamw():
    """The HyperParallel entrypoint stays on pure AdamW (unvalidated combo)."""
    config = deepseek_v4_1_debugmodel_hyper_npu(tp=1, ep=1)
    npu_changes(config)
    optimizers = config.optim.optimizer.optimizers
    assert len(optimizers) == 1
    assert isinstance(optimizers[0], AdamW.Config)
    assert not any(isinstance(o, DistMuon.Config) for o in optimizers)


def test_hyper_tp_guard_allows_adamw():
    """tp>1 is accepted for the Hyper entrypoint because no DistMuon runs."""
    config = deepseek_v4_1_debugmodel_hyper_npu(tp=2, ep=2)
    npu_changes(config)
    assert config.parallelism.tensor_parallel_degree == 2


def test_schedule_roundtrip_through_state_dict():
    """The schedule survives save/load and still validates on a fresh group."""
    from torchtitan.distributed.flex_shard import ComputeLayout

    from torchtitan_ascend.overrides.dist_muon import (
        _is_ns_coefficient_triple,
        AscendDistMuon,
    )

    schedule = ((3.4445, -4.7750, 2.0315),) * 8 + ((2.0, -1.5, 0.5),) * 2
    layout = ComputeLayout(
        shardings_by_mesh_axis={"dp_shard": Owned()},
        compute_dtype=torch.bfloat16,
    )
    config = AscendDistMuon.Config(
        pattern="^w$",
        bucket_configs=(),
        compute_sharding_by_fqn={"w": layout},
        lr=8e-4,
        weight_decay=0.1,
        momentum=0.95,
        nesterov=True,
        ns_steps=len(schedule),
        ns_coefficients=schedule,
        adjust_lr_fn="match_rms_adamw_dsv4",
    )

    # A checkpointed param group is a plain dict, exactly what state_dict()
    # would restore: the schedule must be hashable for the plan signature,
    # pass validation under the dsv4 allowlist mapping, and come back out
    # unchanged (the real DTensor construction lives in the distributed
    # GPU test tests/unit_tests/gpu/distributed/flex_shard/test_dist_muon.py).
    group = {
        "params": [],
        "param_names": ["w"],
        "lr": config.lr,
        "weight_decay": config.weight_decay,
        "momentum": config.momentum,
        "nesterov": config.nesterov,
        "ns_steps": config.ns_steps,
        "ns_coefficients": config.ns_coefficients,
        "adjust_lr_fn": config.adjust_lr_fn,
        "eps": 1e-7,
    }
    hash(tuple(group["ns_coefficients"]))
    assert _is_ns_coefficient_triple(group["ns_coefficients"]) is False
    holder = AscendDistMuon.__new__(AscendDistMuon)
    holder.param_groups = [group]
    holder._validate_groups()
    assert tuple(map(tuple, group["ns_coefficients"])) == schedule
    assert group["adjust_lr_fn"] == "match_rms_adamw_dsv4"
