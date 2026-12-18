# SPDX-License-Identifier: BSD-3-Clause
"""Recipe-level tests for the DSv4.1 DistMuon debug recipe.

Covers the optimizer grouping (427 Muon params + AdamW no-decay/decay
fallback) and the conditional TP guard from the RFC.
"""

import dataclasses

import pytest
import torch

import torchtitan_ascend

torchtitan_ascend.setup()

from torchtitan.components.optim import AdamW, DistMuon, OptimizersContainer

from torchtitan_ascend_recipes.models.deepseek_v4_1 import (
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
