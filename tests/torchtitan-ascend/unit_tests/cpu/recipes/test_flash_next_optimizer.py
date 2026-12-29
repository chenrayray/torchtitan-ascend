# SPDX-License-Identifier: BSD-3-Clause

"""Check optimizer ownership against built parameters after GDN projection changes."""

import sys
from types import SimpleNamespace

import pytest
import torch
from torchtitan.components.optim import Adam, AdamW, DistMuon, OptimizersContainer
from torchtitan.config.override import apply_overrides

from torchtitan_ascend.overrides.common.attention import gdn
from torchtitan_ascend_recipes.models.qwen3_8_flash_next import (
    qwen38_flash_next_debugmodel_mm_npu,
    qwen38_flash_next_debugmodel_npu,
)


@pytest.mark.parametrize(
    "recipe, num_gdn",
    [
        (qwen38_flash_next_debugmodel_npu, 6),
        (qwen38_flash_next_debugmodel_mm_npu, 6),
    ],
)
def test_flash_next_optimizer_ownership(recipe, num_gdn, monkeypatch):
    config = recipe()
    apply_overrides(config.override, config)
    monkeypatch.setattr(gdn, "require_device", lambda *args, **kwargs: None)
    monkeypatch.setitem(sys.modules, "fla_npu", SimpleNamespace())
    with torch.device("meta"):
        model = config.model.build()

    adam, muon, adamw = config.optim.optimizer.optimizers
    assert isinstance(adam, Adam.Config)
    assert isinstance(muon, DistMuon.Config)
    assert isinstance(adamw, AdamW.Config)

    # Exercise the trainer's first-match policy. Stale layout keys alone do
    # not fail setup when the unmatched parameters fall through to AdamW.
    claimed = set()
    table, matrices, rest = [
        set(OptimizersContainer._build_param_group(model, opt, claimed)["param_names"])
        for opt in (adam, muon, adamw)
    ]
    assert claimed == {n for n, p in model.named_parameters() if p.requires_grad}
    assert len(table) == 1 and next(iter(table)).endswith(".ngram_embedding.weight")
    assert matrices == set(muon.compute_sharding_by_fqn)
    assert (
        sum(n.endswith(".attention.in_proj.projection.weight") for n in matrices)
        == num_gdn
    )
    assert sum(n.endswith(".attention.in_proj.gates.weight") for n in rest) == num_gdn
    assert sum(n.endswith(".router.gate.weight") for n in rest) == len(
        config.model.layers
    )
