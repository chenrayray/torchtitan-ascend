# SPDX-License-Identifier: BSD-3-Clause

"""Check the NPU adaptations on both upstream Flash-Next training fixtures."""

from dataclasses import replace

import pytest

from torchtitan.components.optim import Adam, AdamW, DistMuon
from torchtitan.config.override import apply_overrides
from torchtitan.models.qwen3_8_flash_next import (
    Qwen38FlashNextModel,
    Qwen38FlashNextMultimodalModel,
)
from torchtitan.models.qwen3_8_flash_next.gdn import SplitInProjGDN
from torchtitan_recipes.tests.models.qwen3_8_flash_next import (
    qwen38_flash_next_debugmodel,
    qwen38_flash_next_debugmodel_mm,
)

from torchtitan_ascend.overrides.common.attention.gdn import AscendInnerGDN
from torchtitan_ascend_recipes.models.qwen3_8_flash_next import (
    apply_npu_adapter,
    qwen38_flash_next_debugmodel_mm_npu,
    qwen38_flash_next_debugmodel_npu,
)


@pytest.mark.parametrize(
    "recipe, model_type, ep, tokens",
    [
        (qwen38_flash_next_debugmodel_npu, Qwen38FlashNextModel, 1, 128),
        (qwen38_flash_next_debugmodel_mm_npu, Qwen38FlashNextMultimodalModel, 2, 1024),
    ],
)
def test_flash_next_npu_recipe(recipe, model_type, ep, tokens):
    config = recipe()
    original = list(config.override.imports)
    apply_npu_adapter(config)
    assert config.override.imports == original
    apply_overrides(config.override, config)
    assert type(config.model) is model_type.Config
    assert config.parallelism.expert_parallel_degree == ep
    assert config.training.num_tokens_per_microbatch_per_dp_rank == tokens
    assert config.training.disable_accelerator_graphs
    assert not config.model.local_compile.regions
    assert config.checkpointer is None and not config.metrics.loggers

    adam, muon, adamw = config.optim.optimizer.optimizers
    assert type(adam) is Adam.Config and "ngram_embedding" in adam.pattern
    assert type(muon) is DistMuon.Config
    assert type(adamw) is AdamW.Config
    gdns = list(config.model.traverse(SplitInProjGDN.Config))
    assert len(gdns) == 6
    for fqn, gdn, *_ in gdns:
        assert isinstance(gdn.inner_attention, AscendInnerGDN.Config)
        assert f"{fqn}.in_proj.projection.weight" in muon.compute_sharding_by_fqn


@pytest.mark.parametrize(
    "recipe", [qwen38_flash_next_debugmodel, qwen38_flash_next_debugmodel_mm]
)
def test_npu_adapter_preserves_source_recipe(recipe):
    original = recipe()
    imports = list(original.override.imports)
    loggers = list(original.metrics.loggers)
    config = replace(original)

    apply_npu_adapter(config)

    assert original.metrics.loggers == loggers
    assert original.override.imports == imports
    assert not config.metrics.loggers
    assert config.override.imports != imports
