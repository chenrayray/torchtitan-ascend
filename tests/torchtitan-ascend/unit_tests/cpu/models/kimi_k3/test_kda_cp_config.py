# SPDX-License-Identifier: BSD-3-Clause

import pytest
from torchtitan.config import apply_overrides
from torchtitan.models.common.attention.kda import KDA
from torchtitan_recipes.tests.models.kimi_k3 import kimi_k3_debugmodel

from torchtitan_ascend_recipes.models.kimi_k3 import (
    apply_cp_transform,
    apply_npu_adapter,
)


@pytest.mark.parametrize("backend", ["ulysses", "kcp", "kcp_p2p"])
@pytest.mark.parametrize("concat_qkv", [False, True])
def test_cp_transform_preserves_kda_layout(backend, concat_qkv):
    config = kimi_k3_debugmodel()
    apply_npu_adapter(config, concat_qkv=concat_qkv)
    config.parallelism.context_parallel_degree = 2
    config.parallelism.data_parallel_shard_degree = 1
    config.parallelism.context_parallel_load_balancer = None
    config = apply_cp_transform(config, kda_cp_backend=backend)
    apply_overrides(config.override, config)
    kda_layers = [
        layer.attention.inner_attention
        for layer in config.model.layers
        if isinstance(layer.attention, KDA.Config)
    ]
    assert kda_layers
    assert all(inner.concat_qkv is concat_qkv for inner in kda_layers)
