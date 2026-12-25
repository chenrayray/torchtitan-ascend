# SPDX-License-Identifier: BSD-3-Clause

import pytest
from torchtitan.config import apply_overrides
from torchtitan.models.common.attention.kda import KDA
from torchtitan_recipes.tests.models.kimi_k3 import kimi_k3_debugmodel

from torchtitan_ascend.overrides.common.attention.kda import AscendKDAKernel, npu_kda
from torchtitan_ascend_recipes.models.kimi_k3 import (
    apply_cp_transform,
    apply_kda_cp_override,
    apply_npu_adapter,
)


@pytest.mark.parametrize("backend", ["ulysses", "kcp", "kcp_p2p"])
@pytest.mark.parametrize("concat_qkv", [False, True])
def test_cp_transform_preserves_kda_layout(backend, concat_qkv):
    base_config = kimi_k3_debugmodel()
    apply_npu_adapter(base_config, concat_qkv=concat_qkv)
    base_config.parallelism.context_parallel_degree = 2
    base_config.parallelism.data_parallel_shard_degree = 1
    base_config.parallelism.context_parallel_load_balancer = None
    base_imports = list(base_config.override.imports)
    config = apply_cp_transform(base_config, kda_cp_backend=backend)
    assert base_config.override.imports == base_imports
    apply_overrides(config.override, config)
    kda_layers = [
        layer.attention.inner_attention
        for layer in config.model.layers
        if isinstance(layer.attention, KDA.Config)
    ]
    assert kda_layers
    assert all(inner.concat_qkv is concat_qkv for inner in kda_layers)
    assert all(isinstance(inner.kernel, AscendKDAKernel.Config) for inner in kda_layers)


def test_local_kda_override_derives_kernel_without_mutating_source():
    from torchtitan.models.common.attention.kda import InnerKDA

    source = next(kimi_k3_debugmodel().model.traverse(InnerKDA.Config))[1]
    out = npu_kda(source)
    assert isinstance(out.kernel, AscendKDAKernel.Config)
    assert type(source.kernel) is not AscendKDAKernel.Config


def test_apply_kda_cp_override_is_public_and_idempotent():
    config = kimi_k3_debugmodel()
    apply_kda_cp_override(config, "kcp_p2p")
    first_imports = list(config.override.imports)
    apply_kda_cp_override(config, "kcp_p2p")
    assert config.override.imports == first_imports
    cp_targets = [
        target
        for target in config.override.imports
        if (target if isinstance(target, str) else target[0]).endswith(".npu_cp_kda")
    ]
    assert len(cp_targets) == 1
