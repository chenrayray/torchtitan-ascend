# SPDX-License-Identifier: Apache-2.0
"""Check the Kimi fused indexer KL configuration on CPU."""

from dataclasses import replace

import pytest
from torchtitan.config.parallelism import ParallelismConfig


def test_lig_kl_requires_unweighted_teacher():
    from torchtitan_ascend.models.kimi_k3_1 import build_model_config
    from torchtitan_ascend.overrides.kimi_k3_1.lig_kl import npu_lig_kl

    model = build_model_config(
        "debugmodel", seq_len=1152, parallelism=ParallelismConfig(), multimodal=True
    )
    attention = model.layers[3].attention.inner_attention
    with pytest.raises(ValueError, match="unweighted"):
        npu_lig_kl(
            replace(attention, aux_loss=replace(attention.aux_loss, mass_weighted=True))
        )
    fused = npu_lig_kl(attention)
    assert fused.aux_loss.coeff == attention.aux_loss.coeff == 0.01
