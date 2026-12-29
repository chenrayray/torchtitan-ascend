# SPDX-License-Identifier: BSD-3-Clause

"""Let the Flash-Next schema and FLOPs tests build models without CUDA."""

import pytest


@pytest.fixture(autouse=True)
def _flash_next_model_construction(request, monkeypatch):
    if (request.node.path.name, request.node.name) not in {
        (
            "test_qwen3_8_flash_next.py",
            "test_released_architecture_and_checkpoint_schema",
        ),
        (
            "test_qwen3_8_flash_next.py",
            "test_adapter_roundtrip_and_numeric_shard_order",
        ),
        (
            "test_flops_estimators.py",
            "test_multimodal_estimate_sums_items_and_modalities[qwen3_8_flash_next-debugmodel_mm]",
        ),
    }:
        return

    from torchtitan.models.common.attention import gdn

    # These three CPU tests never run GDN. Keep the real parameters, adapter
    # and FLOPs estimator. Calling a missing kernel still raises at runtime.
    monkeypatch.setattr(gdn, "require_attn_gym", lambda *kernels: None)
