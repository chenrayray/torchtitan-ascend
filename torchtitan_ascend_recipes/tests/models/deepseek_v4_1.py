# SPDX-License-Identifier: BSD-3-Clause
"""Small decoder specification shared by the V4.1 CPU and NPU vision tests."""

from dataclasses import replace

from torchtitan_ascend.models.deepseek_v4_1.flavors import _debug_spec, _stripped_spec
from torchtitan_ascend.models.deepseek_v4_1.spec import V41Spec


def vision_test_spec(
    *, max_context_length: int, enable_engram: bool = False
) -> V41Spec:
    topology = _stripped_spec()
    return replace(
        _debug_spec(num_experts=topology.num_experts),
        n_layers=topology.n_layers,
        top_k=topology.top_k,
        vocab_size=2048,
        max_context_length=max_context_length,
        compress_ratios=topology.compress_ratios,
        kv_source_layers=topology.kv_source_layers,
        index_source_layers=topology.index_source_layers,
        candidate_source_layer=topology.candidate_source_layer,
        engram_layer_ids=(1,) if enable_engram else (),
        # The A2 test environment cannot cast the embedding rows to FP8.
        engram_fp8_embed=False,
    )
