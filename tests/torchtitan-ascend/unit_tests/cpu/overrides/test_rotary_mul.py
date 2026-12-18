# SPDX-License-Identifier: BSD-3-Clause
"""CPU contracts for the vision-only FP32 interleaved RoPE route."""


def test_fusion_selects_packed_vision_rope_without_global_rebinding():
    from torchtitan.config import apply_overrides
    from torchtitan.models.kimi_k2_7 import vision_encoder

    from torchtitan_ascend.overrides.kimi_k3 import packed_vision_attention as packed
    from torchtitan_ascend.overrides.tile_rotary_mul import TileVisionRoPE
    from torchtitan_ascend_recipes.models.kimi_k3 import (
        apply_npu_fusion,
        kimi_k3_debugmodel_npu,
    )

    original = vision_encoder.ComplexRoPE
    config = kimi_k3_debugmodel_npu()
    original_encoder = config.model.vision_encoder
    apply_npu_fusion(config)
    assert vision_encoder.ComplexRoPE is original
    apply_overrides(config.override, config)
    encoder = config.model.vision_encoder
    assert isinstance(encoder, packed.AscendPackedKimiVisionEncoder.Config)
    assert encoder.fused_rope_apply is TileVisionRoPE.apply_rotary_emb
    assert original_encoder is not encoder
    assert vision_encoder.ComplexRoPE is original
