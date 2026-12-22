# SPDX-License-Identifier: BSD-3-Clause
"""Composition rules for Ascend quantization transforms."""

from torchtitan.config.transform import (
    AsyncTensorParallelTransform,
    LoRATransform,
    ModelConfigTransform,
    TransformRelations,
)


class AscendQuantizationTransform(ModelConfigTransform):
    """Quantize before LoRA wraps targets and freezes other projections."""

    @classmethod
    def contribute_relations(cls, relations: TransformRelations) -> None:
        relations.add_precedence(before=cls, after=LoRATransform)


class AscendLinearQuantizationTransform(AscendQuantizationTransform):
    """Async TP only converts stock TP owners and would skip quantized ones."""

    @classmethod
    def contribute_relations(cls, relations: TransformRelations) -> None:
        super().contribute_relations(relations)
        relations.add_conflict(cls, AsyncTensorParallelTransform)
