# Copyright (c) Meta Platforms, Inc. and affiliates.
# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
# Adapted from TorchTitan #6217 for v0.4.0. See LICENSE-BSD-3-Clause.

"""Backport pytorch/torchtitan#6217 to the Kimi K3 packed-vision consumer."""

import spmd_types as spmd
import torch

from torchtitan_ascend.patches import patch


@patch(target="torchtitan.models.kimi_k3.model:scatter_vision_embeds", deferred=True)
def apply(original):
    def scatter_vision_embeds(inputs_embeds, *, vision_embeds, vision_positions):
        # Kimi consumes the return value. Leave v0.4.0's public in-place helper
        # intact for callers that observe writes through aliases.
        if (
            len(vision_positions) > 1
            and type(inputs_embeds) is torch.Tensor
            and type(vision_embeds) is torch.Tensor
            and inputs_embeds.device == vision_embeds.device
        ):
            rows = []
            previous_end = 0
            for _, start, count in vision_positions:
                end = start + count
                if not (previous_end <= start < end <= inputs_embeds.shape[0]):
                    break
                rows.extend(range(start, end))
                previous_end = end
            else:
                if len(rows) == vision_embeds.shape[0]:
                    indices = torch.tensor(
                        rows, dtype=torch.long, device=inputs_embeds.device
                    )
                    # Vision rows are rank-local. Keep the token partition spec
                    # at the fusion boundary, as in upstream gather_vision_embeds.
                    with spmd.local():
                        result = inputs_embeds.index_put(
                            (indices,), vision_embeds.to(inputs_embeds.dtype)
                        )
                    if spmd.is_type_checking():
                        spmd.assert_type_like(result, inputs_embeds)
                    return result

        return original(
            inputs_embeds.clone(),
            vision_embeds=vision_embeds,
            vision_positions=vision_positions,
        )

    return scatter_vision_embeds
