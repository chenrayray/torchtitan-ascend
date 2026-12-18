# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# TorchTitan portions retain BSD-3-Clause (see LICENSE).

"""Merge Kimi's packed visual patches on NPU.

Adapted from TorchTitan's kimi_k2_7 vision_encoder._tpool_patch_merger.
T denotes packed patches, S denotes patches in one frame, and D denotes hidden features.
"""

import spmd_types as spmd
import torch


def _tpool_patch_merger_split(
    hidden_TD: torch.Tensor,
    grids: list[list[int]],
    merge_kernel_size: tuple[int, int],
) -> torch.Tensor:
    """Keep upstream pooling and spatial merge, sharing the input split."""
    d_model = hidden_TD.shape[-1]
    kh, kw = merge_kernel_size
    merged_dim = kh * kw * d_model

    lengths = [t * h * w for t, h, w in grids]
    # The split lengths describe rank-local items, including on a DP shard.
    with spmd.local():
        chunks = hidden_TD.split(lengths, dim=0)
        merged: list[torch.Tensor] = []
        for seq, (t, h, w) in zip(chunks, grids, strict=True):
            new_h, new_w = h // kh, w // kw
            # (t, new_h, kh, new_w, kw, D) -> mean over t -> group spatial kernel.
            seq = seq.view(t, new_h, kh, new_w, kw, d_model)
            seq = seq.permute(0, 1, 3, 2, 4, 5).mean(dim=0)
            merged.append(seq.reshape(new_h * new_w, merged_dim))
        packed_merged = torch.cat(merged, dim=0)
    if spmd.is_type_checking():
        spmd.assert_type_like(packed_merged, hidden_TD)
    return packed_merged


def _tpool_patch_merger_single_frame(
    hidden_TD: torch.Tensor,
    grids: list[list[int]],
    merge_kernel_size: tuple[int, int],
) -> torch.Tensor:
    """Reorder single-frame patches into spatial blocks for the projector."""
    kh, kw = merge_kernel_size
    templates: dict[tuple[int, int], torch.Tensor] = {}
    rows: list[torch.Tensor] = []
    lengths: list[int] = []
    offsets: list[int] = []
    offset = 0

    # Grids describe this rank's patches. Annotate the completed local index.
    with spmd.no_typecheck():
        for _, h, w in grids:
            key = (h, w)
            num_patches = h * w
            template_S = templates.get(key)
            if template_S is None:
                template_S = (
                    torch.arange(num_patches, dtype=torch.long, device="cpu")
                    .view(h // kh, kh, w // kw, kw)
                    .permute(0, 2, 1, 3)
                    .reshape(-1)
                )
                templates[key] = template_S
            rows.append(template_S)
            lengths.append(num_patches)
            offsets.append(offset)
            offset += num_patches

        if offset != hidden_TD.size(0):
            raise ValueError("The packed visual grids must describe every input patch.")
        if len(rows) == 1:
            index_T = rows[0]
        else:
            offsets_T = torch.repeat_interleave(
                torch.tensor(offsets, dtype=torch.long, device="cpu"),
                torch.tensor(lengths, dtype=torch.long, device="cpu"),
                output_size=offset,
            )
            index_T = torch.cat(rows, dim=0).add_(offsets_T)
        index_T = index_T.to(hidden_TD.device)

    if spmd.is_type_checking():
        spmd.assert_type(index_T, spmd.get_local_type(hidden_TD))
    num_merged = offset // (kh * kw)
    merged_dim = kh * kw * hidden_TD.size(1)
    with spmd.local():
        return hidden_TD.index_select(0, index_T).reshape(num_merged, merged_dim)


def merge_packed_vision(
    hidden_TD: torch.Tensor,
    grids: list[list[int]],
    merge_kernel_size: tuple[int, int],
) -> torch.Tensor:
    """Merge the validated grids of the Ascend packed vision encoder."""
    if all(t == 1 for t, _, _ in grids):
        return _tpool_patch_merger_single_frame(hidden_TD, grids, merge_kernel_size)
    return _tpool_patch_merger_split(hidden_TD, grids, merge_kernel_size)
