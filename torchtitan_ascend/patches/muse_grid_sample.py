# SPDX-License-Identifier: BSD-3-Clause
"""NaViT bilinear grid_sample NPU backward workaround.

NPU ``F.grid_sample`` forward matches reference, but the stock backward can
inflate ``positional_embedding_vlm`` grads on the live Muse Spark autograd
graph (debug mm: grad_max ~512 then non-finite). Keep native aclnn forward;
replace only input-side backward with four-corner scatter-add.

Install by wrapping ``NaViTEncoder._get_pos_emb`` and temporarily redirecting
the bilinear sampler it calls (``F.grid_sample``, or fork helper
``_bilinear_grid_sample``). Coordinate meshgrid / ``legacy_spark`` stay in
upstream. Non-bilinear modes call the original method unchanged.
"""
from __future__ import annotations

from contextlib import contextmanager
from functools import wraps

import spmd_types as spmd
import torch
import torch.nn.functional as F

from torchtitan_ascend.patches import patch

# Must not go through the temporary F.grid_sample redirect (recursion).
_NATIVE_GRID_SAMPLE = F.grid_sample


class _BilinearGridSample(torch.autograd.Function):
    """Native grid_sample forward; scatter-add backward wrt input."""

    @staticmethod
    def forward(ctx, inp: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(inp, grid)
        return _NATIVE_GRID_SAMPLE(
            inp, grid, mode="bilinear", align_corners=False, padding_mode="zeros"
        )

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        # grad_out: upstream grad wrt sampled values
        # returns: grad wrt inp (pos-emb table), grad wrt grid (always 0 here)
        inp, grid = ctx.saved_tensors
        n, c, h, w = inp.shape
        # grid (x, y) is normalized to [-1, 1] (grid_sample convention).
        # Convert to continuous indices on the HxW table (align_corners=False):
        #   x=-1 -> left edge, x=+1 -> right edge; same for y vs h.
        x = grid[..., 0].float()
        y = grid[..., 1].float()
        ix = ((x + 1) * w - 1) / 2
        iy = ((y + 1) * h - 1) / 2
        # Split into integer corner and fractional weights in [0, 1].
        ix0, iy0 = ix.floor(), iy.floor()
        wx1, wy1 = ix - ix0, iy - iy0  # distance to right / bottom
        wx0, wy0 = 1 - wx1, 1 - wy1  # distance to left / top

        go = grad_out.reshape(n, c, -1)
        d_in = torch.zeros_like(inp).reshape(n, c, -1)
        # for each corner: d_in[corner] += grad_out * weight  (scatter-add)
        for iy_s, ix_s, wgt in (
            (iy0, ix0, wy0 * wx0),  # top-left
            (iy0, ix0 + 1, wy0 * wx1),  # top-right
            (iy0 + 1, ix0, wy1 * wx0),  # bottom-left
            (iy0 + 1, ix0 + 1, wy1 * wx1),  # bottom-right
        ):
            # zeros padding: out-of-bounds corners contribute 0
            valid = (iy_s >= 0) & (iy_s <= h - 1) & (ix_s >= 0) & (ix_s <= w - 1)
            iy_c = iy_s.clamp(0, h - 1).long()
            ix_c = ix_s.clamp(0, w - 1).long()
            idx = (iy_c * w + ix_c).reshape(n, 1, -1).expand(n, c, -1)
            src = go * (wgt.reshape(n, 1, -1) * valid.reshape(n, 1, -1))
            d_in.scatter_add_(2, idx, src.to(d_in.dtype))
        d_in = d_in.reshape(n, c, h, w)
        # Sampling grid is fixed from image shape; no grad on grid.
        return d_in, torch.zeros_like(grid)


spmd.register_local_autograd_function(_BilinearGridSample)


def _grid_sample_bilinear(inp: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
    return _BilinearGridSample.apply(inp, grid)


@contextmanager
def _redirect_bilinear_samplers():
    """Redirect F.grid_sample / optional fork helper to the hybrid Function."""
    import torchtitan.models.muse_spark.vision_encoder as ve

    old_f = F.grid_sample
    had_helper = hasattr(ve, "_bilinear_grid_sample")
    old_helper = ve._bilinear_grid_sample if had_helper else None

    def _f_grid_sample(
        input: torch.Tensor,
        grid: torch.Tensor,
        mode: str = "bilinear",
        padding_mode: str = "zeros",
        align_corners: bool | None = None,
        **kwargs,
    ):
        if mode == "bilinear":
            return _grid_sample_bilinear(input, grid)
        return old_f(
            input,
            grid,
            mode=mode,
            padding_mode=padding_mode,
            align_corners=align_corners,
            **kwargs,
        )

    F.grid_sample = _f_grid_sample
    if had_helper:
        ve._bilinear_grid_sample = _grid_sample_bilinear
    try:
        yield
    finally:
        F.grid_sample = old_f
        if had_helper:
            ve._bilinear_grid_sample = old_helper


@patch(
    target="torchtitan.models.muse_spark.vision_encoder:NaViTEncoder._get_pos_emb",
    kind="wrap",
    deferred=True,
)
def get_pos_emb(original):
    @wraps(original)
    def _get_pos_emb(self, grid_h, grid_w, device):
        if getattr(self, "grid_sample_mode", "bilinear") != "bilinear":
            return original(self, grid_h, grid_w, device)
        with _redirect_bilinear_samplers():
            return original(self, grid_h, grid_w, device)

    return _get_pos_emb
