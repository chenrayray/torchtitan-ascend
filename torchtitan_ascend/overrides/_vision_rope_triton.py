# SPDX-License-Identifier: BSD-3-Clause
"""Fused FP32 interleaved RoPE with strided inputs and broadcast coefficients."""

import torch
import triton
import triton.language as tl


@triton.jit
def _rotate(
    X,
    Coeff,
    Out,
    T,
    H: tl.constexpr,
    D: tl.constexpr,
    XS0: tl.constexpr,
    XS1: tl.constexpr,
    XS2: tl.constexpr,
    CS0: tl.constexpr,
    CS1: tl.constexpr,
    CS2: tl.constexpr,
    INVERSE: tl.constexpr,
    WIDE: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    t_block = tl.program_id(0)
    h = tl.program_id(1)
    c = tl.arange(0, BLOCK_D)
    if WIDE:
        t_block = t_block.to(tl.int64)
        h = h.to(tl.int64)
        c = c.to(tl.int64)
    t = t_block * BLOCK_T + tl.arange(0, BLOCK_T)
    mask = t[:, None] < T
    if D % BLOCK_D:
        mask = mask & (c[None, :] < D)
    raw = tl.load(X + t[:, None] * XS0 + h * XS1 + c[None, :] * XS2, mask, other=0)
    phase_c = c if CS2 == 2 else (c // 2) * CS2 + c % 2
    phase = tl.load(
        Coeff + t[:, None] * CS0 + h * CS1 + phase_c[None, :], mask, other=0
    )
    even, odd = tl.split(raw.to(tl.float32).reshape(BLOCK_T, BLOCK_D // 2, 2))
    cosine, sine = tl.split(phase.reshape(BLOCK_T, BLOCK_D // 2, 2))
    if INVERSE:
        sine = -sine
    re = even * cosine - odd * sine
    im = odd * cosine + even * sine
    value = tl.join(re, im).reshape(BLOCK_T, BLOCK_D)
    if Out.dtype.element_ty != tl.float32:
        value = value.to(Out.dtype.element_ty, fp_downcast_rounding="rtne")
    tl.store(
        Out + (t[:, None] * H + h) * D + c[None, :],
        value,
        mask,
    )


def rotate(x, coeff, inverse):
    t, h, d = x.shape
    out = torch.empty((t, h, d), device=x.device, dtype=x.dtype)
    if not x.numel():
        return out

    if x.is_neg():
        x = x.resolve_neg()
    import torch_npu

    # Blocked NPU formats hide physical tiles from torch.stride().
    if torch_npu.get_npu_format(x) not in (torch_npu.Format.ND, torch_npu.Format.NCHW):
        x = torch_npu.npu_format_cast(x, torch_npu.Format.ND)
    xs0, xs1, xs2 = x.stride()
    # Missing and singleton broadcast dimensions use stride zero.
    cs0 = coeff.stride(-4) if coeff.ndim >= 4 and coeff.size(-4) != 1 else 0
    cs1 = coeff.stride(-3) if coeff.ndim >= 3 and coeff.size(-3) != 1 else 0
    cs2 = coeff.stride(-2) if coeff.ndim >= 2 and coeff.size(-2) != 1 else 0
    x_offset = (t - 1) * xs0 + (h - 1) * xs1 + (d - 1) * xs2
    coeff_offset = (t - 1) * cs0 + (h - 1) * cs1 + (d // 2 - 1) * cs2 + 1
    wide = max(t * h * d, x_offset, coeff_offset) >= 2**31
    block_d = triton.next_power_of_2(d)
    # Keep a full head in each tile so channel tiles never share an output row.
    block_t = min(64, max(1, 8192 // block_d))
    grid = (triton.cdiv(t, block_t), h)
    _rotate[grid](
        x,
        coeff,
        out,
        t,
        h,
        d,
        xs0,
        xs1,
        xs2,
        cs0,
        cs1,
        cs2,
        inverse,
        wide,
        block_t,
        block_d,
        enable_fp_fusion=False,
    )
    return out
