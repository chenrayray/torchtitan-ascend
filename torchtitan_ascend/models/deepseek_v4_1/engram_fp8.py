# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2023 DeepSeek
# Ported from the DeepSeek-V4.1-Flash reference inference code. See LICENSE.

"""FP8 E4M3 + UE8M0 block quantization matching the V4.1 inference kernel.

The storage format is ``float8_e4m3fn`` weights with per-32-element UE8M0
(power-of-two) scales, plus the training-side row STE: forward is the exact
dequantized value, backward is identity.
"""

from __future__ import annotations

import torch

FP8_MAX = 448.0
FP8_MIN = -448.0
FP8_AMAX_FLOOR = 1e-4
BLOCK_SIZE = 32

E4M3_DTYPE = torch.float8_e4m3fn
UE8M0_DTYPE = torch.float8_e8m0fnu


def ue8m0_scale(amax: torch.Tensor) -> torch.Tensor:
    """``2^ceil(log2(amax / 448))``: the power-of-two (UE8M0) block scale."""
    a = amax.float().clamp_min(FP8_AMAX_FLOOR)
    return torch.exp2(torch.ceil(torch.log2(a / FP8_MAX)))


def block_amax(x: torch.Tensor, block_size: int = BLOCK_SIZE) -> torch.Tensor:
    """``amax(|x|)`` per block along the last dim, floored at 1e-4 (kernel parity)."""
    a = x.float().abs().unflatten(-1, (-1, block_size)).amax(-1)
    return a.clamp_min(FP8_AMAX_FLOOR)


def cast_e4m3(x: torch.Tensor) -> torch.Tensor:
    """Cast clamped fp32 values onto the E4M3 grid, returned as fp32 values.

    Native ``float8_e4m3fn`` round-trip only: backends without it fail
    loudly rather than silently compute different numerics.
    """
    try:
        return x.to(E4M3_DTYPE).to(torch.float32)
    except torch.OutOfMemoryError:
        # OOM is a runtime condition, not a capability verdict
        raise
    except (RuntimeError, TypeError) as exc:
        # blame missing fp8 only when the cast itself fails: a minimal
        # same-device probe; any other error re-raises untouched
        try:
            torch.zeros((), device=x.device).to(E4M3_DTYPE).to(torch.float32)
        except torch.OutOfMemoryError:
            # the probe is starved too: surface the OOM, keep the original
            # error in its context chain
            raise
        except (RuntimeError, TypeError):
            raise RuntimeError(
                f"the engram fp8 STE requires a native {E4M3_DTYPE} round-trip "
                f"on {x.device}, which this backend does not provide"
            ) from exc
        raise


def _quant_dequant(x: torch.Tensor, block_size: int) -> torch.Tensor:
    """Quantize-then-dequantize the last dim in 32-blocks (fp32 result)."""
    xf = x.float()
    scale = ue8m0_scale(xf.abs().unflatten(-1, (-1, block_size)).amax(-1))
    blocks = xf.unflatten(-1, (-1, block_size)) / scale.unsqueeze(-1)
    q = cast_e4m3(blocks.clamp(FP8_MIN, FP8_MAX))
    return (q * scale.unsqueeze(-1)).flatten(-2)


class FP8RowSTE(torch.autograd.Function):
    """STE for E4M3/UE8M0 block quantization: exact-dequant forward, identity backward."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, block_size: int) -> torch.Tensor:
        return _quant_dequant(x, block_size).to(x.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return grad_output, None


def fp8_row_ste(x: torch.Tensor, block_size: int = BLOCK_SIZE) -> torch.Tensor:
    """STE round-trip of the last dim in 32-element blocks (see FP8RowSTE)."""
    return FP8RowSTE.apply(x, block_size)


def quantize_rows(
    weight: torch.Tensor, block_size: int = BLOCK_SIZE
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a master table ``[rows, head_dim]`` into checkpoint storage:
    ``(weight_fp8, scale [rows, head_dim // block_size])``."""
    w = weight.float()
    scale = ue8m0_scale(w.abs().unflatten(-1, (-1, block_size)).amax(-1))
    blocks = (w.unflatten(-1, (-1, block_size)) / scale.unsqueeze(-1)).clamp(
        FP8_MIN, FP8_MAX
    )
    q = blocks.flatten(-2).to(E4M3_DTYPE)
    return q, scale.to(UE8M0_DTYPE)


def dequantize_rows(
    weight_fp8: torch.Tensor, scale: torch.Tensor, block_size: int = BLOCK_SIZE
) -> torch.Tensor:
    """``ParallelEngramEmbedding``'s dequant path: fold the fp8 storage into
    a bf16 master (use when continuing training from the released tables)."""
    values = weight_fp8.to(torch.float32).unflatten(-1, (-1, block_size))
    return (
        (values * scale.to(torch.float32).unsqueeze(-1)).flatten(-2).to(torch.bfloat16)
    )


__all__ = [
    "BLOCK_SIZE",
    "FP8RowSTE",
    "block_amax",
    "cast_e4m3",
    "dequantize_rows",
    "fp8_row_ste",
    "quantize_rows",
    "ue8m0_scale",
]
