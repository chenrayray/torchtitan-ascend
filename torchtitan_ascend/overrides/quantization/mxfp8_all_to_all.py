# SPDX-License-Identifier: BSD-3-Clause
"""MXFP8 EP transport. N: sent rows, R: received rows, D: hidden width."""

import torch

from torchtitan_ascend.device import require_device


class _MXFP8Dequantize(torch.autograd.Function):
    """Keep MXTensor inside the exchange and BF16 on the native expert path."""

    @staticmethod
    def forward(ctx, tokens, dispatch):
        ctx.dispatch = dispatch
        # Decoding qdata and scales directly outside this Function would
        # disconnect the dispatch backward collective from the autograd graph.
        return tokens.dequantize() if dispatch else tokens

    @staticmethod
    def backward(ctx, grad):
        return (grad if ctx.dispatch else grad.dequantize()), None


class MXFP8AllToAll:
    def __init__(self):
        require_device("Ascend950", feature="MXFP8 EP AllToAll")
        import torchao_ascend  # noqa: F401 - activate TorchAO's NPU EP kernels
        from torchao.prototype.moe_training.ep import (
            a2a_combine_hp_fwd_mxfp8_bwd,
            a2a_dispatch_mxfp8_fwd_hp_bwd,
        )
        from torchao.prototype.mx_formats.config import ScaleCalculationMode

        # Match the native grouped matmul input and gradient quantization.
        self._scaling_mode = ScaleCalculationMode.FLOOR
        self._dispatch_a2a = a2a_dispatch_mxfp8_fwd_hp_bwd
        self._combine_a2a = a2a_combine_hp_fwd_mxfp8_bwd

    def dispatch(self, tokens_ND, *, group_name, output_splits, input_splits):
        received_RD = self._dispatch_a2a(
            tokens_ND.contiguous(),
            output_splits=output_splits,
            input_splits=input_splits,
            group_name=group_name,
            scaling_mode=self._scaling_mode,
        )
        return _MXFP8Dequantize.apply(received_RD, True)

    def combine(self, tokens_RD, *, group_name, output_splits, input_splits):
        return self._combine_a2a(
            _MXFP8Dequantize.apply(tokens_RD, False),
            output_splits=output_splits,
            input_splits=input_splits,
            group_name=group_name,
            scaling_mode=self._scaling_mode,
            mxfp8_bwd=True,
        )
