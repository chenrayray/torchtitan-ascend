# SPDX-License-Identifier: BSD-3-Clause
"""Check packed Ascend KDA short convolutions with both backward modes."""

from unittest.mock import patch

import pytest
import torch
from torchtitan.models.common.attention.kda import InnerKDA, KDAKernel

from torchtitan_ascend.overrides.common.attention.kda import npu_kda


@pytest.mark.npu
@pytest.mark.parametrize("fused_conv_silu_grad", [False, True])
def test_kda_split_and_concatenated_short_convolution(fused_conv_silu_grad):
    from fla_npu.ops import ascendc

    if not torch.npu.get_device_name().startswith("Ascend950"):
        pytest.skip("Ascend KDA short convolution requires Ascend 950")
    cfg = InnerKDA.Config(head_dim=128, conv_kernel_size=4, kernel=KDAKernel.Config())
    positions = torch.tensor([*range(5), *range(14)], device="npu", dtype=torch.int32)
    torch.manual_seed(713)
    inputs = [
        torch.randn(shape, device="npu", dtype=torch.bfloat16, requires_grad=True)
        for shape in ([(19, 256)] * 3 + [(19, 2, 128), (19, 2)] + [(256, 1, 4)] * 3)
    ]
    inputs += [
        torch.zeros(s, device="npu", requires_grad=True) for s in [(2,), (2, 128)]
    ]
    dy = torch.randn_like(inputs[3])
    results = []
    with (
        patch.object(
            ascendc, "causal_conv1d_fn", wraps=ascendc.causal_conv1d_fn
        ) as convolution,
        patch.object(
            ascendc, "causal_conv1d_bwd", wraps=ascendc.causal_conv1d_bwd
        ) as backward,
    ):
        for concat_qkv in (True, False):
            config = npu_kda(
                cfg, concat_qkv=concat_qkv, fused_conv_silu_grad=fused_conv_silu_grad
            )
            metadata = config.build_attention_metadata(positions)
            assert metadata.varlen.cu_seq_q is metadata.varlen.cu_seq_k
            assert metadata.varlen.cu_seq_q.device.type == "cpu"
            assert metadata.varlen.cu_seq_q.tolist() == [0, 5, 19]
            y = config.build()(*inputs, attention_metadata=metadata)
            results.append((y, *torch.autograd.grad(y, inputs, dy)))
    widths = [call.args[0].size(-1) for call in convolution.call_args_list]
    activations = [call.kwargs["activation"] for call in backward.call_args_list]
    assert widths == [768, 256, 256, 256]
    assert activations == [int(fused_conv_silu_grad)] * 4
    torch.testing.assert_close(results[1], results[0], rtol=2e-2, atol=2e-3)
