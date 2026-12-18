# SPDX-License-Identifier: BSD-3-Clause
"""Ascend 950 HIF8 dense and grouped projection accuracy."""

import logging
import os

import pytest
import torch
import torch.nn.functional as F

from torchtitan_ascend.device import get_device_name
from torchtitan_ascend.overrides.quantization.hif8 import (
    AscendHIF8GroupedLinear,
    AscendHIF8Linear,
)

pytestmark = pytest.mark.npu
logger = logging.getLogger(__name__)

# E: experts, R: routed rows, I/O: projection input/output widths.


@pytest.fixture(scope="module")
def npu_device():
    if not hasattr(torch, "npu"):
        pytest.importorskip("torch_npu", reason="requires torch_npu and Ascend 950")
    if not torch.npu.is_available():
        pytest.skip("requires an available Ascend NPU")
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.npu.set_device(local_rank)
    if not get_device_name().startswith("Ascend950"):
        pytest.skip("HIF8 requires Ascend 950")
    return torch.device("npu", local_rank)


def _assert_bf16_reference(actual, expected, *, label):
    actual = actual.detach().float().flatten()
    expected = expected.detach().float().flatten()
    assert bool(torch.isfinite(actual).all()), label
    cosine = F.cosine_similarity(actual, expected, dim=0).item()
    nrmse = ((actual - expected).norm() / expected.norm()).item()
    logger.info("%s cosine=%g nrmse=%g", label, cosine, nrmse)
    # Match the backend's 15/15/224 component bounds, not convergence criteria.
    assert cosine >= 0.997, label
    assert nrmse <= 0.09, label


def test_hif8_dense_projection(npu_device):
    in_features, out_features = 128, 512
    input_dtype = torch.bfloat16
    projection = (
        AscendHIF8Linear.Config(in_features=in_features, out_features=out_features)
        .build()
        .to(device=npu_device)
    )
    generator = torch.Generator().manual_seed(42)
    weight_OI = torch.randn(out_features, in_features, generator=generator) * 0.025
    with torch.no_grad():
        projection.weight.copy_(weight_OI)
    input_RI = (
        torch.randn(64, in_features, generator=generator)
        .to(device=npu_device, dtype=input_dtype)
        .requires_grad_()
    )
    dy_RO = (torch.randn(64, out_features, generator=generator) * 0.02).to(input_RI)
    output_RO = projection(input_RI)
    output_RO.backward(dy_RO)

    reference_input_RI = input_RI.detach().clone().requires_grad_()
    reference_weight_OI = projection.weight.detach().clone().requires_grad_()
    reference_output_RO = F.linear(
        reference_input_RI.to(torch.bfloat16), reference_weight_OI.to(torch.bfloat16)
    ).to(input_dtype)
    reference_output_RO.backward(dy_RO)
    torch.npu.synchronize()
    assert output_RO.shape == (64, out_features)
    assert output_RO.dtype == input_RI.grad.dtype == input_dtype
    assert projection.weight.dtype == projection.weight.grad.dtype == torch.float32
    for name, actual, expected in (
        ("output", output_RO, reference_output_RO),
        ("dgrad", input_RI.grad, reference_input_RI.grad),
        ("wgrad", projection.weight.grad, reference_weight_OI.grad),
    ):
        _assert_bf16_reference(actual, expected, label=f"dense {name}")


def test_hif8_grouped_projection(npu_device):
    in_features, out_features, num_linears = 512, 256, 2
    dtype = torch.bfloat16
    projection = (
        AscendHIF8GroupedLinear.Config(
            group_size=3,
            in_features=in_features,
            out_features=out_features,
            num_linears=num_linears,
        )
        .build()
        .to(device=npu_device)
    )
    generator = torch.Generator().manual_seed(42)
    weight = torch.randn(projection.weight.shape, generator=generator) * 0.025
    with torch.no_grad():
        projection.weight.copy_(weight)
    offsets = [31, 31, 64]
    offsets_E = torch.tensor(offsets, dtype=torch.int32, device=npu_device)
    input_RI = (
        torch.randn(64, in_features, generator=generator)
        .to(device=npu_device, dtype=dtype)
        .requires_grad_()
    )
    output = projection(input_RI, offsets_E)
    expected_shape = (64, 2, out_features)
    assert output.shape == expected_shape and output.dtype == dtype
    dy = (torch.randn(output.shape, generator=generator) * 0.02).to(output)
    output.backward(dy)

    reference_input_RI = input_RI.detach().clone().requires_grad_()
    reference_weight = projection.weight.detach().clone().requires_grad_()
    reference_weight_EOI = reference_weight.flatten(1, -2).to(torch.bfloat16)
    pieces = []
    start = 0
    for expert, end in enumerate(offsets):
        pieces.append(
            F.linear(
                reference_input_RI[start:end].to(torch.bfloat16),
                reference_weight_EOI[expert],
            )
        )
        start = end
    reference_output = torch.cat(pieces).reshape(expected_shape).to(dtype)
    reference_output.backward(dy)
    torch.npu.synchronize()
    assert input_RI.grad.dtype == dtype
    assert projection.weight.dtype == projection.weight.grad.dtype == torch.float32
    for name, actual, expected in (
        ("output", output, reference_output),
        ("dgrad", input_RI.grad, reference_input_RI.grad),
        ("wgrad", projection.weight.grad, reference_weight.grad),
    ):
        _assert_bf16_reference(actual, expected, label=f"grouped {name}")
    assert torch.count_nonzero(projection.weight.grad[1]).item() == 0
    assert torch.count_nonzero(projection.weight.grad[0]).item() > 0
    assert torch.count_nonzero(projection.weight.grad[2]).item() > 0
