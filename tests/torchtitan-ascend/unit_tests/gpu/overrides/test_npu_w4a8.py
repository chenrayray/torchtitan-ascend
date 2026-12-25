# SPDX-License-Identifier: BSD-3-Clause
"""Ascend 950 W4A8 grouped projection accuracy."""

import logging
import os
from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F
from torchtitan.config import derive
from torchtitan.models.common.linear import GroupedLinear

from torchtitan_ascend.device import get_device_name
from torchtitan_ascend.overrides.quantization.w4a8 import W4A8GroupedLinear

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
        pytest.skip("W4A8 requires Ascend 950")
    return torch.device("npu", local_rank)


def _assert_component_close(actual, expected, name):
    assert actual.shape == expected.shape, name
    assert actual.dtype == expected.dtype, name
    actual = actual.detach().float().flatten()
    expected = expected.detach().float().flatten()
    assert torch.isfinite(actual).all() and torch.isfinite(expected).all(), name
    reference_norm = expected.norm().item()
    assert reference_norm > 0, name
    cosine = F.cosine_similarity(actual, expected, dim=0).item()
    relative_l2 = (actual - expected).norm().item() / reference_norm
    logger.info("%s cosine=%g relative_l2=%g", name, cosine, relative_l2)
    assert cosine >= 0.95, name
    assert relative_l2 <= 0.5, name


def test_w4a8_routed_projection(npu_device):
    in_features, out_features = 128, 256
    config = GroupedLinear.Config(
        group_size=3,
        in_features=in_features,
        out_features=out_features,
        num_linears=2,
    )
    projection = derive(config, W4A8GroupedLinear.Config).build().to(device=npu_device)
    generator = torch.Generator().manual_seed(42)
    with torch.no_grad():
        projection.weight.copy_(
            torch.randn(projection.weight.shape, generator=generator) * 0.025
        )
    input_RI = (
        torch.randn(64, in_features, generator=generator)
        .to(device=npu_device, dtype=torch.bfloat16)
        .requires_grad_()
    )
    offsets_E = torch.tensor([31, 31, 64], dtype=torch.int32, device=npu_device)
    output = projection(input_RI, offsets_E)
    reference = replace(config).build().to(device=npu_device)
    with torch.no_grad():
        reference.weight.copy_(projection.weight)
    reference_input = input_RI.detach().clone().requires_grad_()
    reference_output = reference(reference_input, offsets_E)
    torch.npu.synchronize()
    assert output.shape == (64, 2, out_features) and output.dtype == torch.bfloat16
    _assert_component_close(output, reference_output, "routed projection output")
    grad_output = torch.randn(output.shape, generator=generator).to(output) * 0.02
    output.backward(grad_output)
    reference_output.backward(grad_output)
    torch.npu.synchronize()
    _assert_component_close(input_RI.grad, reference_input.grad, "input gradient")
    _assert_component_close(
        projection.weight.grad, reference.weight.grad, "weight gradient"
    )
    for expert in (0, 2):
        assert torch.count_nonzero(projection.weight.grad[expert]) > 0
    assert torch.count_nonzero(projection.weight.grad[1]) == 0
