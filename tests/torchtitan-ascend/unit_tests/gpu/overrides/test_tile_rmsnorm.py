# SPDX-License-Identifier: BSD-3-Clause
"""TileKernels RMSNorm dispatch and numerics on Ascend."""

import sys

import pytest
import torch

from torchtitan.models.common.nn_modules import RMSNorm

from torchtitan_ascend.overrides.common.norm import rmsnorm_forward
from torchtitan_ascend.overrides.common.tile_rmsnorm import npu_rmsnorm


@pytest.mark.npu
@pytest.mark.usefixtures("ascend950", "tile_kernels")
@pytest.mark.parametrize(
    ("width", "dtype", "affine", "column_stride"),
    [
        (7168, torch.bfloat16, True, 1),
        (256, torch.bfloat16, True, 2),
        (128, torch.float32, False, 1),
    ],
    ids=["short-kimi-width", "strided-other-width", "fp32-without-weight"],
)
def test_tile_rmsnorm_forward_and_backward(width, dtype, affine, column_stride):
    torch.manual_seed(713)
    config = RMSNorm.Config(normalized_shape=width, eps=3e-4, elementwise_affine=affine)
    model = npu_rmsnorm(config).build().npu().to(dtype)
    x = torch.randn(2, 17, width * column_stride, dtype=dtype, device="npu")
    x = x[..., ::column_stride].requires_grad_()
    weight = model.weight
    if weight is not None:
        torch.nn.init.normal_(weight)
    inputs = (x,) if weight is None else (x, weight)
    y = model(input=x)
    assert type(y.grad_fn).__name__ == "_TileRMSNormBackward"
    ref_weight = x.new_ones(width) if weight is None else weight
    ref = rmsnorm_forward(x.contiguous(), ref_weight, config.eps)
    dy = torch.randn_like(y)
    actual = (y, *torch.autograd.grad(y, inputs, dy))
    expected = (ref, *torch.autograd.grad(ref, inputs, dy))
    for got, want in zip(actual, expected, strict=True):
        assert got.shape == want.shape and got.dtype == want.dtype
        err = torch.linalg.vector_norm(got.float() - want.float())
        assert err < 0.01 * torch.linalg.vector_norm(want.float())
    assert type(model.eval()(x).grad_fn) is type(y.grad_fn)


def test_tile_rmsnorm_rejects_unsupported_width():
    with pytest.raises(ValueError, match="width divisible by 128"):
        npu_rmsnorm(RMSNorm.Config(normalized_shape=64)).build()


@pytest.mark.npu
@pytest.mark.usefixtures("ascend950")
def test_tile_rmsnorm_requires_tile_kernels_at_build(monkeypatch):
    monkeypatch.setitem(sys.modules, "tile_kernels", None)
    with pytest.raises(ModuleNotFoundError, match="tile_kernels"):
        npu_rmsnorm(RMSNorm.Config(normalized_shape=128)).build()


@pytest.mark.npu
@pytest.mark.usefixtures("ascend950", "tile_kernels")
def test_tile_rmsnorm_rejects_unsupported_input_dtype():
    model = npu_rmsnorm(RMSNorm.Config(normalized_shape=128)).build().npu()
    x = torch.empty(2, 128, device="npu", dtype=torch.float16)
    with pytest.raises(ValueError, match="requires BF16 or FP32 input"):
        model(x)
