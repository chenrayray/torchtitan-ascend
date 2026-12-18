# SPDX-License-Identifier: BSD-3-Clause
"""Real NPU Compressor output/gradient and scratch-lifetime checks.

Run with ``pytest --noconftest`` on
``tests/torchtitan-ascend/unit_tests/gpu/models/deepseek_v4_1/test_compressor.py``.
No-device runs skip; missing training operators on available hardware fail.
These checks do not
establish training-quality equivalence. T = tokens, D = hidden, K = head dim.
"""

import copy
import importlib.util

import pytest
import torch

pytestmark = pytest.mark.npu


@pytest.fixture(scope="module")
def npu_device():
    if importlib.util.find_spec("torch_npu") is None:
        pytest.skip("torch_npu and Ascend hardware are unavailable")
    import torch_npu  # noqa: F401

    if not torch.npu.is_available():
        pytest.skip("Ascend hardware is unavailable")
    torch.npu.set_device(0)
    from torchtitan_ascend.device import get_device_name

    if not get_device_name().startswith(("Ascend910B", "Ascend950")):
        pytest.skip("CANN Compressor training tests require Ascend 910B/950")
    from cann_ops_transformer.ops import compressor

    assert callable(compressor)
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        yield torch.device("npu:0")
    finally:
        torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)


def _config(ratio, *, source=True):
    from torchtitan.models.common.linear import Linear
    from torchtitan.models.common.nn_modules import RMSNorm
    from torchtitan.models.common.rope import ComplexRoPE

    from torchtitan_ascend.models.deepseek_v4_1.compressor import Compressor

    projection = Linear.Config(
        in_features=5120, out_features=512, inplace_wgrad_accum=False
    )
    return Compressor.Config(
        compress_ratio=ratio,
        head_dim=512,
        rope_head_dim=64,
        is_source=source,
        wkv=projection if source else None,
        wgate=copy.deepcopy(projection) if source and ratio > 1 else None,
        norm=RMSNorm.Config(normalized_shape=512, eps=1e-6) if source else None,
        rope=ComplexRoPE.Config(dim=64, max_context_length=8192) if source else None,
    )


def _models(ratio, device):
    from torchtitan_ascend.overrides.common.norm import npu_rmsnorm
    from torchtitan_ascend.overrides.common.rope import npu_real_cache_rope
    from torchtitan_ascend.overrides.deepseek_v4_1.compressor import npu_compressor

    config = _config(ratio)
    native_config = copy.deepcopy(config)
    native_config.norm = npu_rmsnorm(native_config.norm)
    native_config.rope = npu_real_cache_rope(native_config.rope)
    native = native_config.build()
    generator = torch.Generator().manual_seed(417)
    with torch.no_grad():
        for name, parameter in native.named_parameters():
            values = (
                0.8 + 0.4 * torch.rand(parameter.shape, generator=generator)
                if name == "norm.weight"
                else 0.02 * torch.randn(parameter.shape, generator=generator)
            )
            parameter.copy_(values)
    fused = npu_compressor(config).build()
    fused.load_state_dict(native.state_dict(), strict=True)
    assert set(native.state_dict()) == set(fused.state_dict())
    for model in (native, fused):
        model.to(device).train()
        assert all(p.dtype == torch.float32 for p in model.parameters())
    return native, fused


def _inputs(ratio, layout, dtype, with_positions, device):
    lengths = {
        "plain": [3 * ratio],
        "full_context": [4096],
        "packed_tail": [2 * ratio + 1, ratio + max(1, ratio // 2)],
        "packed_short": [ratio - 1, 2 * ratio + 1, ratio],
        "all_short": [ratio - 1, ratio - 1, 1],
    }[layout]
    generator = torch.Generator().manual_seed(431)
    x_TD = torch.randn(sum(lengths), 5120, generator=generator).to(device, dtype)
    cu_seqlens = (
        torch.tensor([0, *lengths], dtype=torch.int32, device=device).cumsum(
            0, dtype=torch.int32
        )
        if layout not in ("plain", "full_context")
        else None
    )
    positions_T = (
        torch.cat([torch.arange(length) + 7 for length in lengths]).to(device)
        if with_positions
        else None
    )
    return x_TD, positions_T, cu_seqlens


def _run(model, inputs, *, repeats=1, recompute=False, cotangent_offset=0):
    import torch_remat as remat

    from torchtitan_ascend.overrides.deepseek_v4_1.compressor import (
        AscendCompressor,
        npu_compressor,
    )

    x_TD, positions_T, cu_seqlens = inputs
    reuse_config = _config(model.compress_ratio, source=False)
    if isinstance(model, AscendCompressor):
        reuse_config = npu_compressor(reuse_config)
    reuse = reuse_config.build()
    assert not dict(reuse.named_parameters())

    def forward(value_TD):
        return model(value_TD, positions_T, cu_seqlens)

    if recompute:
        model.configure_remat_regions(save_patterns=(), recompute_patterns=("*",))
        forward = remat.checkpoint(region_name="compressor_npu_test")(forward)
    leaves, outputs, cotangents = [], [], []
    for index in range(repeats):
        generator = torch.Generator().manual_seed(567 + cotangent_offset + index)
        value_TD = (x_TD + index * 0.125).detach().requires_grad_()
        leaves.append(value_TD)
        with torch.autocast(device_type="npu", dtype=x_TD.dtype):
            cmp_k, latent = forward(value_TD)
            shared, shared_latent = reuse(value_TD, positions_T, cu_seqlens, cmp_k)
        assert shared is cmp_k and shared_latent is None
        # A separate reuse cotangent must reach the source input and parameters.
        for output in (cmp_k, latent, shared):
            outputs.append(output)
            cotangents.append(
                torch.randn(output.shape, generator=generator).to(
                    output.device, output.dtype
                )
            )
    parameters = tuple(model.parameters())
    gradients = (
        torch.autograd.grad(outputs, (*leaves, *parameters), cotangents)
        if outputs[0].requires_grad
        else (None,) * (len(leaves) + len(parameters))
    )
    return tuple(output.detach() for output in outputs), gradients


def _compare(actual, expected, *, exact=False):
    for index, (got_tensors, want_tensors) in enumerate(
        zip(actual, expected, strict=True)
    ):
        limit = 0.02 if index == 0 else 0.05
        for got, want in zip(got_tensors, want_tensors, strict=True):
            if got is None or want is None:
                assert got is want
                continue
            assert got.shape == want.shape and got.dtype == want.dtype
            got, want = got.detach().cpu().double(), want.detach().cpu().double()
            assert torch.isfinite(got).all() and torch.isfinite(want).all()
            if exact:
                torch.testing.assert_close(got, want, rtol=0, atol=0)
            if got.numel():
                error = got - want
                assert error.norm() <= limit * (want.norm() + 1e-5)
                assert error.abs().max() <= 0.2 * want.square().mean().sqrt() + 1e-5


@pytest.mark.parametrize(
    "ratio,layout,dtype,with_positions",
    [
        (1, "packed_tail", torch.bfloat16, True),
        (2, "full_context", torch.bfloat16, True),
        (4, "packed_tail", torch.bfloat16, False),
        (4, "packed_short", torch.bfloat16, True),
        (4, "all_short", torch.bfloat16, False),
        (128, "packed_short", torch.bfloat16, True),
        (4, "plain", torch.float16, True),
    ],
    ids=lambda value: str(value).removeprefix("torch."),
)
def test_compressor_numerics(npu_device, ratio, layout, dtype, with_positions):
    native, fused = _models(ratio, npu_device)
    inputs = _inputs(ratio, layout, dtype, with_positions, npu_device)
    _compare(_run(fused, inputs), _run(native, inputs), exact=ratio == 1)


def test_compressor_remat_lifecycle(npu_device, monkeypatch):
    from torchtitan_ascend.overrides.deepseek_v4_1.compressor import npu_compressor

    _, fused = _models(4, npu_device)
    independent = npu_compressor(_config(4)).build().to(npu_device)
    independent.load_state_dict(fused.state_dict(), strict=True)
    inputs = _inputs(4, "packed_short", torch.bfloat16, True, npu_device)
    pool, calls = fused._pool, []

    def counted_pool(*args):
        calls.append(None)
        return pool(*args)

    monkeypatch.setattr(fused, "_pool", counted_pool)
    actual = _run(fused, inputs, repeats=2, recompute=True)
    assert len(calls) == 4
    # Complete each reference backward before the next forward reuses scratch.
    first = _run(independent, inputs)
    second = _run(independent, (inputs[0] + 0.125, *inputs[1:]), cotangent_offset=1)
    expected_gradients = (
        first[1][:1]
        + second[1][:1]
        + tuple(a + b for a, b in zip(first[1][1:], second[1][1:], strict=True))
    )
    _compare(actual, (first[0] + second[0], expected_gradients), exact=True)
