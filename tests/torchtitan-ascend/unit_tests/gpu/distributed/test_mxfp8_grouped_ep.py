# SPDX-License-Identifier: BSD-3-Clause
"""Ascend 950 grouped MXFP8 GEMM and EP2 dispatcher tests."""

import logging
import math
import os
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torchtitan.distributed.spmd_types import set_current_spmd_mesh, set_spmd_meshes
from torchtitan.models.common.activation import SiTUGLU
from torchtitan.models.common.moe import RoutedExperts
from torchtitan.models.common.moe.token_dispatcher import (
    AllToAllTokenDispatcher,
    LocalTokenDispatcher,
)

from torchtitan_ascend.overrides.common.moe.token_dispatcher import npu_token_dispatcher
from torchtitan_ascend.overrides.quantization.mxfp8 import MXFP8_BLOCK_SIZE, MXFP8_DTYPE
from torchtitan_ascend.overrides.quantization.mxfp8.grouped import (
    AscendMXFP8GroupedLinear,
)
from torchtitan_ascend.overrides.quantization.mxfp8.linear import AscendMXFP8Linear

pytestmark = pytest.mark.npu
logger = logging.getLogger(__name__)

# T: tokens, K: top-k slots, E: experts, R: routed rows,
# D/F: expert input/hidden dimensions, I/O: projection input/output widths.
_NUM_EXPERTS = 8
_TOP_K = 2
_DIM = 128
_HIDDEN = 256


@pytest.fixture(scope="module")
def npu_device():
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        pytest.skip("requires an Ascend NPU")
    name = torch.npu.get_device_name(torch.npu.current_device())
    if not name.startswith("Ascend950"):
        pytest.skip("requires Ascend950")
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.npu.set_device(local_rank)
    return torch.device("npu", local_rank)


def _assert_relative_l2(actual, expected, *, label, limit):
    actual = actual.float()
    expected = expected.float()
    assert torch.isfinite(actual).all(), label
    error = (actual - expected).norm().item()
    ref_norm = expected.norm().item()
    logger.info("%s l2_error=%g reference_l2=%g", label, error, ref_norm)
    assert error <= limit * ref_norm + 1e-7, label


def _unpack(data, packed_scale, reduce_dim):
    assert data.dtype == MXFP8_DTYPE
    assert packed_scale.element_size() == 1 and packed_scale.size(-1) == 2
    values = data.detach().cpu().float().movedim(reduce_dim, -1)
    scale_bytes = packed_scale.detach().view(torch.uint8).cpu()
    scale = torch.exp2(scale_bytes.float() - 127)
    blocks = scale.movedim(reduce_dim, -2).flatten(-2)
    expanded = blocks.repeat_interleave(MXFP8_BLOCK_SIZE, dim=-1)
    dequantized = (values * expanded[..., : values.size(-1)]).movedim(-1, reduce_dim)
    return dequantized, blocks


def _assert_floor_scales(scales, source, reduce_dim):
    vectors = source.float().movedim(reduce_dim, -1)
    length = vectors.size(-1)
    block = MXFP8_BLOCK_SIZE
    blocks = torch.nn.functional.pad(vectors, (0, -length % block)).unflatten(
        -1, (-1, block)
    )
    maxima = blocks.abs().amax(-1)
    expected = torch.exp2(torch.floor(torch.log2(maxima)) - 8)
    torch.testing.assert_close(scales[..., : maxima.size(-1)], expected, rtol=0, atol=0)


def _mx_reference(calls, x_RI, weight_EOI, dy_RO, offsets):
    # Reuse each GEMM's actual E4M3 operands and E8M0 scales, then compute
    # the matmul and its orientation independently with CPU FP32 accumulation.
    (x_q, wt_q, xs, wts, _), (dy_q, w_q, dys, ws, _), (xt_q, g_q, xts, gs, _) = calls
    x_dequant, x_scales = _unpack(x_q, xs, 1)
    wt_dequant, wt_scales = _unpack(wt_q, wts, 1)
    dy_dequant, dy_scales = _unpack(dy_q, dys, 1)
    w_dequant, w_scales = _unpack(w_q, ws, 1)
    _assert_floor_scales(x_scales, x_RI, 1)
    _assert_floor_scales(wt_scales, weight_EOI.transpose(1, 2), 1)
    _assert_floor_scales(dy_scales, dy_RO, 1)
    _assert_floor_scales(w_scales, weight_EOI, 1)

    y_RO = torch.empty(dy_RO.shape, dtype=torch.bfloat16)
    dx_RI = torch.empty(x_RI.shape, dtype=torch.bfloat16)
    dw_EOI = torch.zeros(weight_EOI.shape, dtype=torch.bfloat16)
    start = 0
    for expert, end in enumerate(offsets):
        if start == end:
            continue
        rows = slice(start, end)
        # GroupedDynamicMxQuant reserves space for a partial scale pair per
        # expert, including empty experts, after the full pairs before start.
        pair_start = start // (2 * MXFP8_BLOCK_SIZE) + expert
        pair_end = pair_start + math.ceil((end - start) / (2 * MXFP8_BLOCK_SIZE))
        pairs = slice(pair_start, pair_end)
        xt_dequant, xt_scales = _unpack(xt_q[:, rows], xts[:, pairs], 1)
        g_dequant, g_scales = _unpack(g_q[rows], gs[pairs], 0)
        _assert_floor_scales(xt_scales, x_RI[rows].t(), 1)
        _assert_floor_scales(g_scales, dy_RO[rows], 0)
        y_RO[rows] = x_dequant[rows] @ wt_dequant[expert]
        dx_RI[rows] = dy_dequant[rows] @ w_dequant[expert]
        dw_EOI[expert] = (xt_dequant @ g_dequant).t()
        start = end
    return y_RO, dx_RI, dw_EOI


def _run_bf16(x_RI, weight_EOI, dy_RO, offsets):
    y_RO = torch.empty_like(dy_RO)
    dx_RI = torch.empty_like(x_RI)
    dw_EOI = torch.zeros_like(weight_EOI)
    start = 0
    for expert, end in enumerate(offsets):
        if start == end:
            continue
        rows = slice(start, end)
        y_RO[rows] = x_RI[rows].float() @ weight_EOI[expert].float().t()
        dx_RI[rows] = dy_RO[rows].float() @ weight_EOI[expert].float()
        dw_EOI[expert] = dy_RO[rows].float().t() @ x_RI[rows].float()
        start = end
    return y_RO, dx_RI, dw_EOI


@pytest.mark.parametrize(
    "in_features,out_features",
    [
        (512, 128),
        (128, 512),
        (512, 64),
        (512, 512),
        (5120, 1280),
        (1280, 32768),
        (5120, 512),
        (8192, 5120),
    ],
    ids=[
        "debug-wq-a",
        "debug-wq-b",
        "debug-wkv",
        "debug-wo-b",
        "stripped-wq-a",
        "stripped-wq-b",
        "stripped-wkv",
        "stripped-wo-b",
    ],
)
def test_mxfp8_dense_projection(npu_device, in_features, out_features):
    projection = (
        AscendMXFP8Linear.Config(in_features=in_features, out_features=out_features)
        .build()
        .to(device=npu_device, dtype=torch.bfloat16)
    )
    generator = torch.Generator().manual_seed(42)
    weight_OI = (
        torch.randn(out_features, in_features, generator=generator) * 0.025
    ).bfloat16()
    with torch.no_grad():
        projection.weight.copy_(weight_OI)
    input_RI = (
        torch.randn(64, in_features, generator=generator)
        .bfloat16()
        .to(npu_device)
        .requires_grad_()
    )
    dy_RO = (
        (torch.randn(64, out_features, generator=generator) * 0.02)
        .bfloat16()
        .to(npu_device)
    )
    output_RO = projection(input_RI)
    output_RO.backward(dy_RO)
    reference_input_RI = input_RI.detach().clone().requires_grad_()
    reference_weight_OI = projection.weight.detach().clone().requires_grad_()
    reference_output_RO = torch.nn.functional.linear(
        reference_input_RI, reference_weight_OI
    )
    reference_output_RO.backward(dy_RO)
    torch.npu.synchronize()
    assert output_RO.dtype == torch.bfloat16
    for name, actual, expected in (
        ("output", output_RO, reference_output_RO),
        ("dgrad", input_RI.grad, reference_input_RI.grad),
        ("wgrad", projection.weight.grad, reference_weight_OI.grad),
    ):
        _assert_relative_l2(
            actual, expected, label=f"dense {name} BF16 reference", limit=0.08
        )


@pytest.mark.parametrize(
    "in_features,out_features,num_linears",
    [
        (3584, 3072, 2),
        (3072, 3584, 1),
        (512, 256, 2),
        (256, 512, 1),
        (5120, 2304, 2),
        (2304, 5120, 1),
    ],
    ids=[
        "kimi-w13",
        "kimi-w2",
        "dsv41-debug-w13",
        "dsv41-debug-w2",
        "dsv41-stripped-w13",
        "dsv41-stripped-w2",
    ],
)
def test_mxfp8_projection(
    npu_device, monkeypatch, in_features, out_features, num_linears
):
    pytest.importorskip("torchao_ascend")
    from torchao_ascend.features.training.mxfp8 import grouped_matmul
    from torchao_ascend.ops.npu import float8_e8m0fnu

    orig_gemm = grouped_matmul._mx_grouped_matmul_kernel
    calls = []

    def record_gemm(x, weight, **kwargs):
        assert (
            kwargs["scale_dtype"] == kwargs["per_token_scale_dtype"] == float8_e8m0fnu
        )
        assert kwargs["group_list_type"] == 0
        calls.append(
            (
                x[0],
                weight[0],
                kwargs["per_token_scale"][0],
                kwargs["scale"][0],
                kwargs["group_type"],
            )
        )
        return orig_gemm(x, weight, **kwargs)

    monkeypatch.setattr(grouped_matmul, "_mx_grouped_matmul_kernel", record_gemm)
    projection = (
        AscendMXFP8GroupedLinear.Config(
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
    x_RI = torch.randn(64, in_features, generator=generator).bfloat16()
    x_RI[31:] *= 4
    input_RI = x_RI.to(npu_device).requires_grad_()
    output = projection(input_RI, offsets_E)
    expected_shape = (64, 2, out_features) if num_linears == 2 else (64, out_features)
    assert output.shape == expected_shape and output.dtype == torch.bfloat16
    dy = (torch.randn(output.shape, generator=generator) * 0.02).bfloat16()
    output.backward(dy.to(npu_device))
    torch.npu.synchronize()
    assert [call[-1] for call in calls] == [0, 0, 2]

    weight_EOI = weight.flatten(1, -2).bfloat16()
    dy_RO = dy.flatten(1)
    mx = _mx_reference(calls, x_RI, weight_EOI, dy_RO, offsets)
    bf16 = _run_bf16(x_RI, weight_EOI, dy_RO, offsets)
    actual = (
        output.detach().flatten(1).cpu(),
        input_RI.grad.cpu(),
        projection.weight.grad.flatten(1, -2).cpu(),
    )
    for name, result, mx_ref, bf16_ref in zip(
        ("output", "dgrad", "wgrad"), actual, mx, bf16, strict=True
    ):
        _assert_relative_l2(
            result, mx_ref, label=f"{name} MXFP8 dequant reference", limit=0.008
        )
        _assert_relative_l2(
            result, bf16_ref, label=f"{name} BF16 reference", limit=0.08
        )
    assert torch.count_nonzero(actual[2][1]) == 0
    assert (
        torch.count_nonzero(actual[2][0]) > 0 and torch.count_nonzero(actual[2][2]) > 0
    )

    # No decay or momentum. The unused expert's update must be exactly zero.
    torch.optim.SGD(projection.parameters(), lr=0.125).step()
    after = projection.weight.detach().cpu()
    assert torch.equal(after[1], weight[1])
    reference_update = -0.125 * mx[2].reshape_as(weight).float()
    _assert_relative_l2(
        after - weight, reference_update, label="SGD update", limit=0.008
    )


@pytest.fixture(scope="module")
def ep2_runtime(npu_device):
    if int(os.environ.get("WORLD_SIZE", "1")) != 2:
        pytest.skip("requires torchrun --standalone --nproc-per-node=2")
    if torch.npu.device_count() < 2:
        pytest.skip("requires two visible Ascend NPUs")
    dist.init_process_group("hccl", timeout=timedelta(minutes=3))
    mesh = init_device_mesh("npu", (2,), mesh_dim_names=("ep",))
    try:
        yield dist.get_rank(), mesh, npu_device
    finally:
        set_spmd_meshes(dense_mesh=mesh, sparse_mesh=None, dense_sp_enabled=False)
        dist.destroy_process_group()


def _build_experts(dispatcher, w13_E2FD, w2_EDF):
    group = AscendMXFP8GroupedLinear.Config
    experts = RoutedExperts.Config(
        w13=group(
            group_size=_NUM_EXPERTS,
            in_features=_DIM,
            out_features=_HIDDEN,
            num_linears=2,
        ),
        w2=group(group_size=_NUM_EXPERTS, in_features=_HIDDEN, out_features=_DIM),
        activation_fn=SiTUGLU.Config(beta=4.0, linear_beta=25.0),
        token_dispatcher=dispatcher,
    ).build()
    # The dispatcher runs across the HCCL group. Model construction uses the
    # same parameter layout as the post-EP shard (global config, local weight).
    experts.w13.weight = torch.nn.Parameter(w13_E2FD.clone())
    experts.w2.weight = torch.nn.Parameter(w2_EDF.clone())
    experts.token_dispatcher.init_buffer()
    return experts


def _run_experts(experts, x_TD, scores_TK, ids_TK, routing_map_TE, dy_TD):
    trace = []

    def record(_module, args, output):
        trace.append((args[0].detach(), args[1].detach(), output.detach()))

    x_TD = x_TD.clone().requires_grad_()
    scores_TK = scores_TK.clone().requires_grad_()
    handles = [
        project.register_forward_hook(record) for project in (experts.w13, experts.w2)
    ]
    try:
        output_TD = experts(x_TD, scores_TK, ids_TK, routing_map_TE)
        output_TD.backward(dy_TD)
        torch.npu.synchronize()
    finally:
        for handle in handles:
            handle.remove()
    return output_TD, x_TD.grad, scores_TK.grad, trace


@pytest.mark.multi_gpu
@pytest.mark.parametrize("empty_rank", [False, True], ids=["mixed", "empty-rank"])
@pytest.mark.parametrize("mxfp8_a2a", [False, True], ids=["bf16-a2a", "mxfp8-a2a"])
@pytest.mark.parametrize("fused_permute", [False, True], ids=["native", "fused"])
def test_mxfp8_native_dispatcher_ep2(
    ep2_runtime, empty_rank, mxfp8_a2a, fused_permute, monkeypatch
):
    rank, mesh, device = ep2_runtime
    generator = torch.Generator().manual_seed(42)
    third_expert = 2 if empty_rank else 5
    ids_TK = torch.tensor(
        [[1, 3]] * 15 + [[1, third_expert]] * 16 + [[3, third_expert]] * 17
    )[torch.randperm(48, generator=generator)]
    x_TD = torch.randn(48, _DIM, generator=generator).to(device, torch.bfloat16)
    dy_TD = torch.randn(48, _DIM, generator=generator).to(x_TD) * 0.02
    scores_TK = (
        (torch.rand(48, _TOP_K, generator=generator) + 0.1).softmax(-1).to(device)
    )
    w13_E2FD = (
        torch.randn(_NUM_EXPERTS, 2, _HIDDEN, _DIM, generator=generator).to(device)
        * 0.025
    )
    w2_EDF = (
        torch.randn(_NUM_EXPERTS, _DIM, _HIDDEN, generator=generator).to(device) * 0.025
    )

    local_tokens = slice(rank * 24, (rank + 1) * 24)
    num_local_experts = _NUM_EXPERTS // 2
    local_experts = slice(rank * num_local_experts, (rank + 1) * num_local_experts)
    routing_map_TE = torch.zeros(len(ids_TK), _NUM_EXPERTS, dtype=torch.bool).scatter_(
        1, ids_TK, True
    )
    counts_E = routing_map_TE.sum(dim=0)
    set_spmd_meshes(dense_mesh=mesh, sparse_mesh=mesh, dense_sp_enabled=False)
    dispatcher = AllToAllTokenDispatcher.Config(num_experts=_NUM_EXPERTS, top_k=_TOP_K)
    if fused_permute or mxfp8_a2a:
        dispatcher = npu_token_dispatcher(
            dispatcher, fused_permute=fused_permute, mxfp8_all_to_all=mxfp8_a2a
        )
    experts = _build_experts(
        dispatcher,
        w13_E2FD[local_experts],
        w2_EDF[local_experts],
    )
    if mxfp8_a2a:
        from torchao.prototype.moe_training.ep import a2a_combine, a2a_dispatch

        expert_grads = []

        def record_expert_grad(_module, _args, output):
            output.register_hook(expert_grads.append)

        experts.w2.register_forward_hook(record_expert_grad)
        payloads = []
        exchange = a2a_dispatch.all_to_all_single

        def record_exchange(tokens, **kwargs):
            payloads.append((tokens.dtype, tokens.size(-1)))
            return exchange(tokens, **kwargs)

        monkeypatch.setattr(a2a_dispatch, "all_to_all_single", record_exchange)
        monkeypatch.setattr(a2a_combine, "all_to_all_single", record_exchange)

    with set_current_spmd_mesh(mesh):
        out_TD, dx_TD, dscores_TK, actual_trace = _run_experts(
            experts,
            x_TD[local_tokens],
            scores_TK[local_tokens],
            ids_TK[local_tokens].to(device, torch.int32),
            routing_map_TE[local_tokens].to(device),
            dy_TD[local_tokens],
        )

    # Stable global sorting starts with rank-major rows. This fixes the order
    # of each 32-token block for the single-device weight gradient reference.
    set_spmd_meshes(dense_mesh=mesh, sparse_mesh=None, dense_sp_enabled=False)
    reference = _build_experts(
        LocalTokenDispatcher.Config(num_experts=_NUM_EXPERTS, top_k=_TOP_K),
        w13_E2FD,
        w2_EDF,
    )
    if mxfp8_a2a:
        from torchao_ascend.patches.torchao.prototype.moe_training.ep.common import (
            _npu_to_mxfp8_dim0,
        )

        assert len(expert_grads) == 1
        for tensor in (actual_trace[0][0], expert_grads[0]):
            assert type(tensor) is torch.Tensor
            assert tensor.dtype == torch.bfloat16

        fp8 = [(MXFP8_DTYPE, _DIM), (torch.uint8, _DIM // MXFP8_BLOCK_SIZE)]
        bf16 = [(torch.bfloat16, _DIM)]
        assert payloads == fp8 + bf16 + fp8 + bf16

        def round_trip(tokens_RD):
            data, scales = _npu_to_mxfp8_dim0(
                tokens_RD.contiguous(), scaling_mode="floor"
            )
            factors = torch.exp2(scales.view(torch.uint8).float() - 127)
            blocks = data.float().unflatten(-1, (-1, MXFP8_BLOCK_SIZE))
            return (blocks * factors.unsqueeze(-1)).flatten(-2).bfloat16()

        # Rowwise quantization commutes with dispatch sorting. Combine's
        # inverse exchange quantizes after routing scores have been applied.
        quantized_TD = round_trip(x_TD)
        assert not torch.equal(x_TD, quantized_TD)
        x_TD = quantized_TD

        def quantize_combine_grad(_module, _args, output):
            output.register_hook(round_trip)

        reference.w2.register_forward_hook(quantize_combine_grad)

    ref_out_TD, ref_dx_TD, ref_dscores_TK, ref_trace = _run_experts(
        reference,
        x_TD,
        scores_TK,
        ids_TK.to(device, torch.int32),
        routing_map_TE.to(device),
        dy_TD,
    )

    num_rows_before = counts_E[: local_experts.start].sum().item()
    local_offsets_E = counts_E[local_experts].cumsum(0, dtype=torch.int32)
    local_rows = slice(num_rows_before, num_rows_before + local_offsets_E[-1].item())
    label = f"rank={rank} empty_case={empty_rank}"
    logger.info("%s offsets=%s", label, local_offsets_E.tolist())
    sorted_token_rows_R = ids_TK.flatten().argsort(stable=True) // _TOP_K
    dispatch_RD = x_TD[sorted_token_rows_R[local_rows].to(device)]
    torch.testing.assert_close(actual_trace[0][0], dispatch_RD, rtol=0, atol=0)
    for name, (_, offsets_E, output), (_, _, ref_output) in zip(
        ("w13", "w2"), actual_trace, ref_trace, strict=True
    ):
        torch.testing.assert_close(offsets_E.cpu(), local_offsets_E, rtol=0, atol=0)
        _assert_relative_l2(
            output, ref_output[local_rows], label=f"{label} {name} output", limit=0.01
        )
        grad = getattr(experts, name).weight.grad
        ref_grad = getattr(reference, name).weight.grad[local_experts]
        _assert_relative_l2(
            grad, ref_grad, label=f"{label} {name} weight gradient", limit=0.01
        )
        for local_expert, count in enumerate(counts_E[local_experts].tolist()):
            assert bool(torch.count_nonzero(grad[local_expert])) == (count > 0)

    for name, actual_tensor, expected_tensor in (
        ("combine output", out_TD, ref_out_TD),
        ("input gradient", dx_TD, ref_dx_TD),
        ("routing score gradient", dscores_TK, ref_dscores_TK),
    ):
        _assert_relative_l2(
            actual_tensor,
            expected_tensor[local_tokens],
            label=f"{label} {name}",
            limit=0.01,
        )
