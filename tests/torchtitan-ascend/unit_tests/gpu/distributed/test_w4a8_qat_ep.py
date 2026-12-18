# SPDX-License-Identifier: BSD-3-Clause
"""Ascend 950 W4A8 grouped matmul and stock dispatcher EP2 tests."""

import logging
import os
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torchtitan.config import derive
from torchtitan.distributed.spmd_types import set_current_spmd_mesh, set_spmd_meshes
from torchtitan.models.common.activation import SiTUGLU
from torchtitan.models.common.linear import GroupedLinear
from torchtitan.models.common.moe import RoutedExperts
from torchtitan.models.common.moe.token_dispatcher import (
    AllToAllTokenDispatcher,
    LocalTokenDispatcher,
)

from torchtitan_ascend.overrides.quantization.w4a8 import (
    W4A8GroupedLinear,
    W4A8QATTransform,
)

pytestmark = pytest.mark.npu
logger = logging.getLogger(__name__)

# T: tokens, K: top-k slots, E: experts, R: routed rows,
# D/F: expert input/hidden dimensions, I/O: projection input/output dimensions.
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


def _assert_active_gradient(gradient):
    assert gradient is not None
    assert torch.isfinite(gradient).all()
    assert torch.count_nonzero(gradient) > 0


@pytest.mark.parametrize(
    "in_features,out_features,num_linears",
    [(3584, 3072, 2), (3072, 3584, 1)],
    ids=["kimi-w13", "kimi-w2"],
)
def test_w4a8_kimi_projection(npu_device, in_features, out_features, num_linears):
    config = GroupedLinear.Config(
        group_size=3,
        in_features=in_features,
        out_features=out_features,
        num_linears=num_linears,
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
    torch.npu.synchronize()
    expected_shape = (64, 2, out_features) if num_linears == 2 else (64, out_features)
    assert output.shape == expected_shape and output.dtype == torch.bfloat16
    assert torch.isfinite(output).all()
    grad_output = torch.randn(output.shape, generator=generator).to(output) * 0.02
    output.backward(grad_output)
    torch.npu.synchronize()
    _assert_active_gradient(input_RI.grad)
    for expert in (0, 2):
        _assert_active_gradient(projection.weight.grad[expert])
    assert torch.count_nonzero(projection.weight.grad[1]) == 0
    before_OI = projection.weight[0].detach().clone()
    # No decay or momentum, so a parameter change requires a nonzero gradient.
    torch.optim.SGD(projection.parameters(), lr=0.125).step()
    assert torch.count_nonzero(projection.weight[0].detach() - before_OI) > 0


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
    config = RoutedExperts.Config(
        w13=GroupedLinear.Config(
            group_size=_NUM_EXPERTS,
            in_features=_DIM,
            out_features=_HIDDEN,
            num_linears=2,
        ),
        w2=GroupedLinear.Config(
            group_size=_NUM_EXPERTS, in_features=_HIDDEN, out_features=_DIM
        ),
        activation_fn=SiTUGLU.Config(beta=4.0, linear_beta=25.0),
        token_dispatcher=dispatcher.Config(num_experts=_NUM_EXPERTS, top_k=_TOP_K),
    )
    experts = W4A8QATTransform(include=["w13", "w2"]).transform(config).build()
    # Match grouped linear after EP sharding: local parameter, global group_size.
    experts.w13.weight = torch.nn.Parameter(w13_E2FD.clone())
    experts.w2.weight = torch.nn.Parameter(w2_EDF.clone())
    experts.token_dispatcher.init_buffer()
    return experts


def _run_experts(experts, x_TD, scores_TK, ids_TK, counts_E, dy_TD):
    trace = []

    def record_projection(_module, args, output):
        trace.append((args[0].detach(), args[1].detach(), output.detach()))

    x_TD = x_TD.clone().requires_grad_()
    scores_TK = scores_TK.clone().requires_grad_()
    handles = [
        projection.register_forward_hook(record_projection)
        for projection in (experts.w13, experts.w2)
    ]
    try:
        output_TD = experts(x_TD, scores_TK, ids_TK, counts_E)
        output_TD.backward(dy_TD)
        torch.npu.synchronize()
    finally:
        for handle in handles:
            handle.remove()
    return output_TD, x_TD.grad, scores_TK.grad, trace


def _assert_bf16_close(actual, expected, name):
    # Allow BF16 accumulation rounding with identical quantization and row order.
    torch.testing.assert_close(actual, expected, rtol=1.6e-2, atol=1e-5, msg=name)
    difference = actual.float() - expected.float()
    diff_norm = difference.norm().item()
    reference_norm = expected.float().norm().item()
    assert diff_norm <= 1e-2 * reference_norm + 1e-6, name
    logger.info(
        "%s max_abs=%g l2_error=%g reference_l2=%g",
        name,
        difference.abs().max().item() if difference.numel() else 0.0,
        diff_norm,
        reference_norm,
    )


@pytest.mark.multi_gpu
@pytest.mark.parametrize("empty_rank", [False, True], ids=["mixed", "empty-rank"])
def test_w4a8_native_dispatcher_ep2(ep2_runtime, empty_rank):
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
    counts_E = torch.bincount(ids_TK.flatten(), minlength=_NUM_EXPERTS)
    local_counts_E = torch.bincount(
        ids_TK[local_tokens].flatten(), minlength=_NUM_EXPERTS
    )
    local_ids_TK = ids_TK[local_tokens].to(device=device, dtype=torch.int32)
    set_spmd_meshes(dense_mesh=mesh, sparse_mesh=mesh, dense_sp_enabled=False)
    actual = _build_experts(
        AllToAllTokenDispatcher, w13_E2FD[local_experts], w2_EDF[local_experts]
    )
    with set_current_spmd_mesh(mesh):
        out_TD, dx_TD, dscores_TK, actual_trace = _run_experts(
            actual,
            x_TD[local_tokens],
            scores_TK[local_tokens],
            local_ids_TK,
            local_counts_E.to(device),
            dy_TD[local_tokens],
        )

    # Stable global sorting starts with rank-major rows. This matches the stock
    # dispatch and fixes the order of each MXFP8 token block for the wgrad oracle.
    set_spmd_meshes(dense_mesh=mesh, sparse_mesh=None, dense_sp_enabled=False)
    reference = _build_experts(LocalTokenDispatcher, w13_E2FD, w2_EDF)
    ref_out_TD, ref_dx_TD, ref_dscores_TK, ref_trace = _run_experts(
        reference,
        x_TD,
        scores_TK,
        ids_TK.to(device=device, dtype=torch.int32),
        counts_E.to(device),
        dy_TD,
    )

    num_rows_before = counts_E[: local_experts.start].sum().item()
    local_offsets_E = counts_E[local_experts].cumsum(0, dtype=torch.int32)
    local_rows = slice(num_rows_before, num_rows_before + local_offsets_E[-1].item())
    label = f"rank={rank} empty_receiver={empty_rank}"
    logger.info("%s offsets=%s", label, local_offsets_E.tolist())
    sorted_token_rows_R = ids_TK.flatten().argsort(stable=True) // _TOP_K
    dispatch_RD = x_TD[sorted_token_rows_R[local_rows].to(device)]
    torch.testing.assert_close(actual_trace[0][0], dispatch_RD, rtol=0, atol=0)
    for name, (_, offsets_E, output), (_, _, ref_output) in zip(
        ("w13", "w2"), actual_trace, ref_trace, strict=True
    ):
        torch.testing.assert_close(offsets_E.cpu(), local_offsets_E, rtol=0, atol=0)
        _assert_bf16_close(output, ref_output[local_rows], f"{label} {name} output")
        grad = getattr(actual, name).weight.grad
        ref_grad = getattr(reference, name).weight.grad[local_experts]
        _assert_bf16_close(grad, ref_grad, f"{label} {name} weight gradient")
        for local_expert, count in enumerate(counts_E[local_experts].tolist()):
            if count == 0:
                assert torch.count_nonzero(grad[local_expert]) == 0
            else:
                _assert_active_gradient(grad[local_expert])

    _assert_bf16_close(out_TD, ref_out_TD[local_tokens], f"{label} combine output")
    _assert_bf16_close(dx_TD, ref_dx_TD[local_tokens], f"{label} input gradient")
    _assert_bf16_close(
        dscores_TK, ref_dscores_TK[local_tokens], f"{label} routing score gradient"
    )
