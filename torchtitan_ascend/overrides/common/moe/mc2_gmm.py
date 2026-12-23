# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""MC2 fused matmuls and optional dedicated ProcessGroup isolation.

P denotes EP ranks, E global experts and e local experts.
"""

from __future__ import annotations

import logging
from typing import NamedTuple
from weakref import WeakKeyDictionary, WeakSet

import torch
import spmd_types as spmd  # usort: skip  # must import after torch on NPU
import torch.distributed as dist
from torch._subclasses.fake_tensor import FakeTensor
from torch.distributed import _functional_collectives as funcol
from torch.distributed.distributed_c10d import _resolve_process_group
from torch.fx.experimental.proxy_tensor import get_proxy_mode

logger = logging.getLogger(__name__)

_LOGGED_HCCL_COMMS: set[tuple[str, str]] = set()
_MC2_PROCESS_GROUPS = WeakKeyDictionary()
_DEDICATED_MC2_PROCESS_GROUPS = WeakSet()

__all__ = [
    "AllToAllGroupedMatmul",
    "GroupedMatmulAllToAll",
    "MC2DispatchMetadata",
    "RoutedInputReplay",
    "all2all_grouped_matmul",
    "exchange_expert_counts",
    "get_mc2_process_group",
    "grouped_matmul_all2all",
    "host_expert_counts",
    "init_mc2_process_group",
    "is_live_process_group",
    "is_mc2_graph_mode",
    "prepare_mc2_metadata",
]


def is_mc2_graph_mode(*tensors: torch.Tensor | None) -> bool:
    """Return True when tracing/compiling a graph or operating on meta/fake tensors."""
    if (
        torch.compiler.is_compiling()
        or get_proxy_mode() is not None
        or spmd.is_type_checking()
    ):
        return True
    return any(
        t is not None and (isinstance(t, FakeTensor) or t.device.type == "meta")
        for t in tensors
    )


def _get_hccl_comm_name(group, device):
    rank = dist.get_global_rank(group, dist.get_rank(group))
    hcomm = group._get_backend(device).get_hccl_comm_name(rank)
    key = (group.group_name, hcomm)
    if key not in _LOGGED_HCCL_COMMS:
        _LOGGED_HCCL_COMMS.add(key)
        logger.info(
            "[MC2_PG] resolved HCCL comm: pg=%s hcomm=%s device=%s",
            group.group_name,
            hcomm,
            device,
        )
    return hcomm


def is_live_process_group(group: object) -> bool:
    """Return True if ``group`` is currently registered and active in c10d."""
    if not isinstance(group, dist.ProcessGroup) or not dist.is_initialized():
        return False
    try:
        return _resolve_process_group(group.group_name) is group
    except (KeyError, ValueError, RuntimeError):
        return False


def init_mc2_process_group(
    group,
    *,
    use_local_synchronization: bool = True,
):
    """Initialize (or return cached) dedicated MC2 ProcessGroup for ``group``.

    Preserves the exact rank ordering of ``group`` (``sort_ranks=False``) so
    local expert ranks stay aligned even on non-monotonic EP topologies.
    Should be invoked during unified parallel initialization (e.g.
    ``AscendMC2RoutedExperts._parallelize``) so overlapping process groups
    are never created lazily in inconsistent orders during forward or tracing.
    """
    if not isinstance(group, dist.ProcessGroup) or not dist.is_initialized():
        return group

    if group in _DEDICATED_MC2_PROCESS_GROUPS and is_live_process_group(group):
        return group

    group_name = group.group_name
    ranks = list(dist.get_process_group_ranks(group))
    cached = _MC2_PROCESS_GROUPS.get(group)
    if cached is not None and is_live_process_group(cached):
        return cached

    backend = dist.get_backend(group)
    # Create the dedicated subgroup outside FakeTensorMode / torch dispatch so
    # make_fx capture never intercepts internal PG initialization ops.
    # Pass sort_ranks=False so the dedicated group preserves the exact EP rank
    # order of the source group (non-monotonic EP ranks must not be reordered).
    with torch.utils._mode_utils.no_dispatch():
        dedicated = dist.new_group(
            ranks=ranks,
            backend=backend,
            group_desc=f"mc2_{group_name}",
            use_local_synchronization=use_local_synchronization,
            sort_ranks=False,
        )
    dedicated_ranks = list(dist.get_process_group_ranks(dedicated))
    if dedicated_ranks != ranks:
        raise RuntimeError(
            f"Dedicated MC2 process group changed rank order: expected {ranks}, "
            f"got {dedicated_ranks}."
        )
    _MC2_PROCESS_GROUPS[group] = dedicated
    _DEDICATED_MC2_PROCESS_GROUPS.add(dedicated)
    logger.info(
        "[MC2_PG] created dedicated MC2 process group: source=%s dedicated=%s "
        "backend=%s ranks=%s",
        group_name,
        dedicated.group_name,
        backend,
        ranks,
    )
    return dedicated


def get_mc2_process_group(group):
    """Return a dedicated ProcessGroup for MC2 on the same ranks as ``group``.

    When ``dp_shard`` and ``ep`` share ``WORLD`` (e.g. FSDP8 + EP8), FSDP
    ``_c10d_functional`` collectives and AscendC MC2 custom ops would otherwise
    share the exact same HCCL communicator (``hcomm``). Under full Inductor
    compilation, Inductor schedules ``_c10d_functional`` collectives without
    ordering them against ``with_effects`` custom ops, so uneven-shard FSDP
    ``all_gather_into_tensor`` can be hoisted ahead of MC2 on rank 0 while
    staying behind MC2 on ranks 1..N-1. Isolating EP/MC2 onto a dedicated
    ProcessGroup gives MC2 its own HCCL communicator with identical collective
    order on every rank.
    """
    return init_mc2_process_group(group)


def exchange_expert_counts(
    send_counts: torch.Tensor, group_name: str, ep_size: int
) -> torch.Tensor:
    # Match TorchTitan's count exchange: send each rank only its local experts.
    # Keep it visible to standard collective ordering and the EP save policy.
    counts = funcol.all_to_all_single(
        send_counts.view(ep_size, -1), None, None, group=group_name
    )
    return counts.view(ep_size, -1)


def _fake_gmm_output(inputs, weights, output_rows, transpose_weight):
    output_width = weights.size(1 if transpose_weight else 2)
    return inputs.new_empty((output_rows, output_width))


def _fake_shared_output(shared_inputs, shared_weight):
    if shared_inputs is None:
        return None
    return shared_inputs.new_empty((shared_inputs.size(0), shared_weight.size(1)))


if hasattr(torch.ops.torchtitan_ascend, "mc2_host_counts"):
    _host_counts = torch.ops.torchtitan_ascend.mc2_host_counts
    _alltoallv_gmm = torch.ops.torchtitan_ascend.mc2_alltoallv_gmm
    _gmm_alltoallv = torch.ops.torchtitan_ascend.mc2_gmm_alltoallv
else:

    @torch.library.custom_op(
        "torchtitan_ascend::mc2_host_counts",
        mutates_args=(),
        schema="(Tensor send_counts, Tensor recv_counts) -> (Tensor, Tensor)",
    )
    def _host_counts(
        send_counts: torch.Tensor, recv_counts: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        send_host = (
            send_counts.contiguous().clone()
            if send_counts.device.type == "cpu"
            else send_counts.to("cpu", non_blocking=False)
        )
        recv_host = (
            recv_counts.contiguous().clone()
            if recv_counts.device.type == "cpu"
            else recv_counts.to("cpu", non_blocking=False)
        )
        return send_host, recv_host

    @_host_counts.register_fake
    def _host_counts_fake(
        send_counts: torch.Tensor, recv_counts: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.empty_like(
                send_counts, device="cpu", memory_format=torch.contiguous_format
            ),
            torch.empty_like(
                recv_counts, device="cpu", memory_format=torch.contiguous_format
            ),
        )

    @torch.library.custom_op(
        "torchtitan_ascend::mc2_alltoallv_gmm",
        mutates_args=(),
        schema=(
            "(Tensor inputs, Tensor weights, Tensor send_counts, Tensor recv_counts, "
            "str group_name, int ep_size, SymInt output_rows, Tensor? shared_inputs, "
            "Tensor? shared_weight, bool transpose_weight, bool permute_out_flag) "
            "-> (Tensor, Tensor?, Tensor?)"
        ),
    )
    def _alltoallv_gmm(
        inputs,
        weights,
        send_counts,
        recv_counts,
        group_name,
        ep_size,
        output_rows,
        shared_inputs,
        shared_weight,
        transpose_weight,
        permute_out_flag,
    ):
        import torch_npu

        return torch_npu.npu_alltoallv_gmm(
            inputs,
            weights,
            _get_hccl_comm_name(_resolve_process_group(group_name), inputs.device),
            ep_size,
            send_counts.tolist(),
            recv_counts.tolist(),
            mm_x=shared_inputs,
            mm_weight=shared_weight,
            permute_out_flag=permute_out_flag,
            trans_gmm_weight=transpose_weight,
        )

    @_alltoallv_gmm.register_fake
    def _alltoallv_gmm_fake(
        inputs,
        weights,
        send_counts,
        recv_counts,
        group_name,
        ep_size,
        output_rows,
        shared_inputs,
        shared_weight,
        transpose_weight,
        permute_out_flag,
    ):
        return (
            _fake_gmm_output(inputs, weights, output_rows, transpose_weight),
            _fake_shared_output(shared_inputs, shared_weight),
            inputs.new_empty((output_rows, inputs.size(1)))
            if permute_out_flag
            else None,
        )

    @torch.library.custom_op(
        "torchtitan_ascend::mc2_gmm_alltoallv",
        mutates_args=(),
        schema=(
            "(Tensor inputs, Tensor weights, Tensor send_counts, Tensor recv_counts, "
            "str group_name, int ep_size, SymInt output_rows, Tensor? shared_inputs, "
            "Tensor? shared_weight, bool transpose_weight) -> (Tensor, Tensor?)"
        ),
    )
    def _gmm_alltoallv(
        inputs,
        weights,
        send_counts,
        recv_counts,
        group_name,
        ep_size,
        output_rows,
        shared_inputs,
        shared_weight,
        transpose_weight,
    ):
        import torch_npu

        return torch_npu.npu_gmm_alltoallv(
            inputs,
            weights,
            _get_hccl_comm_name(_resolve_process_group(group_name), inputs.device),
            ep_size,
            send_counts.tolist(),
            recv_counts.tolist(),
            mm_x=shared_inputs,
            mm_weight=shared_weight,
            trans_gmm_weight=transpose_weight,
        )

    @_gmm_alltoallv.register_fake
    def _gmm_alltoallv_fake(
        inputs,
        weights,
        send_counts,
        recv_counts,
        group_name,
        ep_size,
        output_rows,
        shared_inputs,
        shared_weight,
        transpose_weight,
    ):
        return (
            _fake_gmm_output(inputs, weights, output_rows, transpose_weight),
            _fake_shared_output(shared_inputs, shared_weight),
        )

    # Keep fused MC2 launches and the D2H count copy ordered and MUST_SAVE across
    # SAC rematerialization (tag_sac_policy via _is_cacheable_effect; min_cut saves
    # the CPU getitem outputs) so backward reuses forward CPU counts without
    # re-reading from NPU. Because ORDERED alone does not order custom ops against
    # FSDP collectives under full Inductor scheduling, MC2 ops also isolate onto a
    # dedicated ProcessGroup via get_mc2_process_group().
    for _effectful_op in (_host_counts, _alltoallv_gmm, _gmm_alltoallv):
        _effectful_op.register_effect(torch.library.EffectType.ORDERED)


def host_expert_counts(
    send_counts: torch.Tensor, recv_counts: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Copy expert counts to CPU once and keep them saved across SAC remat."""
    if send_counts.device.type == "cpu" and recv_counts.device.type == "cpu":
        return send_counts, recv_counts
    return _host_counts(send_counts, recv_counts)


def _received_rows(host_counts: torch.Tensor) -> int:
    # Bind one symbolic size before the collective so Inductor can allocate
    # both its result and the saved permuted rows using the same size.
    rows = host_counts.sum().item()
    torch._check(rows >= 0)
    return rows


def _resolve_group_list(
    group_list: torch.Tensor | None,
    counts: torch.Tensor,
    ep_world_size: int,
    inputs_device: torch.device,
) -> torch.Tensor:
    if group_list is None:
        if counts.device != inputs_device:
            raise ValueError(
                "Passing pre-copied host counts to MC2 requires an explicit "
                f"group_list on {inputs_device}; got counts on {counts.device}."
            )
        return counts.reshape(ep_world_size, -1).sum(dim=0)
    if group_list.device != inputs_device:
        raise ValueError(
            f"MC2 group_list must be on {inputs_device}, got {group_list.device}."
        )
    return group_list


class MC2DispatchMetadata(NamedTuple):
    """Counts for the fused kernels, offsets for activation and rows for w13 replay."""

    send_counts: torch.Tensor
    send_counts_cpu: torch.Tensor
    recv_counts_cpu: torch.Tensor
    recv_counts_by_rank: torch.Tensor
    group_list_e: torch.Tensor
    offsets_e: torch.Tensor


def prepare_mc2_metadata(
    num_local_tokens_per_expert_E: torch.Tensor, *, group
) -> MC2DispatchMetadata:
    if is_mc2_graph_mode(num_local_tokens_per_expert_E):
        group = get_mc2_process_group(group)
        ep_size = group.size() if hasattr(group, "size") else dist.get_world_size(group)
        recv_counts_Pe = exchange_expert_counts(
            num_local_tokens_per_expert_E, group.group_name, ep_size
        )
        group_list_e = recv_counts_Pe.sum(dim=0)
        offsets_e = group_list_e.cumsum(dim=0, dtype=torch.int32)
        send_counts_cpu, recv_counts_cpu = host_expert_counts(
            num_local_tokens_per_expert_E, recv_counts_Pe.reshape(-1)
        )
        return MC2DispatchMetadata(
            num_local_tokens_per_expert_E,
            send_counts_cpu,
            recv_counts_cpu,
            recv_counts_Pe,
            group_list_e,
            offsets_e,
        )

    ep_size = dist.get_world_size(group)
    ep_rank = dist.get_rank(group)
    num_experts = num_local_tokens_per_expert_E.numel()
    num_local_experts = num_experts // ep_size
    counts_PE = num_local_tokens_per_expert_E.new_empty((ep_size, num_experts))
    dist.all_gather_into_tensor(counts_PE, num_local_tokens_per_expert_E, group=group)
    start = ep_rank * num_local_experts
    local_experts = slice(start, start + num_local_experts)
    recv_counts_Pe = counts_PE[:, local_experts]
    group_list_e = recv_counts_Pe.sum(dim=0)
    # Both directions of the collective use the same host readback.
    counts_cpu_PE = counts_PE.cpu()
    return MC2DispatchMetadata(
        num_local_tokens_per_expert_E,
        counts_cpu_PE[ep_rank],
        counts_cpu_PE[:, local_experts].reshape(-1),
        recv_counts_Pe,
        group_list_e,
        group_list_e.cumsum(dim=0, dtype=torch.int32),
    )


class RoutedInputReplay(NamedTuple):
    local_tokens: torch.Tensor
    inverse_indices: torch.Tensor
    top_k: int


def _rows_by_expert(tokens_RD, counts_Pe):
    """Change source-rank-major token blocks to expert-major blocks."""
    rank_counts = counts_Pe.flatten()
    rank_starts = (rank_counts.cumsum(0) - rank_counts).view_as(counts_Pe)
    expert_counts = counts_Pe.T.reshape(-1)
    expert_starts = expert_counts.cumsum(0) - expert_counts
    row_delta = rank_starts.T.reshape(-1) - expert_starts
    gather_R = torch.repeat_interleave(
        row_delta, expert_counts, output_size=tokens_RD.size(0)
    )
    gather_R.add_(torch.arange(tokens_RD.size(0), device=tokens_RD.device))
    return tokens_RD.index_select(0, gather_R)


def _replay_routed_input(
    tokens_TD, inverse_indices_N, top_k, counts_Pe, send_splits, recv_splits, group
):
    # Invert the forward's actual local permutation to reproduce its row order.
    rows_N = torch.arange(inverse_indices_N.numel(), device=tokens_TD.device)
    gather_N = torch.empty_like(rows_N).scatter_(
        0, inverse_indices_N.long(), rows_N // top_k
    )
    send_ND = tokens_TD.index_select(0, gather_N)
    recv_RD = send_ND.new_empty((sum(recv_splits), send_ND.size(1)))
    dist.all_to_all_single(recv_RD, send_ND, recv_splits, send_splits, group=group)
    del send_ND
    return _rows_by_expert(recv_RD, counts_Pe)


class AllToAllGroupedMatmul(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        inputs,
        weights,
        group,
        metadata,
        shared_inputs,
        shared_weight,
        replay_routed_input,
    ):
        graph_mode = is_mc2_graph_mode(
            inputs,
            weights,
            metadata.send_counts,
            metadata.send_counts_cpu,
            metadata.recv_counts_cpu,
        )
        ctx.graph_mode = graph_mode
        if graph_mode:
            group = get_mc2_process_group(group)
            ep_world_size = (
                group.size() if hasattr(group, "size") else dist.get_world_size(group)
            )
            group_list_tensor = _resolve_group_list(
                metadata.group_list_e,
                metadata.recv_counts_cpu,
                ep_world_size,
                inputs.device,
            )
            if replay_routed_input is not None:
                raise NotImplementedError(
                    "recompute_routed_input is not yet supported under GraphTrainer."
                )

            # Save host counts once for the reverse exchange in backward.
            send_counts, recv_counts = host_expert_counts(
                metadata.send_counts_cpu, metadata.recv_counts_cpu
            )
            output, shared_output, permute_output = _alltoallv_gmm(
                inputs,
                weights,
                send_counts,
                recv_counts,
                group.group_name,
                ep_world_size,
                _received_rows(recv_counts),
                shared_inputs,
                shared_weight,
                False,
                True,
            )
            ctx.save_for_backward(
                weights,
                shared_inputs,
                shared_weight,
                permute_output,
                send_counts,
                recv_counts,
                group_list_tensor,
            )
            ctx.group_name = group.group_name
            ctx.ep_world_size = ep_world_size
            ctx.input_rows = inputs.size(0)
            return output, shared_output

        rank = dist.get_rank(group)
        global_rank = dist.get_global_rank(group, rank)
        hcomm = group._get_backend(torch.device("npu")).get_hccl_comm_name(global_rank)
        ep_world_size = dist.get_world_size(group)
        send_counts = metadata.send_counts_cpu.tolist()
        recv_counts = metadata.recv_counts_cpu.tolist()

        import torch_npu

        output, shared_output, permute_output = torch_npu.npu_alltoallv_gmm(
            inputs,
            weights,
            hcomm,
            ep_world_size,
            send_counts,
            recv_counts,
            mm_x=shared_inputs,
            mm_weight=shared_weight,
            permute_out_flag=replay_routed_input is None,
        )

        tokens_TD = inverse_indices_N = replay_counts = None
        if replay_routed_input is not None:
            tokens_TD, inverse_indices_N, ctx.top_k = replay_routed_input
            replay_counts = metadata.recv_counts_by_rank
            num_experts = replay_counts.size(1)
            ctx.ep_group = group
            ctx.send_splits = [
                sum(send_counts[start : start + num_experts])
                for start in range(0, len(send_counts), num_experts)
            ]
            ctx.recv_splits = [
                sum(recv_counts[start : start + num_experts])
                for start in range(0, len(recv_counts), num_experts)
            ]
        ctx.save_for_backward(
            weights,
            shared_inputs,
            shared_weight,
            permute_output,
            tokens_TD,
            inverse_indices_N,
            replay_counts,
        )
        ctx.hcomm = hcomm
        ctx.ep_world_size = ep_world_size
        ctx.send_counts = send_counts
        ctx.recv_counts = recv_counts
        ctx.group_list_tensor = metadata.group_list_e
        return output, shared_output

    @staticmethod
    def backward(ctx, *grad_output):
        import torch_npu

        output_grad, shared_output_grad = grad_output
        if ctx.graph_mode:
            (
                weights,
                shared_inputs,
                shared_weight,
                permute_output,
                send_counts,
                recv_counts,
                group_list_tensor,
            ) = ctx.saved_tensors

            inputs_grad, shared_inputs_grad = _gmm_alltoallv(
                output_grad,
                weights,
                recv_counts,
                send_counts,
                ctx.group_name,
                ctx.ep_world_size,
                ctx.input_rows,
                shared_output_grad,
                shared_weight,
                True,
            )
            weights_grad = torch_npu.npu_grouped_matmul(
                [permute_output.T],
                [output_grad],
                bias=None,
                group_list=group_list_tensor,
                split_item=3,
                group_type=2,
                group_list_type=1,
            )[0]
            shared_weight_grad = (
                None
                if shared_inputs is None
                else torch.matmul(shared_inputs.T, shared_output_grad)
            )
            return (
                inputs_grad,
                weights_grad,
                None,
                None,
                shared_inputs_grad,
                shared_weight_grad,
                None,
            )

        (
            weights,
            shared_inputs,
            shared_weight,
            permute_output,
            tokens_TD,
            inverse_indices_N,
            counts_Pe,
        ) = ctx.saved_tensors
        hcomm = ctx.hcomm
        ep_world_size = ctx.ep_world_size
        send_counts = ctx.send_counts
        recv_counts = ctx.recv_counts
        group_list_tensor = ctx.group_list_tensor

        inputs_grad, shared_inputs_grad = torch_npu.npu_gmm_alltoallv(
            output_grad,
            weights,
            hcomm,
            ep_world_size,
            recv_counts,
            send_counts,
            mm_x=shared_output_grad,
            mm_weight=shared_weight,
            trans_gmm_weight=True,
        )

        if tokens_TD is not None:
            permute_output = _replay_routed_input(
                tokens_TD,
                inverse_indices_N,
                ctx.top_k,
                counts_Pe,
                ctx.send_splits,
                ctx.recv_splits,
                ctx.ep_group,
            )

        weights_grad = torch_npu.npu_grouped_matmul(
            [permute_output.T],
            [output_grad],
            bias=None,
            group_list=group_list_tensor,
            split_item=3,
            group_type=2,
            group_list_type=1,
        )[0]

        shared_weight_grad = (
            None
            if shared_inputs is None
            else torch.matmul(shared_inputs.T, shared_output_grad)
        )
        return (
            inputs_grad,
            weights_grad,
            None,
            None,
            shared_inputs_grad,
            shared_weight_grad,
            None,
        )


class GroupedMatmulAllToAll(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        inputs,
        weights,
        group,
        metadata,
        shared_inputs,
        shared_weight,
        output_rows=None,
    ):
        graph_mode = is_mc2_graph_mode(
            inputs,
            weights,
            metadata.send_counts,
            metadata.send_counts_cpu,
            metadata.recv_counts_cpu,
        )
        ctx.graph_mode = graph_mode
        if graph_mode:
            group = get_mc2_process_group(group)
            ep_world_size = (
                group.size() if hasattr(group, "size") else dist.get_world_size(group)
            )
            group_list_tensor = _resolve_group_list(
                metadata.group_list_e,
                metadata.recv_counts_cpu,
                ep_world_size,
                inputs.device,
            )

            # Combine returns rows to their senders.
            send_counts, recv_counts = host_expert_counts(
                metadata.recv_counts_cpu, metadata.send_counts_cpu
            )
            if output_rows is None:
                output_rows = _received_rows(recv_counts)

            output, shared_output = _gmm_alltoallv(
                inputs,
                weights,
                send_counts,
                recv_counts,
                group.group_name,
                ep_world_size,
                output_rows,
                shared_inputs,
                shared_weight,
                False,
            )
            ctx.save_for_backward(
                inputs,
                weights,
                shared_inputs,
                shared_weight,
                send_counts,
                recv_counts,
                group_list_tensor,
            )
            ctx.group_name = group.group_name
            ctx.ep_world_size = ep_world_size
            return output, shared_output

        rank = dist.get_rank(group)
        global_rank = dist.get_global_rank(group, rank)
        hcomm = group._get_backend(torch.device("npu")).get_hccl_comm_name(global_rank)
        ep_world_size = dist.get_world_size(group)
        # Combine returns rows to their senders.
        send_counts = metadata.recv_counts_cpu.tolist()
        recv_counts = metadata.send_counts_cpu.tolist()

        import torch_npu

        output, shared_output = torch_npu.npu_gmm_alltoallv(
            inputs,
            weights,
            hcomm,
            ep_world_size,
            send_counts,
            recv_counts,
            mm_x=shared_inputs,
            mm_weight=shared_weight,
        )

        ctx.save_for_backward(inputs, weights, shared_inputs, shared_weight)
        ctx.hcomm = hcomm
        ctx.ep_world_size = ep_world_size
        ctx.send_counts = send_counts
        ctx.recv_counts = recv_counts
        ctx.group_list_tensor = metadata.group_list_e
        return output, shared_output

    @staticmethod
    def backward(ctx, *grad_output):
        import torch_npu

        output_grad, shared_output_grad = grad_output
        if ctx.graph_mode:
            (
                inputs,
                weights,
                shared_inputs,
                shared_weight,
                send_counts,
                recv_counts,
                group_list_tensor,
            ) = ctx.saved_tensors

            inputs_grad, shared_inputs_grad, permute_grad = _alltoallv_gmm(
                output_grad,
                weights,
                recv_counts,
                send_counts,
                ctx.group_name,
                ctx.ep_world_size,
                inputs.size(0),
                shared_output_grad,
                shared_weight,
                True,
                True,
            )
            weights_grad = torch_npu.npu_grouped_matmul(
                [inputs.T],
                [permute_grad],
                bias=None,
                group_list=group_list_tensor,
                split_item=3,
                group_type=2,
                group_list_type=1,
            )[0]
            shared_weight_grad = (
                None
                if shared_inputs is None
                else torch.matmul(shared_inputs.T, shared_output_grad)
            )
            return (
                inputs_grad,
                weights_grad,
                None,
                None,
                shared_inputs_grad,
                shared_weight_grad,
                None,
            )

        inputs, weights, shared_inputs, shared_weight = ctx.saved_tensors
        hcomm = ctx.hcomm
        ep_world_size = ctx.ep_world_size
        send_counts = ctx.send_counts
        recv_counts = ctx.recv_counts
        group_list_tensor = ctx.group_list_tensor

        inputs_grad, shared_inputs_grad, permute_grad = torch_npu.npu_alltoallv_gmm(
            output_grad,
            weights,
            hcomm,
            ep_world_size,
            recv_counts,
            send_counts,
            mm_x=shared_output_grad,
            mm_weight=shared_weight,
            permute_out_flag=True,
            trans_gmm_weight=True,
        )

        weights_grad = torch_npu.npu_grouped_matmul(
            [inputs.T],
            [permute_grad],
            bias=None,
            group_list=group_list_tensor,
            split_item=3,
            group_type=2,
            group_list_type=1,
        )[0]

        shared_weight_grad = (
            None
            if shared_inputs is None
            else torch.matmul(shared_inputs.T, shared_output_grad)
        )
        return (
            inputs_grad,
            weights_grad,
            None,
            None,
            shared_inputs_grad,
            shared_weight_grad,
            None,
        )


def all2all_grouped_matmul(
    inputs,
    weights,
    group,
    metadata: MC2DispatchMetadata,
    shared_inputs=None,
    shared_weight=None,
    *,
    replay_routed_input: RoutedInputReplay | None = None,
):
    output = AllToAllGroupedMatmul.apply(
        inputs,
        weights,
        group,
        metadata,
        shared_inputs,
        shared_weight,
        replay_routed_input,
    )
    if shared_inputs is not None:
        return output[0], output[1]  # experts output and shared experts outputs
    return output[0]


def grouped_matmul_all2all(
    inputs,
    weights,
    group,
    metadata: MC2DispatchMetadata,
    shared_inputs=None,
    shared_weight=None,
    *,
    output_rows=None,
):
    output = GroupedMatmulAllToAll.apply(
        inputs, weights, group, metadata, shared_inputs, shared_weight, output_rows
    )
    if shared_inputs is not None:
        return output[0], output[1]  # experts output and shared experts outputs
    return output[0]
