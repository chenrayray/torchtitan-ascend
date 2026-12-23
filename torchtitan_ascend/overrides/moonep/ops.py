# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# Adapted from pytorch/torchtitan PR #4751. See LICENSE.
"""MoonEP expert computation and replay.

T: input tokens, S: padded capacity, R: dispatched rows, D: model width,
F: expert width, K: top-k, E: experts, G: local home and prefetch groups,
P: all plan groups. W13 stores the gate and up projections together.
"""

import torch
import torch.nn.functional as functional
import torch_remat as remat

from .gmm import rows_mm, weight_grad


def _clear_tail(rows, tail_mask):
    # masked_fill also removes NaN/Inf in undefined storage (multiplying by 0 does not).
    return rows.masked_fill(tail_mask[:, None], 0)


def _validate_plan(
    full_group_end_offsets, num_dispatched_rows, ep_rank, num_local_experts, num_experts
):
    # Debug-only device-to-host read: never pay this synchronization by default.
    full_group_end_offsets = full_group_end_offsets.detach().to(
        device="cpu", dtype=torch.int64
    )
    if (
        full_group_end_offsets.ndim != 1
        or full_group_end_offsets.numel() != num_experts + num_local_experts
    ):
        raise ValueError("MoonEP plan group ends have an invalid shape")
    group_token_counts = full_group_end_offsets.diff(
        prepend=full_group_end_offsets.new_zeros(1)
    )
    if (
        bool((group_token_counts < 0).any())
        or int(full_group_end_offsets[-1]) > num_dispatched_rows
    ):
        raise ValueError(
            "MoonEP plan group ends must be monotonic and within dispatched capacity"
        )
    home_group_start = ep_rank * num_local_experts
    if bool(group_token_counts[:home_group_start].any()) or bool(
        group_token_counts[home_group_start + num_local_experts : num_experts].any()
    ):
        raise ValueError(
            "MoonEP plan locality violation: nonlocal home groups contain tokens"
        )


def dispatch_tokens(
    runtime, source_input, topk_scores, topk_expert_ids, tokens_per_expert
):
    """Own the dispatch results before another layer reuses the SHMEM views."""
    dispatched_input, route_weights, full_group_end_offsets, comm_plan = runtime.call(
        "dispatch",
        source_input.contiguous(),
        topk_scores.float().contiguous(),
        topk_expert_ids.int().contiguous(),
        tokens_per_expert.int().contiguous(),
        zero_copy=True,
        router_weights_zero_copy=True,
    )
    if runtime.communication_options.get("validate_routing"):
        _validate_plan(
            full_group_end_offsets,
            dispatched_input.shape[0],
            runtime.ep_rank,
            runtime.num_local_experts,
            runtime.num_experts,
        )
    # Weight reads use the global projection, with zero tokens on remote homes.
    # Own the offsets before padding so the plan's valid row count stays intact.
    projection_ends = full_group_end_offsets.to(torch.int64, copy=True)
    projection_ends[-1] = dispatched_input.shape[0]
    # Activation and dW use only the compact home and slot groups.
    home_group_start = runtime.ep_rank * runtime.num_local_experts
    group_end_offsets = torch.cat(
        (
            projection_ends[
                home_group_start : home_group_start + runtime.num_local_experts
            ],
            projection_ends[runtime.num_experts :],
        )
    )
    # Own both results before the next dispatch overwrites symmetric storage.
    tail_mask = (
        torch.arange(dispatched_input.shape[0], device=dispatched_input.device)
        >= full_group_end_offsets[-1]
    )
    return (
        _clear_tail(dispatched_input, tail_mask),
        route_weights.masked_fill(tail_mask, 0),
        group_end_offsets,
        projection_ends,
        comm_plan,
        tail_mask,
    )


def combine_tokens(runtime, *, routed_output_RD, metadata, dtype):
    """Combine weighted expert outputs and remove static padding."""
    combined_SD = runtime.call(
        "combine", plan=metadata.comm_plan, hidden_nvsh=routed_output_RD
    )[0]
    return combined_SD[: metadata.num_tokens].to(dtype)


def _project(rows, weight, projection_ends_P, tail_R, *, transpose=True):
    output = rows_mm(rows, weight, projection_ends_P, transpose=transpose)
    # GEMM returns fresh storage. Clear undefined tail rows without a second matrix.
    return output.masked_fill_(tail_R[:, None], 0)


def _route_grad(grad_weighted_RD, output_RD):
    # Finish the FP32 reduction before allocating the expert gradient.
    return grad_weighted_RD.to(torch.float32, copy=True).mul_(output_RD).sum(-1)


class _MoonEP(torch.autograd.Function):
    """Keep the communication plan per call, including interleaved PP microbatches."""

    @staticmethod
    def forward(
        ctx,
        dispatcher,
        activation,
        projections,
        x_TD,
        scores_TK,
        ids_TK,
        counts_E,
        w13_E2FD,
        w2_EDF,
        recompute,
    ):
        runtime = dispatcher.runtime
        runtime.stage_weights(projections)
        dispatched_RD, _, metadata = dispatcher.dispatch(
            x_TD, scores_TK, ids_TK, counts_E
        )
        plan = metadata.comm_plan
        group_ends_G = metadata.group_end_offsets
        projection_ends_P = metadata.projection_ends
        tail_R = metadata.tail
        ctx.runtime = runtime
        ctx.projections = projections
        ctx.activation = activation
        ctx.plan = plan
        ctx.weight_dtypes = (w13_E2FD.dtype, w2_EDF.dtype)
        ctx.w13_shape = w13_E2FD.shape
        ctx.num_tokens = x_TD.shape[0]
        ctx.capacity = dispatcher.num_max_tokens_per_rank
        ctx.redispatch = (
            recompute or dispatcher.communication_options["recompute_dispatch"]
        )
        weights = runtime.prefetch(plan, projections)
        gate_up_R2F = _project(dispatched_RD, next(weights), projection_ends_P, tail_R)
        hidden_RF = activation(gate_up_R2F.unflatten(-1, (2, -1)), offsets=group_ends_G)
        output_RD = _project(hidden_RF, next(weights), projection_ends_P, tail_R)
        del hidden_RF
        ctx.save_for_backward(
            x_TD if ctx.redispatch else dispatched_RD,
            metadata.route_weights,
            group_ends_G,
            projection_ends_P,
            None if recompute else gate_up_R2F,
            None if recompute else output_RD,
            tail_R,
        )
        del gate_up_R2F
        del dispatched_RD
        weighted_RD = (output_RD * metadata.route_weights[:, None]).to(x_TD.dtype)
        del output_RD
        return dispatcher.combine(weighted_RD, metadata, x_TD)

    @staticmethod
    def backward(ctx, grad_output_TD):
        runtime = ctx.runtime
        *state, tail_R = ctx.saved_tensors

        def dispatch(rows):
            if ctx.num_tokens < ctx.capacity:
                rows = functional.pad(rows, (0, 0, 0, ctx.capacity - ctx.num_tokens))
            shard_RD = runtime.call(
                "dispatch", rows.contiguous(), plan=ctx.plan, zero_copy=True
            )[0]
            return shard_RD.masked_fill(tail_R[:, None], 0)

        # FSDP2 has restored this layer's parameters. Dispatch publishes both
        # homes before prefetch, also when the original plan is reused.
        runtime.stage_weights(ctx.projections)
        grad_weighted_RD = dispatch(grad_output_TD)
        saved, routes_R, group_ends_G, projection_ends_P, gate_up_R2F, output_RD = state
        del state
        dispatched_RD = dispatch(saved) if ctx.redispatch else saved
        del saved
        order = (
            ctx.projections if gate_up_R2F is None else tuple(reversed(ctx.projections))
        )
        weights = runtime.prefetch(ctx.plan, order)
        gate_up_projection = None
        if gate_up_R2F is None:
            gate_up_projection = next(weights)
            gate_up_R2F = _project(
                dispatched_RD, gate_up_projection, projection_ends_P, tail_R
            )
        gate_up_R2F = gate_up_R2F.detach().requires_grad_()
        with torch.enable_grad():
            hidden_RF = ctx.activation(
                gate_up_R2F.unflatten(-1, (2, -1)), offsets=group_ends_G
            )
        down_projection = next(weights)
        if output_RD is None:
            output_RD = _project(
                hidden_RF.detach(), down_projection, projection_ends_P, tail_R
            )

        grad_routes_R = _route_grad(grad_weighted_RD, output_RD)
        del output_RD
        grad_expert_RD = (grad_weighted_RD * routes_R[:, None]).to(dispatched_RD.dtype)
        del grad_weighted_RD
        grad_hidden_RF = _project(
            grad_expert_RD, down_projection, projection_ends_P, tail_R, transpose=False
        )
        (grad_gate_up_R2F,) = torch.autograd.grad(
            hidden_RF, gate_up_R2F, grad_hidden_RF
        )
        del grad_hidden_RF, gate_up_R2F
        runtime.stage_grad(
            0,
            weight_grad(
                grad_gate_up_R2F,
                dispatched_RD,
                group_ends_G,
            ),
        )
        runtime.stage_grad(
            1,
            weight_grad(
                grad_expert_RD,
                hidden_RF.detach(),
                group_ends_G,
            ),
        )
        del dispatched_RD, hidden_RF, grad_expert_RD
        if gate_up_projection is None:
            gate_up_projection = next(weights)
        grad_input_RD = _project(
            grad_gate_up_R2F,
            gate_up_projection,
            projection_ends_P,
            tail_R,
            transpose=False,
        )
        del grad_gate_up_R2F
        # Combine publishes both gradient slots before owners read peer shards.
        grad_x_SD, grad_scores_SK, _ = runtime.call(
            "combine",
            plan=ctx.plan,
            hidden_nvsh=grad_input_RD,
            route_weights_nvs=grad_routes_R,
        )
        del grad_input_RD, grad_routes_R
        grad_w13_E2FD, grad_w2_EDF = runtime.reduce(ctx.plan, ctx.weight_dtypes)
        return (
            None,
            None,
            None,
            grad_x_SD[: ctx.num_tokens],
            grad_scores_SK[: ctx.num_tokens],
            None,
            None,
            grad_w13_E2FD.reshape(ctx.w13_shape),
            grad_w2_EDF,
            None,
        )


def routed_experts(
    dispatcher,
    *,
    activation,
    projections,
    x_TD,
    scores_TK,
    ids_TK,
    counts_E,
    w13_E2FD,
    w2_EDF,
    region,
    recompute,
):
    """Checkpoint only the combined output. Replay local experts explicitly in backward."""
    combined_TD = remat.region(_MoonEP.apply, region, recompute=False)(
        dispatcher,
        activation,
        projections,
        x_TD,
        scores_TK,
        ids_TK,
        counts_E,
        w13_E2FD,
        w2_EDF,
        recompute,
    )
    remat.recompute_needs_tensor(combined_TD)
    return combined_TD
