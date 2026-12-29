# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# Adapted from pytorch/torchtitan PR #4751. See LICENSE.
"""MoonEP expert computation and replay.

T: input tokens, S: padded capacity, R: dispatched rows, D: model width,
F: expert width, K: top-k, E: experts, I/O: projection input/output widths. W13 stores the gate and up projections together.
"""

import torch
import torch.nn.functional as functional
import torch_remat as remat

from .gmm import ActiveGroups, copy_group_ends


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
    host_ends = copy_group_ends(group_end_offsets, full_group_end_offsets[-1])
    # Own both results before the next dispatch overwrites symmetric storage.
    tail_mask = (
        torch.arange(dispatched_input.shape[0], device=dispatched_input.device)
        >= full_group_end_offsets[-1]
    )
    return (
        _clear_tail(dispatched_input, tail_mask),
        route_weights.masked_fill(tail_mask, 0),
        group_end_offsets,
        comm_plan,
        tail_mask,
        host_ends,
    )


def combine_tokens(runtime, *, routed_output_RD, metadata, dtype):
    """Combine weighted expert outputs and remove static padding."""
    combined_SD = runtime.call(
        "combine", plan=metadata.comm_plan, hidden_nvsh=routed_output_RD
    )[0]
    return combined_SD[: metadata.num_tokens].to(dtype)


def _route_grad(grad_weighted_RD, output_RD):
    # Finish the FP32 reduction before allocating the expert gradient.
    return grad_weighted_RD.to(torch.float32, copy=True).mul_(output_RD).sum(-1)


def _project(ctx, dispatched_RD, tail_mask_R, *, host_ends=None, record_grad: bool):
    """Run each configured projection on the same active groups."""
    gate_up_projection, down_projection = ctx.runtime.prefetch(
        ctx.plan, ctx.projections
    )
    if host_ends is not None:
        # Wait after prefetch. Backward replay reuses the forward group plan.
        host_offsets_and_count, copy_done = host_ends
        if copy_done is not None:
            copy_done.synchronize()
        ctx.active_groups = ActiveGroups.build(
            group_end_offsets=host_offsets_and_count[:-1],
            num_valid_rows=host_offsets_and_count[-1],
            device=dispatched_RD.device,
        )
    active_groups = ctx.active_groups
    w13_EOI = active_groups.select(gate_up_projection, allow_weight_view=ctx.redispatch)
    w2_EOI = active_groups.select(down_projection, allow_weight_view=ctx.redispatch)
    projection_inputs = (dispatched_RD, w13_EOI, w2_EOI)
    if record_grad:
        projection_inputs = tuple(
            tensor.detach().requires_grad_() for tensor in projection_inputs
        )
    with torch.set_grad_enabled(record_grad):
        dispatched_RD, w13_EOI, w2_EOI = projection_inputs
        group_end_offsets = active_groups.ends
        if group_end_offsets.numel() == 0:
            # Keep both empty projections connected to the autograd graph.
            zero_weight_sum = w13_EOI.sum() + w2_EOI.sum()
            output_RD = dispatched_RD.masked_fill(
                tail_mask_R[:, None], 0
            ) + zero_weight_sum.to(dispatched_RD.dtype)
        else:
            gate_up_R2F = gate_up_projection.source._grouped_mm(
                input_RI=dispatched_RD, weight_EOI=w13_EOI, offsets_E=group_end_offsets
            )
            if active_groups.padded:
                gate_up_R2F = gate_up_R2F.masked_fill(tail_mask_R[:, None], 0)
            hidden_RF = ctx.activation(
                gate_up_R2F.unflatten(-1, (2, -1)), offsets=group_end_offsets
            )
            del gate_up_R2F
            output_RD = down_projection.source._grouped_mm(
                input_RI=hidden_RF, weight_EOI=w2_EOI, offsets_E=group_end_offsets
            )
            del hidden_RF
            if active_groups.padded:
                output_RD = output_RD.masked_fill(tail_mask_R[:, None], 0)
    return output_RD, projection_inputs if record_grad else ()


def _experts_forward(ctx, metadata, x_TD, dispatched_RD):
    """Save the source input for replay or retain the active projections' graph."""
    output_RD, projection_inputs = _project(
        ctx,
        dispatched_RD,
        metadata.tail,
        host_ends=metadata.host_ends,
        record_grad=not ctx.redispatch,
    )
    if ctx.redispatch:
        ctx.save_for_backward(x_TD, metadata.route_weights, metadata.tail)
    else:
        ctx.save_for_backward(
            metadata.route_weights, output_RD, *projection_inputs, metadata.tail
        )
    return output_RD


def _experts_backward(ctx, dispatch, grad_output_TD, state, tail_mask_R):
    """Restore the expert graph and stage both projections before the common combine."""
    grad_weighted_RD = dispatch(grad_output_TD)
    if ctx.redispatch:
        saved_input_TD, route_weights_R = state
        output_RD, projection_inputs = _project(
            ctx, dispatch(saved_input_TD), tail_mask_R, record_grad=True
        )
    else:
        route_weights_R, output_RD, *projection_inputs = state
    # The outer backward still holds the list. Release its activation references.
    state.clear()

    # Keep only the edge once the output has supplied the routing gradient.
    output_edge = torch.autograd.graph.get_gradient_edge(output_RD)
    grad_routes_R = _route_grad(grad_weighted_RD, output_RD)
    output_dtype = output_RD.dtype
    del output_RD
    grad_expert_RD = (grad_weighted_RD * route_weights_R[:, None]).to(output_dtype)
    del grad_weighted_RD
    grad_input_RD, grad_w13_EOI, grad_w2_EOI = torch.autograd.grad(
        output_edge, projection_inputs, grad_expert_RD
    )
    ctx.runtime.stage_grad(0, grad_w13_EOI, active=ctx.active_groups)
    del grad_w13_EOI
    ctx.runtime.stage_grad(1, grad_w2_EOI, active=ctx.active_groups)
    grad_input_RD = grad_input_RD.contiguous()
    del grad_w2_EOI, projection_inputs, output_edge, grad_expert_RD
    return grad_input_RD, grad_routes_R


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
        routing_map_TE,
        w13_E2FD,
        w2_EDF,
        recompute,
    ):
        runtime = dispatcher.runtime
        runtime.stage_weights(projections)
        dispatched_RD, _, metadata = dispatcher.dispatch(
            x_TD, scores_TK, ids_TK, routing_map_TE
        )
        ctx.runtime = runtime
        ctx.projections = projections
        ctx.activation = activation
        ctx.plan = metadata.comm_plan
        ctx.weight_dtypes = (w13_E2FD.dtype, w2_EDF.dtype)
        ctx.w13_shape = w13_E2FD.shape
        ctx.num_tokens = x_TD.shape[0]
        ctx.capacity = dispatcher.num_max_tokens_per_rank
        ctx.redispatch = (
            recompute or dispatcher.communication_options["recompute_dispatch"]
        )
        output_RD = _experts_forward(ctx, metadata, x_TD, dispatched_RD)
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
        grad_input_RD, grad_routes_R = _experts_backward(
            ctx, dispatch, grad_output_TD, state, tail_R
        )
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
    routing_map_TE,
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
        routing_map_TE,
        w13_E2FD,
        w2_EDF,
        recompute,
    )
    remat.recompute_needs_tensor(combined_TD)
    return combined_TD
