# SPDX-License-Identifier: BSD-3-Clause
"""URMA expert projections. R is a routed row, E a local expert, I/O features."""

from dataclasses import dataclass

import torch
from torchtitan.config import derive, override
from torchtitan.models.common.moe import RoutedExperts

from torchtitan_ascend.device import require_device
from torchtitan_ascend.overrides.common.moe.mc2_routed_experts import (
    AscendMC2RoutedExperts,
)


@torch.library.custom_op("torchtitan_ascend::urma_dispatch_gmm", mutates_args=())
def dispatch_gmm(
    x: torch.Tensor,
    weight: torch.Tensor,
    send: torch.Tensor,
    recv: torch.Tensor,
    ep_size: int,
    received_rows: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    from deep_ep_experimental.ep_gmm_fused import alltoallv_gmm

    # Both outputs are fresh. Keep the exported rows for the local weight gradient.
    return alltoallv_gmm(
        x.contiguous(),
        weight.contiguous(),
        send,
        recv,
        ep_size=ep_size,
        expert_num=send.numel(),
        received_rows=received_rows,
        output_all_to_allv=True,
    )


@dispatch_gmm.register_fake
def _dispatch_fake(x, weight, send, recv, ep_size, received_rows):
    return x.new_empty((received_rows, weight.shape[2])), x.new_empty(
        (received_rows, x.shape[1])
    )


@torch.library.custom_op("torchtitan_ascend::urma_gmm_combine", mutates_args=())
def gmm_combine(
    x: torch.Tensor,
    weight: torch.Tensor,
    send: torch.Tensor,
    recv: torch.Tensor,
    ep_size: int,
    output_rows: int,
) -> torch.Tensor:
    from deep_ep_experimental.ep_gmm_fused import gmm_alltoallv

    out = x.new_empty((output_rows, weight.shape[2]))
    return gmm_alltoallv(
        x.contiguous(),
        weight.contiguous(),
        send,
        recv,
        ep_size=ep_size,
        expert_num=send.numel(),
        out=out,
    )


@gmm_combine.register_fake
def _combine_fake(x, weight, send, recv, ep_size, output_rows):
    return x.new_empty((output_rows, weight.shape[2]))


def _weight_grad(x_RI, dy_RO, recv, ep_size):
    import torch_npu

    counts_E = recv.reshape(ep_size, -1).sum(0)
    return torch_npu.npu_grouped_matmul(
        [x_RI.T],
        [dy_RO.contiguous()],
        group_list=counts_E,
        split_item=3,
        group_type=2,
        group_list_type=1,
    )[0]


def _dispatch_context(ctx, inputs, output):
    x, weight, send, recv, ctx.ep_size, _ = inputs
    _, exported = output
    ctx.mark_non_differentiable(exported)
    ctx.save_for_backward(weight, send, recv, exported)
    ctx.source_rows = x.shape[0]


def _dispatch_backward(ctx, dy, _export_grad):
    weight, send, recv, exported = ctx.saved_tensors
    dx = gmm_combine(
        dy, weight.transpose(1, 2), send, recv, ctx.ep_size, ctx.source_rows
    )
    return dx, _weight_grad(exported, dy, recv, ctx.ep_size), None, None, None, None


def _combine_context(ctx, inputs, output):
    x, weight, send, recv, ctx.ep_size, _ = inputs
    ctx.save_for_backward(x, weight, send, recv)


def _combine_backward(ctx, dy, /):
    x, weight, send, recv = ctx.saved_tensors
    dx, exported = dispatch_gmm(
        dy, weight.transpose(1, 2), send, recv, ctx.ep_size, x.shape[0]
    )
    return dx, _weight_grad(x, exported, recv, ctx.ep_size), None, None, None, None


dispatch_gmm.register_autograd(_dispatch_backward, setup_context=_dispatch_context)
gmm_combine.register_autograd(_combine_backward, setup_context=_combine_context)


class AscendUrmaRoutedExperts(AscendMC2RoutedExperts):
    @dataclass(kw_only=True, slots=True)
    class Config(AscendMC2RoutedExperts.Config):
        def __post_init__(self) -> None:
            AscendMC2RoutedExperts.Config.__post_init__(self)
            if self.recompute_routed_input:
                raise ValueError(
                    "DeepEP URMA exports routed inputs for W13 weight gradients."
                )

    def __init__(self, config):
        require_device("Ascend950", feature="URMA MC2")
        super().__init__(config)

    @staticmethod
    def dispatch_matmul(*, inputs, weights, group, metadata, replay_routed_input):
        return dispatch_gmm(
            inputs,
            weights,
            metadata.send_counts,
            metadata.recv_counts_by_rank.reshape(-1),
            group.size(),
            int(metadata.recv_counts_cpu.sum()),
        )[0]

    @staticmethod
    def matmul_combine(*, inputs, weights, group, metadata):
        # DeepEP uses the original dispatch tables in both directions.
        return gmm_combine(
            inputs,
            weights,
            metadata.send_counts,
            metadata.recv_counts_by_rank.reshape(-1),
            group.size(),
            int(metadata.send_counts_cpu.sum()),
        )


@override(
    target=RoutedExperts.Config,
    exact=True,
    description="URMA MC2 routed expert projections",
)
def npu_urma_routed_experts(
    cfg: RoutedExperts.Config,
) -> AscendUrmaRoutedExperts.Config:
    return derive(cfg, AscendUrmaRoutedExperts.Config)
