# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# Adapted from pytorch/torchtitan PR #4751. See LICENSE.
"""MoonEP dispatch and routed-expert integration."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, cast

import torch
import torch.nn.functional as functional
from torchtitan.config import derive, override
from torchtitan.distributed.parallelism_context import MeshAxisName
from torchtitan.distributed.spmd_types import maybe_set_sparse_mesh, spmd_mesh_group
from torchtitan.models.common.linear import GroupedLinear
from torchtitan.models.common.moe import RoutedExperts
from torchtitan.models.common.moe.token_dispatcher import (
    AllToAllTokenDispatcher,
    BaseEPTokenDispatcher,
    LocalTokenDispatcher,
)

from torchtitan_ascend.overrides.common.linear.grouped_linear import (
    AscendGroupedLinear,
    npu_grouped_linear,
)

from . import ops
from .runtime import local_weight, MoonEPRuntime
from .settings import MoonEPConfig


@dataclass(frozen=True)
class MoonEPDispatchMetadata:
    """Retain each call's plan and original token count for combine."""

    comm_plan: Any
    tail: torch.Tensor
    host_ends: tuple
    route_weights: torch.Tensor
    group_end_offsets: torch.Tensor
    num_tokens: int


class MoonEPTokenDispatcher(BaseEPTokenDispatcher):
    """Pad variable multimodal batches to MoonEP's static token capacity."""

    num_experts: int
    top_k: int

    @dataclass(kw_only=True, slots=True)
    class Config(BaseEPTokenDispatcher.Config, MoonEPConfig):
        hidden_dim: int
        num_max_tokens_per_rank: int

        def __post_init__(self):
            self.validate()
            if (
                min(
                    self.hidden_dim,
                    self.num_max_tokens_per_rank,
                    cast(BaseEPTokenDispatcher.Config, self).top_k,
                )
                <= 0
            ):
                raise ValueError(
                    "MoonEP width, token capacity and top-k must be positive"
                )

    def __init__(self, config):
        super().__init__(config)
        self.hidden_dim = config.hidden_dim
        self.num_max_tokens_per_rank = config.num_max_tokens_per_rank
        self.communication_options = config.options()
        self.runtime: MoonEPRuntime | None = None

    def init_buffer(self):
        """Capture the EP process group while the sparse mesh is active."""
        with maybe_set_sparse_mesh():
            self.ep_group = spmd_mesh_group(MeshAxisName.EP)
        if self.ep_group is None:
            raise ValueError("MoonEP requires expert parallelism")

    def runtime_options(self):
        """Describe the shared transport without creating any device resources."""
        return {
            "ep_group": self.ep_group,
            "num_max_tokens_per_rank": self.num_max_tokens_per_rank,
            "hidden_dim": self.hidden_dim,
            "top_k": self.top_k,
            "num_experts": self.num_experts,
            **self.communication_options,
        }

    def _prepare_dispatch(
        self, x_TD, topk_scores_TK, topk_expert_ids_TK, routing_map_TE
    ):  # noqa: N803
        """Validate and pad every physical route, including zero-weight padding routes."""
        del routing_map_TE
        num_tokens = x_TD.shape[0]
        if x_TD.dtype != torch.bfloat16:
            raise ValueError("MoonEP expert inputs must be BF16")
        if num_tokens > self.num_max_tokens_per_rank:
            raise ValueError(
                f"MoonEP token capacity {self.num_max_tokens_per_rank} exceeded by {num_tokens}"
            )
        if self.communication_options["validate_routing"]:
            if topk_expert_ids_TK.shape != (
                num_tokens,
                self.top_k,
            ) or topk_scores_TK.shape != (num_tokens, self.top_k):
                raise ValueError(
                    "MoonEP routing ids/scores must have shape [tokens, top_k]"
                )
            if topk_expert_ids_TK.dtype not in (torch.int32, torch.int64):
                raise ValueError("MoonEP routing ids must be integers")
            if topk_expert_ids_TK.numel() and not bool(
                (
                    (topk_expert_ids_TK >= 0) & (topk_expert_ids_TK < self.num_experts)
                ).all()
            ):
                raise ValueError(
                    f"MoonEP routing ids must lie in [0, {self.num_experts})"
                )
        num_padding_tokens = self.num_max_tokens_per_rank - num_tokens
        source_input, topk_scores, topk_expert_ids = (
            x_TD,
            topk_scores_TK,
            topk_expert_ids_TK,
        )
        if num_padding_tokens:
            padding = (0, 0, 0, num_padding_tokens)
            source_input = functional.pad(source_input, padding)
            topk_scores = functional.pad(topk_scores, padding)
            topk_expert_ids = functional.pad(topk_expert_ids, padding)
        # Count IDs after padding. Each extra token adds top_k slots to expert 0.
        tokens_per_expert = torch.zeros(
            self.num_experts, dtype=torch.int32, device=topk_expert_ids.device
        )
        tokens_per_expert.scatter_add_(
            0,
            topk_expert_ids.flatten().long(),
            torch.ones_like(topk_expert_ids.flatten(), dtype=torch.int32),
        )
        return source_input, topk_scores, topk_expert_ids, tokens_per_expert

    def dispatch(
        self, x_TD, topk_scores_TK, topk_expert_ids_TK, routing_map_TE
    ):  # noqa: N803
        num_tokens = x_TD.shape[0]
        (
            source_input,
            topk_scores,
            topk_expert_ids,
            tokens_per_expert,
        ) = self._prepare_dispatch(
            x_TD, topk_scores_TK, topk_expert_ids_TK, routing_map_TE
        )
        (
            dispatched_input,
            route_weights,
            group_end_offsets,
            comm_plan,
            tail,
            host_ends,
        ) = ops.dispatch_tokens(
            self.runtime,
            source_input,
            topk_scores,
            topk_expert_ids,
            tokens_per_expert,
        )
        return (
            dispatched_input,
            group_end_offsets.diff(prepend=group_end_offsets.new_zeros(1)),
            MoonEPDispatchMetadata(
                comm_plan,
                tail,
                host_ends,
                route_weights,
                group_end_offsets,
                num_tokens,
            ),
        )

    def combine(self, routed_output_RD, metadata, x_TD):  # noqa: N803
        """Combine already weighted expert outputs and remove static padding."""
        return ops.combine_tokens(
            self.runtime,
            routed_output_RD=routed_output_RD,
            metadata=metadata,
            dtype=x_TD.dtype,
        )


class MoonEPRoutedExperts(RoutedExperts):
    """Use FSDP2-managed GroupedLinear parameters with shared MoonEP transport buffers."""

    w13: GroupedLinear
    w2: GroupedLinear
    token_dispatcher: MoonEPTokenDispatcher
    activation_fn: Callable
    _remat_module_fqn: str
    remat_should_recompute: Callable[[str], bool]
    remat_region_name: Callable[[str], str]
    weight_projections: tuple = ()

    @dataclass(kw_only=True, slots=True)
    class Config(RoutedExperts.Config):
        def __post_init__(self):
            RoutedExperts.Config.__post_init__(self)
            config = cast(RoutedExperts.Config, self)
            if not isinstance(config.w13, GroupedLinear.Config) or not isinstance(
                config.w2, GroupedLinear.Config
            ):
                raise ValueError("MoonEP requires GroupedLinear experts")
            dispatcher = config.token_dispatcher
            precision = (
                dispatcher.expert_precision
                if isinstance(dispatcher, MoonEPTokenDispatcher.Config)
                else "bf16"
            )
            if precision == "bf16":
                allowed = (GroupedLinear.Config, AscendGroupedLinear.Config)
                if any(type(w) not in allowed for w in (config.w13, config.w2)):
                    raise ValueError(
                        "MoonEP cannot use W4A8 QAT or other projection transforms "
                        "without a matching expert_precision"
                    )
            else:
                from .low_precision import check_projections

                check_projections(precision, config.w13, config.w2)
            if config.output_postprocess is not None:
                raise ValueError("MoonEP does not support expert output_postprocess")

    def _init_self_buffers(self, *, buffer_device=None):
        if self.w2.weight.device.type != "npu":
            raise ValueError("MoonEP expert pools require NPU initialization")
        super()._init_self_buffers(buffer_device=buffer_device)

    @property
    def projection_shapes(self):
        """Describe logical projections independently of FSDP parameter shards."""
        return (
            (2 * self.w13.out_features, self.w13.in_features),
            (self.w2.out_features, self.w2.in_features),
        )

    def bind_runtime(self, runtime: MoonEPRuntime):
        """Bind this layer's FSDP-managed modules to the shared projections."""
        self.weight_projections = runtime.bind(self.w13, self.w2)
        self.token_dispatcher.runtime = runtime

    def unbind_runtime(self, runtime: MoonEPRuntime):
        """Drop borrowed projection views before their shared storage is released."""
        if self.token_dispatcher.runtime is runtime:
            self.token_dispatcher.runtime = None
            self.weight_projections = ()

    def forward(
        self,
        x_TD,  # noqa: N803
        topk_scores_TK,  # noqa: N803
        topk_expert_ids_TK,  # noqa: N803
        routing_map_TE,  # noqa: N803
        *,
        padding_mask_T=None,  # noqa: N803
    ):
        del padding_mask_T
        if not self.weight_projections:
            raise RuntimeError("MoonEP experts require an active MoonEPExecution")
        with maybe_set_sparse_mesh():
            return ops.routed_experts(
                self.token_dispatcher,
                activation=self.activation_fn,
                projections=self.weight_projections,
                x_TD=x_TD,
                scores_TK=topk_scores_TK,
                ids_TK=topk_expert_ids_TK,
                routing_map_TE=routing_map_TE,
                w13_E2FD=local_weight(self.w13.weight),
                w2_EDF=local_weight(self.w2.weight),
                region=self.remat_region_name("moonep_experts"),
                recompute=bool(self._remat_module_fqn)
                and self.remat_should_recompute("moonep_experts"),
            )


@override(
    target=RoutedExperts.Config,
    description="Ascend MoonEP expert dispatch, computation and combine",
)
def npu_moonep(config, *, num_max_tokens_per_rank, options):
    """Replace the dispatcher and its owning experts in a single override."""
    dispatcher = config.token_dispatcher
    if type(dispatcher) not in (
        LocalTokenDispatcher.Config,
        AllToAllTokenDispatcher.Config,
        MoonEPTokenDispatcher.Config,
    ):
        raise ValueError(f"MoonEP cannot replace {type(dispatcher).__qualname__}")
    dispatcher = derive(
        dispatcher,
        MoonEPTokenDispatcher.Config,
        hidden_dim=config.w13.in_features,
        num_max_tokens_per_rank=num_max_tokens_per_rank,
        **options,
    )
    experts = derive(config, MoonEPRoutedExperts.Config, token_dispatcher=dispatcher)
    if dispatcher.expert_precision == "bf16":
        # Quantized recipes already selected their grouped kernels via transforms.
        if type(experts.w13) is GroupedLinear.Config:
            experts.w13 = npu_grouped_linear(experts.w13)
        if type(experts.w2) is GroupedLinear.Config:
            experts.w2 = npu_grouped_linear(experts.w2)
    return experts
