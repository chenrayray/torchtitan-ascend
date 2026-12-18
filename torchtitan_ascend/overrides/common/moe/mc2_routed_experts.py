# SPDX-License-Identifier: BSD-3-Clause
"""Ascend MC2 routed experts with fused communication and grouped matmul."""

from dataclasses import dataclass
from typing import cast

import torch
import torch_remat as remat
from torchtitan.config import derive, override
from torchtitan.distributed.spmd_types import maybe_set_sparse_mesh, spmd_sparse_mesh
from torchtitan.models.common.linear import GroupedLinear
from torchtitan.models.common.moe import RoutedExperts
from torchtitan.models.common.moe.token_dispatcher import AllToAllTokenDispatcher

from torchtitan_ascend import device as _ascend_device
from torchtitan_ascend.overrides.common.moe.mc2_gmm import (
    all2all_grouped_matmul,
    grouped_matmul_all2all,
    init_mc2_process_group,
    is_live_process_group,
    is_mc2_graph_mode,
    MC2DispatchMetadata,
    prepare_mc2_metadata,
    RoutedInputReplay,
)
from torchtitan_ascend.overrides.common.moe.permute import permute, unpermute


def get_device_name() -> str:
    return _ascend_device.get_device_name()


class AscendMC2RoutedExperts(RoutedExperts):
    """Replace the native RoutedExperts EP path with MC2 fused kernels.

    Fuse dispatch, expert regrouping and w13 in all2all_grouped_matmul;
    fuse w2, inverse regrouping and return in grouped_matmul_all2all.
    Local token permute/unpermute and activation remain separate.
    Read inherited weights directly, preserving native parameter layouts,
    and use custom autograd instead of the GroupedLinear forward path.
    Weights and activations must be BF16.

    With no EP or EP size 1, use the native forward. The MC2 path does not
    support output_postprocess or SPMD typing yet. The fused dispatch/w13
    and w2/combine segments follow the dispatcher remat policy as whole regions.
    The default policy retains both, including w13 fused with dispatch.
    """

    isolate_process_group: bool = False

    output_postprocess: torch.nn.Module | None
    token_dispatcher: AllToAllTokenDispatcher
    w13: GroupedLinear
    w2: GroupedLinear
    activation_fn: torch.nn.Module

    @staticmethod
    def dispatch_matmul(*, inputs, weights, group, metadata, replay_routed_input):
        return all2all_grouped_matmul(
            inputs, weights, group, metadata, replay_routed_input=replay_routed_input
        )

    @staticmethod
    def matmul_combine(*, inputs, weights, group, metadata):
        return grouped_matmul_all2all(inputs, weights, group, metadata)

    @dataclass(kw_only=True, slots=True)
    class Config(RoutedExperts.Config):
        # Apply only on layers whose dispatch region is retained by torch_remat.
        recompute_routed_input: bool = False
        # GraphTrainer must set isolate_process_group=True to avoid HCCL stream/precision issues.
        isolate_process_group: bool = False

        def __post_init__(self) -> None:
            RoutedExperts.Config.__post_init__(self)
            config = cast(RoutedExperts.Config, self)
            if (
                type(config.w13) is not GroupedLinear.Config
                or type(config.w2) is not GroupedLinear.Config
            ):
                raise ValueError("MC2 requires plain GroupedLinear experts")

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        if (
            self.w13.weight.dtype is not torch.bfloat16
            or self.w2.weight.dtype is not torch.bfloat16
        ):
            raise ValueError(
                "MC2 requires BF16 expert weights; set training.dtype='bfloat16'."
            )
        self.recompute_routed_input = config.recompute_routed_input
        self.isolate_process_group = config.isolate_process_group
        self.allow_mixed_dtype = get_device_name().startswith("Ascend950")

    def _parallelize(self, parallelism_context):
        super()._parallelize(parallelism_context)
        if self.isolate_process_group:
            ep_mesh = parallelism_context.get_optional_mesh("ep")
            if ep_mesh is not None and ep_mesh.size() > 1:
                self._mc2_source_group = ep_mesh.get_group()
                self._mc2_process_group = init_mc2_process_group(self._mc2_source_group)

    def _resolve_mc2_process_group(self, ep_group):
        if not self.isolate_process_group:
            return ep_group
        group = getattr(self, "_mc2_process_group", None)
        if group is None:
            raise RuntimeError(
                "Dedicated MC2 process group is not bound. "
                "Parallelize the model before running MC2."
            )
        if self._mc2_source_group is not ep_group:
            raise RuntimeError(
                "The EP process group changed after MC2 initialization. "
                "Rebuild and parallelize the model for the new EP group."
            )
        if not is_live_process_group(group):
            raise RuntimeError(
                "The dedicated MC2 process group is no longer active. "
                "Rebuild and parallelize the model before running MC2."
            )
        return group

    def forward(
        self,
        x_TD: torch.Tensor,
        topk_scores_TK: torch.Tensor,
        topk_expert_ids_TK: torch.Tensor,
        num_local_tokens_per_expert_E: torch.Tensor,
        *,
        padding_mask_T: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Permute -> dispatch/w13 -> activation -> w2/return -> unpermute.

        Padding rows participate in communication and expert computation, as
        in upstream RoutedExperts; the mask does not remove physical rows.
        """
        if x_TD.dtype is not torch.bfloat16:
            raise ValueError("MC2 requires BF16 activations.")
        sparse_mesh = spmd_sparse_mesh()
        ep_mesh = None if sparse_mesh is None else sparse_mesh["ep"]
        if ep_mesh is None or ep_mesh.size() == 1:
            return super().forward(
                x_TD,
                topk_scores_TK,
                topk_expert_ids_TK,
                num_local_tokens_per_expert_E,
                padding_mask_T=padding_mask_T,
            )

        if self.output_postprocess is not None:
            raise NotImplementedError(
                "MC2 does not support output_postprocess because w2 and return communication are fused."
            )

        if is_mc2_graph_mode(
            x_TD, topk_scores_TK, topk_expert_ids_TK, num_local_tokens_per_expert_E
        ):
            if not self.isolate_process_group:
                raise ValueError(
                    "AscendMC2RoutedExperts requires isolate_process_group=True when "
                    "tracing/compiling a graph (e.g., GraphTrainer) so MC2 custom ops "
                    "do not share an HCCL communicator with FSDP collectives."
                )
            if self.recompute_routed_input:
                raise NotImplementedError(
                    "recompute_routed_input is not yet supported under GraphTrainer."
                )

        with maybe_set_sparse_mesh():
            metadata = remat.region(
                prepare_mc2_metadata,
                self.token_dispatcher.remat_region_name("metadata"),
                recompute=False,
            )(
                num_local_tokens_per_expert_E,
                group=self._resolve_mc2_process_group(ep_mesh.get_group()),
            )
        recompute_dispatch = self.token_dispatcher.remat_should_recompute("dispatch")
        gate_up_R2F, local_inverse_indices_N = remat.region(
            self._dispatch_w13,
            self.token_dispatcher.remat_region_name("dispatch"),
            recompute=recompute_dispatch,
        )(
            x_TD,
            topk_expert_ids_TK,
            self.w13.weight,
            metadata,
            replay_routed_input=self.recompute_routed_input and not recompute_dispatch,
        )
        remat.recompute_needs_tensor(gate_up_R2F, metadata.offsets_e)

        with maybe_set_sparse_mesh():
            hidden_RF = self.activation_fn(gate_up_R2F, offsets=metadata.offsets_e)

        out_TD = remat.region(
            self._w2_combine,
            self.token_dispatcher.remat_region_name("combine"),
            recompute=self.token_dispatcher.remat_should_recompute("combine"),
        )(
            hidden_RF,
            self.w2.weight,
            metadata,
            local_inverse_indices_N,
            topk_scores_TK,
        )
        if out_TD.dtype != x_TD.dtype:
            remat.recompute_needs_tensor(out_TD)
        return out_TD.type_as(x_TD)

    def _dispatch_w13(
        self,
        x_TD: torch.Tensor,
        topk_expert_ids_TK: torch.Tensor,
        weight_e2FD: torch.Tensor,
        metadata: MC2DispatchMetadata,
        *,
        replay_routed_input: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ep_group = self._resolve_mc2_process_group(spmd_sparse_mesh()["ep"].get_group())
        routed_input_ND, local_inverse_indices_N = permute(x_TD, topk_expert_ids_TK)
        replay = (
            RoutedInputReplay(x_TD, local_inverse_indices_N, topk_expert_ids_TK.size(1))
            if replay_routed_input
            else None
        )

        with maybe_set_sparse_mesh():
            weight_eD2F = weight_e2FD.flatten(1, 2).transpose(-2, -1)
            gate_up_R2F = cast(
                torch.Tensor,
                self.dispatch_matmul(
                    inputs=routed_input_ND,
                    weights=weight_eD2F.contiguous(),
                    group=ep_group,
                    metadata=metadata,
                    replay_routed_input=replay,
                ),
            )
            gate_up_R2F = gate_up_R2F.unflatten(-1, (2, self.w13.out_features))

        return gate_up_R2F, local_inverse_indices_N

    def _w2_combine(
        self,
        hidden_RF: torch.Tensor,
        weight_eDF: torch.Tensor,
        metadata: MC2DispatchMetadata,
        local_inverse_indices_N: torch.Tensor,
        topk_scores_TK: torch.Tensor,
    ) -> torch.Tensor:
        ep_group = self._resolve_mc2_process_group(spmd_sparse_mesh()["ep"].get_group())
        with maybe_set_sparse_mesh():
            weight_eFD = weight_eDF.transpose(-2, -1)
            routed_output_ND = self.matmul_combine(
                inputs=hidden_RF,
                weights=weight_eFD.contiguous(),
                group=ep_group,
                metadata=metadata,
            )
        return unpermute(
            routed_output_ND,
            local_inverse_indices_N,
            probs=topk_scores_TK,
            allow_mixed_dtype=self.allow_mixed_dtype,
        )


@override(
    target=RoutedExperts.Config,
    exact=True,
    description="Ascend MC2 routed experts with fused communication and grouped matmul",
)
def npu_mc2_routed_experts(
    cfg: RoutedExperts.Config,
    *,
    recompute_routed_input: bool = False,
    isolate_process_group: bool = False,
) -> AscendMC2RoutedExperts.Config:
    """Replace the parent config while retaining its existing child configs.

    Activate this instead of the token-dispatcher override: TorchTitan rejects
    separate overrides claiming a parent and its descendant in the same tree.
    On layers that retain dispatch, recompute_routed_input replays token
    exchange and reordering for w13 weight gradients. ``isolate_process_group``
    defaults to ``False`` in Eager and must be set to ``True`` for GraphTrainer.
    """
    return derive(
        cfg,
        AscendMC2RoutedExperts.Config,
        recompute_routed_input=recompute_routed_input,
        isolate_process_group=isolate_process_group,
    )
