# SPDX-License-Identifier: BSD-3-Clause
"""HyperMulticore MegaMoE execution with TorchTitan-owned expert parameters."""

from __future__ import annotations

import logging
import math
import weakref
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, TYPE_CHECKING

import spmd_types as spmd
import torch
import torch_remat as remat
from torchtitan.config import derive, override
from torchtitan.distributed import ParallelismContext
from torchtitan.models.base.module import Module
from torchtitan.models.common.activation import SiTUGLU, SwiGLU
from torchtitan.models.common.linear import GroupedLinear
from torchtitan.models.common.moe import RoutedExperts

from torchtitan_ascend.device import require_device
from torchtitan_ascend.overrides.common.activation.situglu import AscendSiTUGLU
from torchtitan_ascend.overrides.common.activation.swiglu import AscendSwiGLU
from torchtitan_ascend.overrides.common.linear.grouped_linear import AscendGroupedLinear

if TYPE_CHECKING:
    from hyper_multicore import MegaMoeExperts

logger = logging.getLogger(__name__)


class _ExecutionGroup:
    """Collect compatible layers during parallelization, bind before first use."""

    _groups: weakref.WeakValueDictionary = weakref.WeakValueDictionary()

    def __init__(self, context: ParallelismContext) -> None:
        self.context = context
        # Preserve model traversal order across EP ranks when selecting the
        # executor that owns the shared resources.
        self.members: weakref.WeakValueDictionary[
            int, MegaMoeRoutedExperts
        ] = weakref.WeakValueDictionary()
        self.prepared = False

    @classmethod
    def register(
        cls, module: MegaMoeRoutedExperts, context: ParallelismContext
    ) -> _ExecutionGroup:
        key = (
            id(context),
            module.w13.group_size,
            module.w13.in_features,
            module.w2.in_features,
            module.top_k,
            module.dispatch_mode,
            module.situ_beta,
            module.situ_linear_beta,
        )
        group = cls._groups.get(key)
        if group is None:
            group = cls(context)
            cls._groups[key] = group
        if group.prepared:
            raise RuntimeError("Parallelize all MegaMoE layers before first forward")
        group.members[id(module)] = module
        return group

    def prepare(self) -> None:
        if self.prepared:
            return
        executors = [module._executor for module in self.members.values()]
        if any(executor is None for executor in executors):
            raise RuntimeError("Configure all MegaMoE layers before sharing resources")
        from hyper_multicore import MegaMoeExperts

        MegaMoeExperts.share_execution_resources(executors)
        self.prepared = True
        logger.info(
            "Hyper MegaMoE shared execution resources across %s layers", len(executors)
        )


class MegaMoeRoutedExperts(Module):
    """Fuse dispatch, supported gated experts and combine with native state ownership.

    W13 retains ``[E, 2, F, D]`` and W2 retains ``[E, D, F]``. MegaMoE's
    external-parameter EOI interface consumes views of contiguous BF16 weights.
    Weights and activations must be BF16. Router scores already include the
    model's normalization and scaling.
    """

    remat_region_name: Callable[[str], str]
    remat_should_recompute: Callable[[str], bool]

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        w13: GroupedLinear.Config
        w2: GroupedLinear.Config
        top_k: int
        dispatch_mode: Literal["push", "pull"] = "push"
        situ_beta: float | None = None
        situ_linear_beta: float | None = None

        def __post_init__(self) -> None:
            if self.w13.group_size != self.w2.group_size:
                raise ValueError("MegaMoE projections must have the same expert count")
            if self.w13.num_linears != 2 or self.w2.num_linears != 1:
                raise ValueError(
                    "MegaMoE requires stacked gate/up and one down projection"
                )
            if (
                self.w13.in_features != self.w2.out_features
                or self.w13.out_features != self.w2.in_features
            ):
                raise ValueError("MegaMoE projection dimensions do not match")
            if not 0 < self.top_k <= self.w13.group_size:
                raise ValueError("MegaMoE top_k must be within the expert count")
            if self.dispatch_mode not in ("push", "pull"):
                raise ValueError("MegaMoE dispatch_mode must be push or pull")
            if self.situ_beta is not None:
                if not math.isfinite(self.situ_beta) or self.situ_beta <= 0:
                    raise ValueError("MegaMoE SiTUGLU beta must be finite and positive")
                if self.w2.in_features % 16:
                    raise ValueError(
                        "MegaMoE SiTUGLU requires an intermediate size divisible by 16"
                    )
            if self.situ_linear_beta is not None and (
                self.situ_beta is None
                or not math.isfinite(self.situ_linear_beta)
                or self.situ_linear_beta <= 0
            ):
                raise ValueError(
                    "MegaMoE SiTUGLU linear_beta requires positive beta and linear_beta"
                )

    def __init__(self, config: Config) -> None:
        super().__init__()
        require_device(
            "Ascend910B", "Ascend950", feature="Hyper MegaMoE TorchTitan adapter"
        )
        self.w13 = config.w13.build()
        self.w2 = config.w2.build()
        if (
            self.w13.weight.dtype is not torch.bfloat16
            or self.w2.weight.dtype is not torch.bfloat16
        ):
            raise ValueError(
                "Hyper MegaMoE requires BF16 expert weights; "
                "set training.dtype='bfloat16'."
            )
        self.top_k = config.top_k
        self.dispatch_mode = config.dispatch_mode
        self.situ_beta = config.situ_beta
        self.situ_linear_beta = config.situ_linear_beta
        self._executor: MegaMoeExperts | None = None
        self._execution_group: _ExecutionGroup | None = None

    def _parallelize(self, parallelism_context: ParallelismContext) -> None:
        """Bind an explicit EP group after TorchTitan establishes its meshes."""
        if (
            parallelism_context.tp != 1
            or parallelism_context.cp != 1
            or parallelism_context.pp != 1
            or parallelism_context.ep <= 1
        ):
            raise ValueError("MegaMoE adapter requires TP=CP=PP=1 and EP>1")
        super()._parallelize(parallelism_context)
        # HyperMulticore/native libraries remain optional for ordinary recipes.
        from hyper_multicore import MegaMoeExperts, SiTUGLUParameters
        from hyper_multicore.experimental import MegaMoeTuningOptions

        group = parallelism_context.get_mesh("ep").get_group()
        executor = MegaMoeExperts(
            hidden_size=self.w13.in_features,
            intermediate_size=self.w2.in_features,
            num_experts=self.w13.group_size,
            top_k=self.top_k,
            ep_group=group,
            activation=(
                SiTUGLUParameters(
                    beta=self.situ_beta, linear_beta=self.situ_linear_beta or 0.0
                )
                if self.situ_beta is not None
                else None
            ),
            tuning_options=MegaMoeTuningOptions(dispatch_mode=self.dispatch_mode),
        )
        execution_group = _ExecutionGroup.register(self, parallelism_context)
        self._executor = executor
        self._execution_group = execution_group
        logger.info(
            "Hyper MegaMoE bound: EP=%s, experts=%s, top_k=%s, layout=EOI, mode=%s",
            group.size(),
            self.w13.group_size,
            self.top_k,
            self.dispatch_mode,
        )

    def close(self) -> None:
        """Release execution resources after backward; keep owned parameters intact."""
        executor = self._executor
        if executor is not None:
            executor.close()
            self._executor = None
        if self._execution_group is not None:
            self._execution_group.members.pop(id(self), None)
            self._execution_group = None

    def forward(
        self,
        x_TD: torch.Tensor,
        topk_scores_TK: torch.Tensor,
        topk_expert_ids_TK: torch.Tensor,
        num_local_tokens_per_expert_E: torch.Tensor,
        *,
        padding_mask_T: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Consume the unchanged router's IDs and differentiable scores.

        Like the stock RoutedExperts, compute padding rows too; the model loss
        masks them. Let MegaMoE derive its exact dispatch histogram from IDs.
        No EP gradient division is added: TorchTitan normalizes by global tokens.
        """
        del num_local_tokens_per_expert_E, padding_mask_T
        executor = self._executor
        if executor is None:
            raise RuntimeError("Parallelize the MegaMoE adapter before forward")
        if x_TD.dtype is not torch.bfloat16:
            raise ValueError("Hyper MegaMoE requires BF16 activations.")
        if self._execution_group is not None:
            self._execution_group.prepare()
        # EP ranks replay the fused call in the same block order as forward.
        output = remat.region(
            self._execute,
            self.remat_region_name("megamoe"),
            recompute=self.remat_should_recompute("megamoe"),
        )(
            executor,
            x_TD,
            topk_scores_TK,
            topk_expert_ids_TK,
            self.w13.weight,
            self.w2.weight,
        )
        remat.recompute_needs_tensor(output)
        if spmd.is_type_checking():
            spmd.assert_type_like(output, x_TD)
        return output

    @staticmethod
    def _execute(
        executor: MegaMoeExperts,
        x_TD: torch.Tensor,
        topk_scores_TK: torch.Tensor,
        topk_expert_ids_TK: torch.Tensor,
        weight_gate_up_E2FD: torch.Tensor,
        weight_down_EDF: torch.Tensor,
    ) -> torch.Tensor:
        # The enclosing routed-expert boundary checks SPMD placements.
        with spmd.no_typecheck():
            return executor(
                x_TD.contiguous(),
                topk_ids=topk_expert_ids_TK.contiguous(),
                topk_weights=topk_scores_TK.float().contiguous(),
                expert_weights=(
                    weight_gate_up_E2FD.flatten(1, 2).contiguous(),
                    weight_down_EDF.contiguous(),
                ),
            ).to(x_TD.dtype)


@override(
    target=RoutedExperts.Config,
    exact=True,
    description="Hyper MegaMoE dispatch, expert compute and combine with native weights",
)
def npu_megamoe(
    cfg: RoutedExperts.Config, *, dispatch_mode: Literal["push", "pull"] = "push"
) -> MegaMoeRoutedExperts.Config:
    """Keep weight configs/sharding; reject unsupported expert math explicitly."""
    activation = cfg.activation_fn
    is_situ = type(activation) in (SiTUGLU.Config, AscendSiTUGLU.Config)
    if not is_situ and type(activation) not in (SwiGLU.Config, AscendSwiGLU.Config):
        raise ValueError("Hyper MegaMoE supports SwiGLU and SiTUGLU experts only")
    if cfg.output_postprocess is not None:
        raise ValueError(
            "Hyper MegaMoE override does not support expert postprocessing"
        )
    linear_configs = (GroupedLinear.Config, AscendGroupedLinear.Config)
    if type(cfg.w13) not in linear_configs or type(cfg.w2) not in linear_configs:
        raise ValueError(
            "Hyper MegaMoE requires unmodified GroupedLinear or AscendGroupedLinear projections"
        )
    return derive(
        cfg,
        MegaMoeRoutedExperts.Config,
        top_k=cfg.token_dispatcher.top_k,
        dispatch_mode=dispatch_mode,
        situ_beta=activation.beta if is_situ else None,
        situ_linear_beta=activation.linear_beta if is_situ else None,
    )
