# SPDX-License-Identifier: BSD-3-Clause
"""Route host vocabulary rows through TorchTitan's optimizer lifecycle."""

from __future__ import annotations

import math
import re
import weakref
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import torch
from fsdp_turbo.optimizer.cpu_sparse_optimizer import VocabSparseAdam
from torch.distributed.tensor import DTensor
from torchtitan.components.optim import Adam, AdamW, Optim, OptimizersContainer
from torchtitan.components.optim.optim import GradientClipper
from torchtitan.components.optim.optimizer import BaseOptimizer
from torchtitan.config import derive, override
from torchtitan.distributed import ParallelismContext

if TYPE_CHECKING:
    from fsdp_turbo.distributed.vocab_parallel.vocab_sparse_grad import VocabRowGrad


class _HostVocabSparseAdam(VocabSparseAdam, BaseOptimizer):
    """Build Turbo's sparse update from a named TorchTitan parameter group."""

    @dataclass(kw_only=True, slots=True)
    class Config(BaseOptimizer.Config):
        row_grads: Mapping[torch.nn.Parameter, VocabRowGrad]
        lr: float
        betas: tuple[float, float]
        eps: float

        def __post_init__(self) -> None:
            # Host-only groups bypass Adam's constructor.
            if not math.isfinite(self.lr) or self.lr < 0:
                raise ValueError("Host SparseAdam lr must be finite and non-negative")
            if len(self.betas) != 2 or not all(0 <= beta < 1 for beta in self.betas):
                raise ValueError("Host SparseAdam betas must be a pair in [0, 1)")
            if not math.isfinite(self.eps) or self.eps <= 0:
                raise ValueError("Host SparseAdam eps must be finite and positive")

    def __init__(self, config: Config, *, params) -> None:
        VocabSparseAdam.__init__(
            self,
            params,
            row_grads=config.row_grads,
            lr=config.lr,
            betas=config.betas,
            eps=config.eps,
        )


class _HostVocabOptimizersContainer(OptimizersContainer):
    """Expose sparse moment keys before Titan unflattens a cold checkpoint."""

    optimizers: list[torch.optim.Optimizer]

    @dataclass(kw_only=True, slots=True)
    class Config(OptimizersContainer.Config):
        pass

    def load_state_dict(self, state_dict) -> None:
        for optimizer in self.optimizers:
            if isinstance(optimizer, VocabSparseAdam):
                optimizer.prepare_checkpoint()
        super().load_state_dict(state_dict)


class _HostVocabGradientClipper(GradientClipper):
    """Clip ordinary and owner-local row gradients with one global L2 norm."""

    @dataclass(kw_only=True, slots=True)
    class Config(GradientClipper.Config):
        row_grads: Mapping[torch.nn.Parameter, VocabRowGrad] = field(
            default_factory=dict
        )

    def __init__(self, config: Config) -> None:
        super().__init__(config)
        if not config.row_grads:
            raise ValueError("Host VP clipping requires materialized row gradients")
        self.row_grads = config.row_grads

    @torch.no_grad()
    def clip_grad_norm_(
        self,
        parameters: list[torch.nn.Parameter],
        max_norm: float | int,
        *,
        parallelism_context: ParallelismContext,
    ) -> torch.Tensor:
        from fsdp_turbo.distributed.vocab_parallel.vocab_sparse_grad import (
            add_vocab_grad_norm_stat,
        )

        # Start the final VDP sync before dense norms so SparseAdam can reuse it.
        ledgers = [ledger for p, ledger in self.row_grads.items() if p.requires_grad]
        for ledger in ledgers:
            ledger.start_replica_sync()

        # Preserve Titan's per-mesh DTensor reductions for ordinary parameters.
        dense_by_mesh = defaultdict(list)
        for param in parameters:
            grad = param.grad
            if grad is not None and param not in self.row_grads:
                mesh = grad.device_mesh if isinstance(grad, DTensor) else None
                dense_by_mesh[mesh].append(param)

        device = parallelism_context.get_mesh("dp").device_type
        dense_squared_norm = torch.zeros((), dtype=torch.float32, device=device)
        for group in dense_by_mesh.values():
            norm = torch.nn.utils.get_total_norm([p.grad for p in group], foreach=True)
            if isinstance(norm, DTensor):
                norm = norm.full_tensor()
            dense_squared_norm.add_(norm.square())

        total_norm = add_vocab_grad_norm_stat(dense_squared_norm, ledgers, 2.0).sqrt()
        for group in dense_by_mesh.values():
            torch.nn.utils.clip_grads_with_norm_(
                group, max_norm, total_norm, foreach=True
            )
        coefficient = (max_norm / (total_norm + 1e-6)).clamp(max=1.0).item()
        for ledger in ledgers:
            ledger.scale(coefficient)
        return total_norm


def _route_host_vocab_parameters(
    config: OptimizersContainer.Config,
    model: torch.nn.Module,
    row_grads: Mapping[torch.nn.Parameter, VocabRowGrad],
) -> _HostVocabOptimizersContainer.Config:
    """Keep native first-match routing, selecting sparse rows before dense configs."""
    claimed = set()
    sparse_configs = []
    dense_configs = []
    parameter_names = {param: name for name, param in model.named_parameters()}
    for optimizer_config in config.optimizers:
        group = OptimizersContainer._build_param_group(model, optimizer_config, claimed)
        host_params = [param for param in group["params"] if param in row_grads]
        has_dense_params = len(host_params) < len(group["params"])
        if host_params:
            if type(optimizer_config) not in (Adam.Config, AdamW.Config):
                raise ValueError(
                    "Host vocabulary parameters require an Adam or AdamW configuration "
                    "to supply lr, betas, and eps"
                )
            # Shared AdamW decay still applies to the dense parameters in this group.
            if optimizer_config.weight_decay != 0 and not has_dense_params:
                raise ValueError("A Host-only optimizer group requires weight_decay=0")
            if optimizer_config.moment_dtype != "parameter":
                raise ValueError("Host SparseAdam requires moment_dtype='parameter'")
            pattern = (
                "^(?:"
                + "|".join(re.escape(parameter_names[param]) for param in host_params)
                + ")$"
            )
            sparse_configs.append(
                derive(
                    optimizer_config,
                    _HostVocabSparseAdam.Config,
                    pattern=pattern,
                    row_grads=row_grads,
                )
            )
        if has_dense_params:
            dense_configs.append(optimizer_config)
    return derive(
        config,
        _HostVocabOptimizersContainer.Config,
        optimizers=[*sparse_configs, *dense_configs],
    )


def _release_host_rows(rows: tuple[VocabRowGrad, ...], device: torch.device) -> None:
    # A failed backward may leave copies into pinned host buffers in flight.
    torch.accelerator.synchronize(device)
    for ledger in rows:
        ledger.clear()


@override(target=GradientClipper.Config, fqns=["optim.gradient_clipper"])
def npu_host_vocab_clipper(
    config: GradientClipper.Config,
) -> _HostVocabGradientClipper.Config:
    """Claim only the clipping policy, leaving sibling overrides independent."""
    if type(config) is not GradientClipper.Config:
        raise ValueError("Host VP requires the default GradientClipper")
    return _HostVocabGradientClipper.Config()


def with_host_vocab_optim(config: Optim.Config) -> Optim.Config:
    """Bind the materialized tables at build time without replacing the Optim owner."""
    base = type(config)

    class HostVocabOptimConfig(base):
        __slots__ = ()

        def build(self: Optim.Config, *, model_parts, **kwargs):
            from fsdp_turbo.distributed.vocab_parallel import host_vocab_row_grads

            if type(self.optimizer) is not OptimizersContainer.Config:
                raise ValueError("Host VP requires the default OptimizersContainer")
            if not isinstance(self.gradient_clipper, _HostVocabGradientClipper.Config):
                raise ValueError("Host VP requires its joint gradient clipper")
            (model,) = model_parts
            rows = host_vocab_row_grads(model)
            if not any(param.requires_grad for param in rows):
                raise ValueError("Host VP requires a trainable Host vocabulary")
            runtime = replace(
                self,
                optimizer=_route_host_vocab_parameters(self.optimizer, model, rows),
                gradient_clipper=replace(self.gradient_clipper, row_grads=rows),
            )
            optim = base.build(runtime, model_parts=model_parts, **kwargs)
            device = torch.device("npu", torch.accelerator.current_device_index())
            weakref.finalize(optim, _release_host_rows, tuple(rows.values()), device)
            return optim

    return derive(config, HostVocabOptimConfig)
