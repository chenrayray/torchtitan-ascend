# SPDX-License-Identifier: BSD-3-Clause
"""Route host vocabulary rows through TorchTitan's optimizer lifecycle."""

from __future__ import annotations

import math
import re
import weakref
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
from functools import cache
from typing import ClassVar, TYPE_CHECKING

import torch
from torch.distributed.tensor import DTensor
from torch.utils.weak import WeakTensorKeyDictionary
from torchtitan.components.optim import Optim, OptimizersContainer
from torchtitan.components.optim.optim import GradientClipper
from torchtitan.components.optim.optimizer import BaseOptimizer
from torchtitan.config import derive, override
from torchtitan.distributed import ParallelismContext

if TYPE_CHECKING:
    from fsdp_turbo.distributed.vocab_parallel.vocab_sparse_grad import VocabRowGrad


# Optim builds the container and clipper independently. Key by parameter identity.
_ACTIVE_ROW_GRADS = WeakTensorKeyDictionary()


@cache
def _sparse_adam_impl() -> type[BaseOptimizer]:
    from fsdp_turbo.optimizer.cpu_sparse_optimizer import VocabSparseAdam

    class _HostVocabSparseAdam(VocabSparseAdam, BaseOptimizer):
        def load_state_dict(self, state_dict) -> None:
            super().load_state_dict(state_dict)
            # PyTorch adds differentiable=False to defaults on load and Turbo
            # copies it to each group. A second DCP load then requests a key
            # absent from the original sparse checkpoint.
            for group, saved in zip(
                self.param_groups, state_dict["param_groups"], strict=True
            ):
                if "differentiable" not in saved:
                    group.pop("differentiable", None)

    return _HostVocabSparseAdam


@dataclass(kw_only=True, slots=True)
class _SparseAdamConfig(BaseOptimizer.Config):
    """Build Turbo's sparse update from a named TorchTitan parameter group."""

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

    def build(
        self, *, params, parallelism_context: ParallelismContext | None = None
    ) -> BaseOptimizer:
        return _sparse_adam_impl()(
            params, row_grads=self.row_grads, lr=self.lr, betas=self.betas, eps=self.eps
        )


@cache
def _host_container_config(base: type[OptimizersContainer.Config]):
    """Extend the selected container without replacing its build or checkpoint policy."""

    class HostVocabOptimizersContainer(base._owner):
        """Route host vocabulary rows to SparseAdam and expose cold checkpoint keys."""

        optimizers: list[torch.optim.Optimizer]

        @dataclass(kw_only=True, slots=True)
        class Config(base):
            requires_cpu_backend: ClassVar[bool] = True

        def __init__(
            self,
            config: Config,
            *,
            model_parts: list[torch.nn.Module],
            parallelism_context: ParallelismContext | None = None,
            enable_accelerator_graph: bool = False,
        ) -> None:
            from fsdp_turbo.distributed.vocab_parallel import host_vocab_row_grads

            if len(model_parts) != 1:
                raise ValueError("Host VP currently requires PP=1")
            (model,) = model_parts
            rows = host_vocab_row_grads(model)
            if not any(param.requires_grad for param in rows):
                raise ValueError("Host VP requires a trainable Host vocabulary")
            config = _route_host_vocab_parameters(config, model, rows)
            super().__init__(
                config,
                model_parts=model_parts,
                parallelism_context=parallelism_context,
                enable_accelerator_graph=enable_accelerator_graph,
            )
            if torch.accelerator.is_available():
                device = torch.device("npu", torch.accelerator.current_device_index())
                weakref.finalize(self, _release_host_rows, tuple(rows.values()), device)
            # Only publish ledgers once all parameter groups have built successfully.
            _ACTIVE_ROW_GRADS.update(rows)

        def load_state_dict(self, state_dict) -> None:
            from fsdp_turbo.optimizer.cpu_sparse_optimizer import VocabSparseAdam

            for optimizer in self.optimizers:
                if isinstance(optimizer, VocabSparseAdam):
                    optimizer.prepare_checkpoint()
            super().load_state_dict(state_dict)

    return HostVocabOptimizersContainer.Config


class _HostVocabGradientClipper(GradientClipper):
    """Clip ordinary and owner-local row gradients with one global L2 norm."""

    @dataclass(kw_only=True, slots=True)
    class Config(GradientClipper.Config):
        is_host_vocab_clipper: ClassVar[bool] = True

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

        row_grads = {
            p: ledger
            for p in parameters
            if (ledger := _ACTIVE_ROW_GRADS.get(p)) is not None
        }
        if not row_grads:
            raise ValueError("Host VP clipping requires materialized row gradients")

        # Start the final VDP sync before dense norms so SparseAdam can reuse it.
        ledgers = [ledger for p, ledger in row_grads.items() if p.requires_grad]
        for ledger in ledgers:
            ledger.start_replica_sync()

        # Preserve Titan's per-mesh DTensor reductions for ordinary parameters.
        dense_by_mesh = defaultdict(list)
        for param in parameters:
            grad = param.grad
            if grad is not None and param not in row_grads:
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


def _validate_host_group(config: BaseOptimizer.Config, *, host_only: bool) -> None:
    """Validate the options inherited by SparseAdam from a matching group."""
    options = {item.name for item in fields(config)}
    if not {"lr", "betas", "eps"} <= options:
        raise ValueError(
            f"Host VP requires lr, betas, and eps from group {config.pattern!r}. "
            "Place a dedicated Adam or AdamW group for the table before this group."
        )
    if getattr(config, "moment_dtype", "parameter") != "parameter":
        raise ValueError("Host SparseAdam requires moment_dtype='parameter'")
    if getattr(config, "amsgrad", False) or getattr(config, "maximize", False):
        raise ValueError("Host SparseAdam does not support amsgrad or maximize")
    if host_only and getattr(config, "weight_decay", 0) != 0:
        raise ValueError("A Host-only optimizer group requires weight_decay=0")


def _route_host_vocab_parameters(
    config: OptimizersContainer.Config,
    model: torch.nn.Module,
    row_grads: Mapping[torch.nn.Parameter, VocabRowGrad],
) -> OptimizersContainer.Config:
    """Keep native first-match routing, selecting sparse rows before dense configs."""
    container = type(config)._owner
    claimed = set()
    sparse_configs = []
    dense_configs = []
    parameter_names = {param: name for name, param in model.named_parameters()}
    for optimizer_config in config.optimizers:
        group = container._build_param_group(model, optimizer_config, claimed)
        host_params = [param for param in group["params"] if param in row_grads]
        has_dense_params = len(host_params) < len(group["params"])
        if host_params:
            _validate_host_group(optimizer_config, host_only=not has_dense_params)
            pattern = (
                "^(?:"
                + "|".join(re.escape(parameter_names[param]) for param in host_params)
                + ")$"
            )
            sparse_configs.append(
                derive(
                    optimizer_config,
                    _SparseAdamConfig,
                    pattern=pattern,
                    row_grads=row_grads,
                )
            )
        if has_dense_params:
            dense_configs.append(optimizer_config)
    return derive(
        config,
        type(config),
        optimizers=[*sparse_configs, *dense_configs],
    )


def _release_host_rows(rows: tuple[VocabRowGrad, ...], device: torch.device) -> None:
    # A failed backward may leave copies into pinned host buffers in flight.
    torch.accelerator.synchronize(device)
    for ledger in rows:
        ledger.clear()


@override(
    target=OptimizersContainer.Config,
    exact=True,
    fqns=["optim.optimizer"],
    description="Ascend FSDPTurbo Host SparseAdam optimizer routing",
)
def npu_host_vocab_optim(
    config: OptimizersContainer.Config,
) -> OptimizersContainer.Config:
    """Route host vocabulary rows at optimizer build time."""
    return derive(config, _host_container_config(type(config)))


def with_host_vocab_optim(config: Optim.Config) -> Optim.Config:
    """Keep the container visible to exact overrides until Optim is built."""
    base = type(config)

    class HostVocabOptimConfig(base):
        __slots__ = ()
        requires_cpu_backend = True

        def build(self: Optim.Config, **kwargs):
            selected = npu_host_vocab_optim(self.optimizer)
            return base.build(replace(self, optimizer=selected), **kwargs)

    return derive(config, HostVocabOptimConfig)


@override(
    target=GradientClipper.Config,
    exact=True,
    fqns=["optim.gradient_clipper"],
    description="Ascend FSDPTurbo joint dense and Host sparse gradient clipper",
)
def npu_host_vocab_clipper(
    config: GradientClipper.Config,
) -> _HostVocabGradientClipper.Config:
    """Claim only the clipping policy, leaving sibling overrides independent."""
    return _HostVocabGradientClipper.Config()
