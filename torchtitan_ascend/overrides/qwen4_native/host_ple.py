# SPDX-License-Identifier: BSD-3-Clause

"""Host-resident vocabulary-parallel PLE table.

The PLE n-gram table is the largest trainable tensor (about 20.5B parameters,
2.56B elements per rank). Keeping the fp32 table shard and its Adam moments on
the host and updating only the rows a step touched frees about 30 GB per rank on
the device (20.5 GB Adam moments plus a 10.2 GB fp32 shard). Routing is
unchanged; only the owner-side lookup and the optimizer state move to the host.

Adapted from FSDPTurbo's vocabulary-parallel implementation
(``fsdp_turbo/distributed/vocab_parallel`` and
``fsdp_turbo/optimizer/cpu_sparse_optimizer.py``), reduced to the single-table
case used here: no replicas, no async staging, no gradient clipping.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch.distributed._functional_collectives import all_to_all_single, wait_tensor
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Shard

from torchtitan.components.optim import Adam
from torchtitan.config import derive, override
from torchtitan.config.parallelism import ParallelismConfig

from torchtitan_ascend.models.qwen3_8_flash_next.embedding import (
    NGramEmbedding,
    NGramTable,
)
from torchtitan_ascend.models.qwen3_8_flash_next.row_sharded_embedding import (
    RowShardedEmbeddingMetadata,
)


class VocabRowGrad:
    """Accumulate the gradient rows routed to this vocabulary owner.

    Rows are collected in the host until the optimizer consumes them, so the
    device never materializes a dense ``[rows, dim]`` gradient for the table.
    """

    def __init__(self, shape: torch.Size) -> None:
        self.shape = shape
        self._parts: list[tuple[torch.Tensor, torch.Tensor]] = []
        self._pending: torch.Tensor | None = None

    def add(self, ids: torch.Tensor, values: torch.Tensor) -> None:
        rows = ids.detach().reshape(-1).long().cpu()
        grads = values.detach().reshape(-1, self.shape[1]).float().cpu()
        self._parts.append((rows, grads))

    def pending(self) -> torch.Tensor | None:
        if not self._parts:
            return self._pending
        ids = torch.cat([part[0] for part in self._parts])
        values = torch.cat([part[1] for part in self._parts])
        self._parts.clear()
        grad = torch.sparse_coo_tensor(ids[None], values, self.shape).coalesce()
        self._pending = (
            grad if self._pending is None else (self._pending + grad).coalesce()
        )
        return self._pending

    def clear(self) -> None:
        self._parts.clear()
        self._pending = None


# Parameters are looked up by identity; the optimizer is built after the table
# moved to host storage, so the registry is populated by then.
_LEDGERS: dict[int, tuple[torch.nn.Parameter, VocabRowGrad]] = {}


def _register(param: torch.nn.Parameter, ledger: VocabRowGrad) -> None:
    _LEDGERS[id(param)] = (param, ledger)


def ledger_of(param: torch.Tensor) -> VocabRowGrad | None:
    entry = _LEDGERS.get(id(param))
    return entry[1] if entry is not None and entry[0] is param else None


class _HostLookup(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, anchor, weight, ids, ledger):
        del anchor
        ctx.ledger = ledger
        ctx.save_for_backward(ids)
        cpu_ids = ids.cpu()
        rows = weight.index_select(0, cpu_ids)
        return rows.to(ids.device)

    @staticmethod
    def backward(ctx: Any, gradient):
        (ids,) = ctx.saved_tensors
        ctx.ledger.add(ids, gradient)
        return None, None, None, None


def host_row_lookup(
    weight_cpu: torch.Tensor, ids: torch.Tensor, ledger: VocabRowGrad
) -> torch.Tensor:
    """Gather CPU rows without connecting the full table to autograd."""
    anchor = torch.empty((), device=ids.device, requires_grad=True)
    return _HostLookup.apply(anchor, weight_cpu.detach(), ids, ledger)


def host_row_sharded_embedding(
    weight_cpu: torch.Tensor,
    metadata: RowShardedEmbeddingMetadata,
    ledger: VocabRowGrad,
    *,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Host-storage variant of ``row_sharded_embedding``.

    Owners gather their rows on the CPU and copy them to the device; the
    all-to-all that returns vectors to the requesters stays on the device.
    The fixed-slot routing gives every rank the same number of slots, so the
    exchange needs no split sizes.
    """
    if metadata.row_mesh.size() == 1:
        rows = host_row_lookup(weight_cpu, metadata.input_ids.reshape(-1), ledger)
        return rows.reshape(*metadata.input_ids.shape, weight_cpu.shape[1]).to(
            dtype or weight_cpu.dtype
        )
    local_vectors = host_row_lookup(weight_cpu, metadata.local_row_ids, ledger)
    local_vectors = local_vectors.to(dtype or weight_cpu.dtype)
    returned_vectors = wait_tensor(
        all_to_all_single(local_vectors, None, None, metadata.row_mesh)
    )
    return F.embedding(metadata.inverse_indices, returned_vectors).reshape(
        *metadata.input_ids.shape, weight_cpu.shape[1]
    )


class HostNGramTable(NGramTable):
    """``NGramTable`` whose rows live in host memory."""

    host_ledger: VocabRowGrad | None

    @dataclass(kw_only=True, slots=True)
    class Config(NGramTable.Config):
        pass

    def _init_self_parameters(self) -> None:
        # Runs after ``to_empty`` and the owner-seeded initialization, so the
        # local shard has real data to copy to the host.
        super()._init_self_parameters()
        if self.row_mesh is None or getattr(self, "host_ledger", None) is not None:
            return
        assert isinstance(self.weight, DTensor)
        local = self.weight.to_local(grad_placements=self.weight.placements)
        if local.is_meta:
            raise RuntimeError(
                "Host PLE table must be materialized before the host copy"
            )
        cpu_local = local.detach().to("cpu")
        # A CPU device mesh keeps the DTensor metadata valid without issuing
        # collectives on it; routing uses the compute mesh directly.
        cpu_mesh = DeviceMesh(
            "cpu", torch.arange(self.row_mesh.size()), _init_backend=False
        )
        host_weight = DTensor.from_local(
            cpu_local,
            cpu_mesh,
            [Shard(0)],
            shape=self.weight.shape,
            stride=(self.embedding_dim, 1),
            run_check=False,
        )
        self.weight = torch.nn.Parameter(host_weight, requires_grad=True)
        self.host_ledger = VocabRowGrad(cpu_local.shape)
        _register(self.weight, self.host_ledger)

    def forward(
        self,
        input: torch.Tensor,
        *,
        routing: RowShardedEmbeddingMetadata | None = None,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        ledger = getattr(self, "host_ledger", None)
        if (
            ledger is not None
            and routing is not None
            and isinstance(self.weight, DTensor)
        ):
            local = self.weight.to_local(grad_placements=self.weight.placements)
            return host_row_sharded_embedding(local, routing, ledger, dtype=dtype)
        return super().forward(input, routing=routing, dtype=dtype)


class HostNGramEmbedding(NGramEmbedding):
    """``NGramEmbedding`` whose hash buffers stay on the compute device.

    The base class places its buffers on the embedding weight's device. The
    host table's weight lives on the CPU, so the buffers must fall back to the
    row mesh's device instead.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(NGramEmbedding.Config):
        pass

    def _init_self_buffers(self, *, buffer_device: torch.device | None = None) -> None:
        if buffer_device is None:
            mesh = getattr(self.ngram_embedding, "row_mesh", None)
            if mesh is not None:
                buffer_device = torch.device(mesh.device_type)
        super()._init_self_buffers(buffer_device=buffer_device)


@override(
    target=NGramEmbedding.Config,
    exact=True,
    description="Host PLE table with hash buffers on the compute device",
)
def host_vp_ngram_embedding(cfg: NGramEmbedding.Config) -> HostNGramEmbedding.Config:
    new = derive(cfg, HostNGramEmbedding.Config)
    new.ngram_embedding = derive(cfg.ngram_embedding, HostNGramTable.Config)
    return new


class HostVocabAdam(Adam):
    """Adam whose PLE state stays in host memory and updates only hit rows."""

    param_groups: list[dict[str, Any]]
    state: dict[Any, dict[str, Any]]

    @dataclass(kw_only=True, slots=True)
    class Config(Adam.Config):
        pass

    def __init__(self, config: Config, *, params) -> None:
        torch.optim.Optimizer.__init__(
            self,
            params,
            defaults={
                "lr": config.lr,
                "betas": config.betas,
                "eps": config.eps,
                "weight_decay": config.weight_decay,
            },
        )
        self._ledgers: dict[int, VocabRowGrad] = {}
        for group in self.param_groups:
            for param in group["params"]:
                ledger = ledger_of(param)
                if ledger is None:
                    raise ValueError(
                        "HostVocabAdam requires a host-resident NGramTable parameter"
                    )
                self._ledgers[id(param)] = ledger

    @staticmethod
    def _local(tensor: torch.Tensor) -> torch.Tensor:
        return tensor.to_local() if isinstance(tensor, DTensor) else tensor

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            for param in group["params"]:
                ledger = self._ledgers[id(param)]
                grad = ledger.pending()
                if grad is None or grad._nnz() == 0:
                    continue
                state = self.state[param]
                if not state:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(param)
                    state["exp_avg_sq"] = torch.zeros_like(param)
                state["step"] += 1
                step = state["step"]
                bias_correction1 = 1 - beta1**step
                bias_correction2 = 1 - beta2**step
                local_param = self._local(param)
                exp_avg = self._local(state["exp_avg"])
                exp_avg_sq = self._local(state["exp_avg_sq"])
                rows = grad.indices()[0]
                values = grad.values()
                avg = exp_avg.index_select(0, rows)
                sq = exp_avg_sq.index_select(0, rows)
                avg.mul_(beta1).add_(values, alpha=1 - beta1)
                sq.mul_(beta2).addcmul_(values, values, value=1 - beta2)
                denom = sq.sqrt().div_(math.sqrt(bias_correction2)).add_(eps)
                # ``avg`` is the running momentum: normalize a copy so the
                # value written back below stays the raw first moment.
                update = avg.div(denom).mul_(-lr / bias_correction1)
                local_param.index_add_(0, rows, update)
                exp_avg.index_copy_(0, rows, avg)
                exp_avg_sq.index_copy_(0, rows, sq)
        return loss

    def zero_grad(self, set_to_none: bool = True) -> None:
        super().zero_grad(set_to_none=set_to_none)
        for ledger in self._ledgers.values():
            ledger.clear()


def npu_host_ple_optimizer(model, parallelism: ParallelismConfig, lr: float) -> Any:
    """Flash-Next optimizer with the host-resident vocabulary-parallel PLE."""
    from torchtitan_ascend_recipes.models.qwen3_8_flash_next import (
        make_dist_muon_optimizer,
    )

    optimizer = make_dist_muon_optimizer(model, parallelism=parallelism, lr=lr)
    replacements = []
    for opt in optimizer.optimizers:
        if not isinstance(opt, Adam.Config):
            replacements.append(opt)
            continue
        target = HostVocabAdam if "ngram_embedding" in opt.pattern else Adam
        replacements.append(
            target.Config(
                pattern=opt.pattern,  # pyrefly: ignore[unexpected-keyword]
                lr=opt.lr,  # pyrefly: ignore[unexpected-keyword]
                betas=opt.betas,  # pyrefly: ignore[unexpected-keyword]
                eps=opt.eps,  # pyrefly: ignore[unexpected-keyword]
                weight_decay=opt.weight_decay,  # pyrefly: ignore[unexpected-keyword]
            )
        )
    optimizer.optimizers = replacements
    return optimizer
