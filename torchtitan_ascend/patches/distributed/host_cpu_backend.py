# SPDX-License-Identifier: BSD-3-Clause
"""Scope Host VP Gloo requests and enable Turbo streams after device selection."""

from __future__ import annotations

from contextvars import ContextVar
from functools import cache, wraps

from torchtitan_ascend.patches import patch


# Only the init_distributed call for this engine's CommConfig needs CPU groups.
_host_comm: ContextVar[object | None] = ContextVar("host_vocab_comm", default=None)
_VP_PACKAGE = "torchtitan_ascend.overrides.vocab_parallel."


def needs_host_gloo(comm_config) -> bool:
    return comm_config is not None and _host_comm.get() is comm_config


def _validate_vocab_parallel_engine_config(engine) -> bool:
    """Validate cross-component VP invariants and return whether CPU Gloo is needed."""
    config = engine.config
    override = getattr(config, "override", None)
    if not override or not any(
        (entry if isinstance(entry, str) else entry[0]).startswith(_VP_PACKAGE)
        for entry in override.imports
    ):
        return False

    from torchtitan.models.common.embedding import VocabParallelEmbedding

    model_config = engine.model_config
    vp_nodes = [
        node
        for _, node, *_ in model_config.traverse(VocabParallelEmbedding.Config)
        if getattr(node, "is_vocab_parallel_embedding", False)
    ]
    has_host_table = any(node.requires_cpu_backend for node in vp_nodes)
    # Recipes defer routing to Optim.build. The CLI selects the container directly.
    host_optim = getattr(config.optim, "requires_cpu_backend", False) or getattr(
        config.optim.optimizer, "requires_cpu_backend", False
    )
    host_clipper = getattr(
        config.optim.gradient_clipper, "is_host_vocab_clipper", False
    )
    if not (has_host_table == host_optim == host_clipper):
        raise ValueError(
            "Host VP requires npu_vocab_parallel_embedding(host_by_cpu=True), "
            "npu_host_vocab_optim, and npu_host_vocab_clipper together"
        )
    if not vp_nodes:
        raise ValueError("Explicit vocabulary parallelism matched no layer embedding")

    if config.comm.backend in {"fake", "real_pp_fake_spmd"}:
        raise ValueError("Vocabulary parallelism requires real process groups")
    parallelism = config.parallelism
    if (
        parallelism.tensor_parallel_degree,
        parallelism.context_parallel_degree,
        parallelism.pipeline_parallel_degree,
    ) != (1, 1, 1):
        raise ValueError("Vocabulary parallelism currently requires TP=CP=PP=1")
    if model_config.local_compile.regions:
        raise ValueError("Vocabulary parallelism requires local compilation disabled")
    if (
        not config.training.disable_accelerator_graphs
        or config.optim.enable_accelerator_graph
    ):
        raise ValueError("Vocabulary parallelism requires graph execution disabled")
    if config.optim.ema is not None:
        raise ValueError("Vocabulary parallelism does not support EMA")
    if parallelism.fsdp_enable_cpu_offloading:
        raise ValueError("Vocabulary parallelism requires Titan CPU offload disabled")
    if (
        getattr(config, "create_seed_checkpoint", False)
        or getattr(config, "validator", None) is not None
        or config.sdc_replayer is not None
    ):
        raise ValueError(
            "Vocabulary parallelism does not support seed checkpoints, validation, or SDC replay"
        )
    return has_host_table


@cache
def _enable_host_streams() -> None:
    # Turbo's asynchronous Host copies use accelerator.Stream and stream().
    # Supply the native backend explicitly to avoid CUDA migration.
    import torch
    from fsdp_turbo.utils.device import set_accelerator_compatible

    set_accelerator_compatible(torch.get_device_module("npu"))


@patch(
    target="torchtitan.training_engine:TrainingEngine._initialize_distributed_runtime",
    kind="wrap",
    deferred=True,
)
def _init_runtime_with_host_cpu_backend(original):
    @wraps(original)
    def _initialize_distributed_runtime(self) -> None:
        needs_cpu_backend = _validate_vocab_parallel_engine_config(self)
        needs_streams = getattr(
            self.config.activation_remat, "requires_turbo_host_streams", False
        )
        if not needs_cpu_backend and not needs_streams:
            return original(self)

        import torch.distributed as dist

        token = _host_comm.set(self.config.comm) if needs_cpu_backend else None
        try:
            result = original(self)
        finally:
            if token is not None:
                _host_comm.reset(token)
        if needs_cpu_backend and "cpu:gloo" not in dist.get_backend_config().split(","):
            raise RuntimeError("Host VP requires CPU Gloo on the default process group")
        if self.device.type == "npu":
            _enable_host_streams()
        return result

    return _initialize_distributed_runtime
