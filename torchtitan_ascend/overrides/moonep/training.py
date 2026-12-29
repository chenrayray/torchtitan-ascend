# SPDX-License-Identifier: BSD-3-Clause
"""Bind MoonEP initialization and teardown to the existing training lifecycle."""

from dataclasses import dataclass, field, replace
from typing import cast

from torchtitan.components.optim import DistMuon
from torchtitan.config import Configurable
from torchtitan.trainer import Trainer

from torchtitan_ascend.config import override_target

from .experts import MoonEPRoutedExperts, npu_moonep
from .runtime import MoonEPRuntime
from .settings import MoonEPConfig

_SPLIT_BACKWARD = {"dualpipev", "zbvzerobubble", "interleavedzerobubble"}


def _topology_tokens(parallelism, num_tokens_per_dp_rank):
    """Only TP and CP partition the tokens of each DP rank."""
    if parallelism.expert_parallel_degree <= 1:
        raise ValueError("Ascend MoonEP requires EP > 1")
    if min(parallelism.tensor_parallel_degree, parallelism.context_parallel_degree) < 1:
        raise ValueError("MoonEP TP and CP degrees must be positive")
    num_token_partitions = (
        parallelism.tensor_parallel_degree * parallelism.context_parallel_degree
    )
    if parallelism.data_parallel_shard_degree != -1 and (
        parallelism.data_parallel_shard_degree
        * num_token_partitions
        % parallelism.expert_parallel_degree
    ):
        raise ValueError("MoonEP requires DP shard * TP * CP divisible by EP")
    return (num_tokens_per_dp_rank + num_token_partitions - 1) // num_token_partitions


class MoonEPExecution(Configurable):
    """Own the local experts' transport from engine build through teardown."""

    @dataclass(kw_only=True, slots=True)
    class Config(Configurable.Config):
        pass

    def __init__(self, config, *, model_parts, pp_schedule, **kwargs):
        from torch.distributed.pipelining.schedules import BACKWARD_WEIGHT

        # Custom CSV schedules can introduce independent W actions.
        for steps in (getattr(pp_schedule, "pipeline_order", None) or {}).values():
            if any(
                a is not None and a.computation_type == BACKWARD_WEIGHT for a in steps
            ):
                raise ValueError("MoonEP requires full backward per microbatch")

        self.runtime: MoonEPRuntime | None = None
        self._experts = tuple(
            dict.fromkeys(
                module
                for part in model_parts
                for module in part.modules()
                if isinstance(module, MoonEPRoutedExperts)
            )
        )
        if not self._experts:
            return

        # Reject incompatible layers before allocating the process-wide heap.
        first = self._experts[0]
        options = first.token_dispatcher.runtime_options()
        projection_shapes = first.projection_shapes
        for expert in self._experts[1:]:
            if (
                expert.token_dispatcher.runtime_options() != options
                or expert.projection_shapes != projection_shapes
            ):
                raise ValueError(
                    "All MoonEP layers must share shapes, EP group and communication settings"
                )
        self.runtime = MoonEPRuntime(**options)
        try:
            self.runtime.allocate(projection_shapes)
            for expert in self._experts:
                expert.bind_runtime(self.runtime)
            self.runtime.start()
        except Exception:
            # The engine can only close this runtime after build() returns.
            self.close()
            raise

    def close(self):
        if self.runtime is None:
            return
        for expert in self._experts:
            expert.unbind_runtime(self.runtime)
        self.runtime.close()
        self.runtime = None
        self._experts = ()


class MoonEPTrainer(Trainer):
    """Trainer with an explicit MoonEP resource owner."""

    @dataclass(kw_only=True, slots=True)
    class Config(Trainer.Config):
        moonep: MoonEPConfig = field(default_factory=MoonEPConfig)

        def __post_init__(self):
            config = cast(Trainer.Config, self)
            parallelism, training = config.parallelism, config.training
            schedule = parallelism.pipeline_parallel_schedule.lower()
            if parallelism.pipeline_parallel_degree > 1 and schedule in _SPLIT_BACKWARD:
                raise ValueError("MoonEP requires full backward per microbatch")
            num_max_tokens_per_rank = _topology_tokens(
                parallelism, training.num_tokens_per_microbatch_per_dp_rank
            )
            if parallelism.tensor_parallel_degree > 1 and any(
                isinstance(optimizer, DistMuon.Config)
                for optimizer in config.optim.optimizer.optimizers
            ):
                raise ValueError("MoonEP TP with DistMuon requires TP=1")
            if (
                config.precision.dtype != "bfloat16"
                or not training.disable_accelerator_graphs
                or parallelism.fsdp_enable_cpu_offloading
            ):
                raise ValueError(
                    "Ascend MoonEP requires BF16, disabled CUDA graphs and no CPU offload"
                )
            if config.dist_moe_runtime is None:
                config.dist_moe_runtime = MoonEPExecution.Config()
            if config.create_seed_checkpoint or not isinstance(
                config.dist_moe_runtime, MoonEPExecution.Config
            ):
                raise ValueError(
                    "MoonEP cannot use seed-checkpoint creation or another EP runtime"
                )
            Trainer.Config.__post_init__(self)

            # Keep the native dispatcher visible to TorchTitan's conflict checks.
            options = self.moonep.options()
            capacity = self.moonep.tokens_per_rank or num_max_tokens_per_rank
            target = override_target(npu_moonep)
            imports = config.override.imports.copy()
            for index, entry in enumerate(imports):
                name = entry if isinstance(entry, str) else entry[0]
                if name == target:
                    imports[index] = (
                        target,
                        {"num_max_tokens_per_rank": capacity, "options": options},
                    )
                    config.override = replace(config.override, imports=imports)
                    break

            # Revalidation after overrides must reflect changes to TP, CP and tokens.
            for _, experts, *_ in config.model.traverse(MoonEPRoutedExperts.Config):
                experts.token_dispatcher = replace(
                    experts.token_dispatcher,
                    num_max_tokens_per_rank=capacity,
                    **options,
                )
