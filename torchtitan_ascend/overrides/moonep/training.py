# SPDX-License-Identifier: BSD-3-Clause
"""Bind MoonEP initialization and teardown to the existing training lifecycle."""

from dataclasses import dataclass, field
from typing import cast

from torchtitan.components.optim import DistMuon
from torchtitan.config import Configurable, derive
from torchtitan.models.common.moe import RoutedExperts
from torchtitan.trainer import Trainer

from .experts import MoonEPRoutedExperts, MoonEPTokenDispatcher
from .runtime import close_runtime, current_runtime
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
    """Start the local experts' shared transport after FSDP and PP setup."""

    @dataclass(kw_only=True, slots=True)
    class Config(Configurable.Config):
        pass

    def __init__(self, config, *, model_parts, pp_schedule, **kwargs):
        from torch.distributed.pipelining.schedules import BACKWARD_WEIGHT

        self.active = any(
            isinstance(module, MoonEPRoutedExperts)
            for part in model_parts
            for module in part.modules()
        )
        try:
            # Custom CSV schedules can introduce independent W actions.
            for steps in (getattr(pp_schedule, "pipeline_order", None) or {}).values():
                for action in steps:
                    if action and action.computation_type == BACKWARD_WEIGHT:
                        raise ValueError("MoonEP requires full backward per microbatch")
            if self.active:
                current_runtime().start()
        except Exception:
            # The engine can only close this runtime after build() returns.
            self.close()
            raise

    def close(self):
        if self.active:
            close_runtime()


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
                training.dtype != "bfloat16"
                or not training.disable_cuda_graphs
                or training.enable_cpu_offload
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
            communication_options = self.moonep.options()
            for _, routed_experts, *_ in config.model.traverse(RoutedExperts.Config):
                routed_experts.token_dispatcher = derive(
                    routed_experts.token_dispatcher,
                    MoonEPTokenDispatcher.Config,
                    hidden_dim=routed_experts.w13.in_features,
                    num_max_tokens_per_rank=self.moonep.tokens_per_rank
                    or num_max_tokens_per_rank,
                    **communication_options,
                )
