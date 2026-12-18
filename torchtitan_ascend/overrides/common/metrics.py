# SPDX-License-Identifier: BSD-3-Clause
"""Shared batch FLOPs logging for TorchTitan v0.4."""

from dataclasses import dataclass
from typing import Any

import torch
from torchtitan.distributed import utils as dist_utils
from torchtitan.distributed.parallelism_context import ParallelismContext
from torchtitan.observability.metrics import MetricsProcessor
from torchtitan.training_engine import TrainingEngine


class BatchFlopsMetricsProcessor(MetricsProcessor):
    @dataclass(kw_only=True, slots=True)
    class Config(MetricsProcessor.Config):
        pass

    parallelism_context: ParallelismContext
    ntokens_since_last_log: int
    flops_engine: TrainingEngine | None = None

    def reset(self) -> None:
        if self.flops_engine is not None:
            self.flops_engine._num_flops_since_last_log = 0
        super().reset()

    def log(
        self,
        step: int,
        global_avg_loss: float,
        global_max_loss: float,
        grad_norm: float,
        extra_metrics: dict[str, Any] | None = None,
    ) -> None:
        previous = self.num_flops_per_token
        engine = self.flops_engine
        if engine is not None:
            mean_flops = engine._num_flops_since_last_log
            context = self.parallelism_context
            if context.dp_enabled:
                dp_mesh = context.get_mesh("dp")
                # HCCL can reduce TFLOPs in FP32 without requiring FP64 support.
                # Reduce the participant count with FLOPs: fake DP returns one rank.
                totals = dist_utils.dist_sum_tensor(
                    torch.tensor(
                        [mean_flops / 1e12, 1.0],
                        dtype=torch.float32,
                        device=engine.device,
                    ),
                    dp_mesh,
                )
                sum_tflops, num_ranks = totals.tolist()
                mean_flops = sum_tflops * 1e12 / num_ranks
            # Reuse the upstream calculation with the observed window average.
            self.num_flops_per_token = mean_flops / self.ntokens_since_last_log
        try:
            super().log(
                step, global_avg_loss, global_max_loss, grad_norm, extra_metrics
            )
        finally:
            self.num_flops_per_token = previous
