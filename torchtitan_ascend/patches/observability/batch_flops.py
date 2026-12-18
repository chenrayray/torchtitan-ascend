# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# TorchTitan portions retain BSD-3-Clause (see LICENSE).

"""Backport the pre-sharding and CPU microbatch hooks from TorchTitan #4819."""

from contextvars import ContextVar
from functools import wraps
from typing import TYPE_CHECKING

from torchtitan_ascend.patches import patch

if TYPE_CHECKING:
    from torchtitan.training_engine import TrainingEngine

_initializing_engine: ContextVar["TrainingEngine | None"] = ContextVar(
    "batch_flops_engine", default=None
)


@patch(
    target="torchtitan.training_engine:TrainingEngine._initialize_model", deferred=True
)
def initialize_model(original):
    @wraps(original)
    def initialize(self, **kwargs):
        from torchtitan_ascend.overrides.common.metrics import (
            BatchFlopsMetricsProcessor,
        )

        if not isinstance(
            getattr(self.config, "metrics", None), BatchFlopsMetricsProcessor.Config
        ):
            return original(self, **kwargs)
        from torchtitan.models.kimi_k3.model import KimiK3Model

        if not isinstance(self.model_config, KimiK3Model.Config):
            raise ValueError("Batch FLOPs metrics require a Kimi K3 or K3.1 model")
        token = _initializing_engine.set(self)
        try:
            return original(self, **kwargs)
        finally:
            _initializing_engine.reset(token)

    return initialize


@patch(
    target="torchtitan.training_engine:TrainingEngine.forward_backward", deferred=True
)
def forward_backward(original):
    @wraps(original)
    def run(self, *, microbatch_groups, **kwargs):
        estimate = getattr(self, "_batch_flops_estimator", None)
        if estimate is None:
            return original(self, microbatch_groups=microbatch_groups, **kwargs)
        # Read CPU inputs before H2D and outside graph capture and SDC replay.
        num_flops = sum(
            estimate(microbatch.as_input_dict())
            for group in microbatch_groups
            for microbatch in group
        )
        result = original(self, microbatch_groups=microbatch_groups, **kwargs)
        self._num_flops_since_last_log += num_flops
        return result

    return run


@patch(target="torchtitan.trainer:Trainer.__init__", deferred=True)
def initialize_trainer(original):
    @wraps(original)
    def initialize(self, *args, **kwargs):
        original(self, *args, **kwargs)
        if hasattr(self.engine, "_batch_flops_estimator"):
            self.metrics_processor.flops_engine = self.engine

    return initialize
