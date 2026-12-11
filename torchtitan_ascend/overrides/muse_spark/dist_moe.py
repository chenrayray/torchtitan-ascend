# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Portions derived from TorchTitan retain its BSD-3-Clause license;
# see LICENSE-BSD-3-Clause in the repository root.
"""Muse Spark Dist-MoE on NPU. Experts use npu_grouped_matmul and silu*up.

Runtime reuses upstream ``__init__``. ``torch.device.type`` is immutable, so
NPU init hands that gate a CUDA device and points ``torch.arange`` back at the
real device. Annex ``create_context`` returns a stand-in. No MXFP8 adapt.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from types import SimpleNamespace
from unittest import mock

import torch
import torch_remat as remat
from torchtitan.config import derive, override
from torchtitan.models.common.dist_moe.routed_experts import DistMoeRoutedExperts
from torchtitan.models.common.dist_moe.runtime import DistMoeRuntime

from torchtitan_ascend.overrides.muse_spark.npu_forward import npu_dist_moe_forward


class _NpuDistMoeContext:
    """Annex stand-in. Slot, reset, and close are no-ops."""

    def __init__(self, max_num_local_input_tokens: int) -> None:
        self.max_num_local_input_tokens = max_num_local_input_tokens

    def select_activation_slot(self, *args, **kwargs) -> None:
        del args, kwargs

    def reset(self, *args, **kwargs) -> None:
        del args, kwargs

    def close(self, *args, **kwargs) -> None:
        del args, kwargs


class _StubAnnexConfig:
    """Stand-in for ``dist_moe.Config`` so init does not import the annex."""

    def __init__(self, **kwargs: object) -> None:
        self.__dict__.update(kwargs)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _StubAnnexConfig) and vars(self) == vars(other)


class NpuDistMoeRoutedExperts(DistMoeRoutedExperts):
    # Declared for pyrefly; set by the upstream Dist-MoE Module base.
    _runtime: DistMoeRuntime | None
    remat_region_name: Callable[[str], str]

    @dataclass(kw_only=True, slots=True)
    class Config(DistMoeRoutedExperts.Config):
        pass

    def forward(
        self,
        x_TD: torch.Tensor,
        topk_scores_TK: torch.Tensor,
        topk_expert_ids_TK: torch.Tensor,
        num_local_tokens_per_expert_E: torch.Tensor,
        *,
        padding_mask_T: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self._runtime is None:
            raise RuntimeError("Dist-MoE context is not initialized")
        del padding_mask_T
        out_TD = remat.region(
            npu_dist_moe_forward,
            self.remat_region_name("dist_moe"),
            recompute=False,
        )(
            self,
            x_TD,
            topk_scores_TK,
            topk_expert_ids_TK,
            num_local_tokens_per_expert_E,
        )
        remat.recompute_needs_tensor(out_TD)
        return out_TD


class NpuDistMoeRuntime(DistMoeRuntime):
    @dataclass(kw_only=True, slots=True)
    class Config(DistMoeRuntime.Config):
        pass

    def __init__(self, config: DistMoeRuntime.Config, **kwargs) -> None:
        device = kwargs["device"]
        if device.type != "npu":
            super().__init__(config, **kwargs)
            return
        import torchtitan.models.common.dist_moe.runtime as rt

        real_arange = torch.arange

        def create_context(*, group, config, device):
            del group, device
            return _NpuDistMoeContext(config.max_num_local_input_tokens)

        def arange(*args, **kw):
            if "device" in kw:
                kw["device"] = device
            return real_arange(*args, **kw)

        # The lazy dist_moe proxy imports the CUDA annex on attribute access.
        # Replace the module object. A CUDA device passes the SM100 gate.
        annex = SimpleNamespace(
            Config=_StubAnnexConfig,
            VmmConfig=_StubAnnexConfig,
            create_context=create_context,
        )
        init_kwargs = {**kwargs, "device": torch.device("cuda")}
        with (
            mock.patch.object(rt, "dist_moe", annex),
            mock.patch.object(
                torch.cuda, "get_device_capability", return_value=(10, 0)
            ),
            mock.patch.object(torch, "arange", arange),
        ):
            super().__init__(config, **init_kwargs)


@override(
    target=DistMoeRoutedExperts.Config,
    exact=True,
    description="Muse Spark Dist-MoE experts via npu_grouped_matmul and silu*up",
)
def npu_dist_moe_experts(
    cfg: DistMoeRoutedExperts.Config,
) -> NpuDistMoeRoutedExperts.Config:
    return derive(cfg, NpuDistMoeRoutedExperts.Config)


@override(
    target=DistMoeRuntime.Config,
    exact=True,
    description="Muse Spark Dist-MoE runtime with NPU annex stand-in",
)
def npu_dist_moe_runtime(cfg: DistMoeRuntime.Config) -> NpuDistMoeRuntime.Config:
    return derive(cfg, NpuDistMoeRuntime.Config)
