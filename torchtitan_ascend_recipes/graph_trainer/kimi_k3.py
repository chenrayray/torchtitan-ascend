# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Optimal 7B FSDP8+EP8+MC2 Ascend Kimi-K3 GraphTrainer recipe and Trainer reference."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace

from torchtitan.components.data import ConcatThenSplitPackingConfig, GrainDataLoader
from torchtitan.components.data.text_datasets import DATASETS
from torchtitan.components.optim import DistMuon
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.experiments.graph_trainer.configs import to_graph_trainer_config
from torchtitan.experiments.graph_trainer.trainer import GraphTrainer
from torchtitan.trainer import Trainer
from torchtitan_recipes.data import c4_document_capacity

from torchtitan_ascend_recipes.models.kimi_k3 import kimi_k3_7b_npu


_MC2_ROUTED_EXPERTS_OVERRIDE = (
    "torchtitan_ascend.overrides.common.moe.mc2_routed_experts.npu_mc2_routed_experts"
)

_GRAPH_CAPTURE_OVERRIDES = (
    "torchtitan_ascend.overrides.kimi_k3.attn_res.npu_attn_res",
)
_REFERENCE_OVERRIDES = (
    *_GRAPH_CAPTURE_OVERRIDES,
    "torchtitan_ascend.overrides.common.norm.npu_rmsnorm",
    "torchtitan_ascend.overrides.common.norm.npu_gated_rmsnorm",
    _MC2_ROUTED_EXPERTS_OVERRIDE,
)
_KDA_OVERRIDE = "torchtitan_ascend.overrides.common.attention.kda.npu_kda"


def _configure_text_reference(config: Trainer.Config) -> Trainer.Config:
    """Configure deterministic text C4 inputs and comparison metrics."""
    config.model.vision_encoder = None
    config.dataloader = GrainDataLoader.Config(
        dataset=ConcatThenSplitPackingConfig(dataset=DATASETS["c4"]),
        max_num_documents=c4_document_capacity(
            config.training.num_tokens_per_microbatch_per_dp_rank
        ),
        shuffle=False,
    )
    config.training = replace(
        config.training, steps=50, disable_accelerator_graphs=True
    )
    config.optim.enable_accelerator_graph = False
    config.debug.seed = 42
    config.debug.deterministic = True
    config.debug.deterministic_warn_only = False
    config.debug.enable_structured_logging = False
    config.metrics.log_freq = 1
    config.metrics.enable_tensorboard = True
    config.metrics.save_tb_folder = "tb"
    config.metrics.disable_color_printing = True
    config.comm.train_timeout_seconds = max(config.comm.train_timeout_seconds, 1800)
    return config


def _map_dist_muon_fsdp_axis(config: GraphTrainer.Config) -> None:
    """Keep DistMuon matrix partitions aligned with SimpleFSDP's ``fsdp`` axis."""
    optimizers = []
    for optimizer in config.optim.optimizer.optimizers:
        if isinstance(optimizer, DistMuon.Config):
            layouts = {}
            for fqn, layout in optimizer.compute_sharding_by_fqn.items():
                axes = dict(layout.shardings_by_mesh_axis)
                if "dp_shard" in axes:
                    axes["fsdp"] = axes["dp_shard"]
                layouts[fqn] = replace(layout, shardings_by_mesh_axis=axes)
            optimizer = replace(optimizer, compute_sharding_by_fqn=layouts)
        optimizers.append(optimizer)
    config.optim = replace(
        config.optim,
        optimizer=replace(config.optim.optimizer, optimizers=optimizers),
    )


def kimi_k3_7b_reference_fsdp8_ep8_mc2() -> Trainer.Config:
    """Ordinary Trainer 7B FSDP8+EP8+MC2 baseline matched to the full graph recipe."""
    config = kimi_k3_7b_npu(
        parallelism=ParallelismConfig(
            data_parallel_shard_degree=8,
            expert_parallel_degree=8,
        ),
        attn_backend="varlen",
    )
    _configure_text_reference(config)
    config.override.imports = [*config.override.imports, *_REFERENCE_OVERRIDES]
    return config


def graph_trainer_kimi_k3_7b_fsdp8_ep8_mc2_full() -> GraphTrainer.Config:
    """Optimal 7B FSDP8+EP8+MC2 full-compile GraphTrainer recipe."""
    from torchtitan_ascend.experiments.graph_trainer.compilation import (
        AscendGraphTrainerCompileConfig,
    )
    from torchtitan_ascend.experiments.graph_trainer.models.kimi_k3 import (
        GraphTrainerKimiK3Model,
    )

    reference = kimi_k3_7b_reference_fsdp8_ep8_mc2()
    config = to_graph_trainer_config(
        deepcopy(reference),
        GraphTrainerKimiK3Model.Config,
    )
    _map_dist_muon_fsdp_axis(config)
    config.compile = AscendGraphTrainerCompileConfig(
        inductor_compilation="full",
        passes=[
            "share_host_sequence_boundaries_pass",
            "gradient_matmul_layout_pass",
        ],
        enable_fsdp_ag_rs_overlap=True,
    )
    for index, entry in enumerate(config.override.imports):
        target, kwargs = (entry, {}) if isinstance(entry, str) else entry
        if target in _GRAPH_CAPTURE_OVERRIDES or target == _KDA_OVERRIDE:
            config.override.imports[index] = (target, {**kwargs, "graph_capture": True})
        elif target == _MC2_ROUTED_EXPERTS_OVERRIDE:
            config.override.imports[index] = (
                target,
                {**kwargs, "isolate_process_group": True},
            )
    return config
