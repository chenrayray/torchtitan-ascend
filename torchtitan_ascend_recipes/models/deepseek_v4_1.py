# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This code is based on the DeepSeekV4 implementations from the DeepSeek AI team.
# https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro
#
# Modification points:
# 1. Add the V4.1 NPU debug training recipes;
# 2. Enable RoPE, RMSNorm and SwiGLU overrides;
# 3. Configure packed C4 data, DistMuon plus AdamW for the rest, and FSDP/TP/EP training.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""DeepSeek V4.1 training recipes with Ascend operator overrides and DistMuon."""

from collections.abc import Callable
from functools import partial

import torch

from torch.distributed.tensor import Shard
from torchtitan.components.data import ConcatThenSplitPackingConfig, GrainDataLoader
from torchtitan.components.data.text_datasets import DATASETS
from torchtitan.components.loss import ChunkedLossWrapper, CrossEntropyLoss
from torchtitan.components.optim import (
    AdamW,
    DistMuon,
    LRSchedulersContainer,
    Optim,
    OptimizersContainer,
)
from torchtitan.config import DebugConfig, TrainingConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.config.transform import apply_transforms, ModelConfigTransform
from torchtitan.distributed.flex_shard import (
    BlockShard,
    BucketConfig,
    ComputeLayout,
    Owned,
)
from torchtitan.distributed.parallelism_context import MeshAxisName
from torchtitan.models.common.config_utils import decoder_vocab_size
from torchtitan.observability.metrics import MetricsProcessor
from torchtitan.trainer import Trainer

from torchtitan_ascend.config.override_utils import add_override, swap_override
from torchtitan_ascend.extensions.hyper_parallel.fsdp.parallelism import (
    HyperParallelismConfig,
)
from torchtitan_ascend.models.deepseek_v4_1 import build_model_config
from torchtitan_ascend.overrides.quantization import (
    HIF8Config,
    HIF8GroupedLinearTransform,
    HIF8LinearTransform,
    MXFP8GroupedLinearTransform,
    MXFP8LinearTransform,
)
from torchtitan_ascend.overrides.quantization.hif8.config import validate_hif8_config

_NS_STAGE_A = (3.4445, -4.7750, 2.0315)
_NS_STAGE_B = (2.0, -1.5, 0.5)
_NS_SCHEDULE = (_NS_STAGE_A,) * 8 + (_NS_STAGE_B,) * 2

# The debug recipe's HF assets directory: the dataloader tokenizer and the
# engram compressed-vocab tokenizer are the same C4 test tokenizer (the
# path resolves from the run directory, like hf_assets_path upstream).
HF_ASSETS_PATH = "./tests/assets/tokenizer"


def npu_changes(config: Trainer.Config) -> None:
    """Activate Ascend kernels and the DistMuon override."""
    from torchtitan_ascend.overrides.common.activation.swiglu import (
        npu_shared_expert_swiglu,
    )
    from torchtitan_ascend.overrides.common.norm import npu_rmsnorm
    from torchtitan_ascend.overrides.deepseek_v4_1.mhc_post import ascendc_mhc_post
    from torchtitan_ascend.overrides.deepseek_v4_1.mhc_pre import ascendc_mhc_pre
    from torchtitan_ascend.overrides.deepseek_v4_1.partial_rotary import (
        npu_partial_rotary_rope,
    )
    from torchtitan_ascend.overrides.dist_muon import npu_dist_muon

    for override_fn in (
        npu_partial_rotary_rope,
        npu_rmsnorm,
        npu_shared_expert_swiglu,
        ascendc_mhc_post,
        ascendc_mhc_pre,
        npu_dist_muon,
    ):
        add_override(config, override_fn)


def npu_fused_changes(config: Trainer.Config, *, fused_compressor: bool = True) -> None:
    """Add fused CSA2, lightning indexer and Compressor to ``npu_changes``."""
    npu_changes(config)
    from torchtitan_ascend.overrides.deepseek_v4_1.csa import npu_csa_with_indexer_kl
    from torchtitan_ascend.overrides.deepseek_v4_1.indexer import (
        npu_quant_lightning_indexer,
    )
    from torchtitan_ascend.overrides.deepseek_v4_1.swa import (
        npu_sliding_window_attention,
    )

    for override_fn in (
        npu_quant_lightning_indexer,
        npu_csa_with_indexer_kl,
        npu_sliding_window_attention,
    ):
        add_override(config, override_fn)

    if fused_compressor:
        from torchtitan_ascend.overrides.common.norm import npu_rmsnorm
        from torchtitan_ascend.overrides.deepseek_v4_1.compressor import (
            npu_compressor,
            npu_compressor_model_rmsnorm,
            npu_compressor_model_rope,
        )
        from torchtitan_ascend.overrides.deepseek_v4_1.partial_rotary import (
            npu_partial_rotary_rope,
        )

        # The fused Compressor owns its own RoPE, which partial rotary claims too.
        swap_override(config, remove=npu_rmsnorm, add=npu_compressor_model_rmsnorm)
        swap_override(
            config, remove=npu_partial_rotary_rope, add=npu_compressor_model_rope
        )
        add_override(config, npu_compressor)


def _owned_layout() -> ComputeLayout:
    """Whole-matrix Muon compute on the worker's current FSDP shard."""
    return ComputeLayout(
        shardings_by_mesh_axis={
            MeshAxisName.DP_SHARD.value: Owned(),
            f"{MeshAxisName.DP_SHARD.value}_{MeshAxisName.CP.value}": Owned(),
        },
        compute_dtype=torch.bfloat16,
    )


def _per_expert_layout(
    parallelism: ParallelismConfig | None = None,
) -> ComputeLayout:
    """Routed-expert Muon compute sharded along the expert (dim-0) axis.

    With EP enabled the routed-expert parameters live on the sparse mesh
    (``edp_shard`` x ``ep``); the layout must use those axes and preserve the
    EP-first storage order.
    """
    ep = 0 if parallelism is None else parallelism.expert_parallel_degree
    if ep > 1:
        return ComputeLayout(
            shardings_by_mesh_axis={
                MeshAxisName.EDP_SHARD.value: Shard(0),
                MeshAxisName.EP.value: Shard(0),
            },
            shard_order_by_tensor_dim={
                0: (MeshAxisName.EP.value, MeshAxisName.EDP_SHARD.value),
            },
            compute_dtype=torch.bfloat16,
        )
    return ComputeLayout(
        shardings_by_mesh_axis={
            MeshAxisName.DP_SHARD.value: Shard(0),
            f"{MeshAxisName.DP_SHARD.value}_{MeshAxisName.CP.value}": Shard(0),
        },
        compute_dtype=torch.bfloat16,
    )


def _block_layout(*block_rows: int) -> ComputeLayout:
    """Head-wise Muon compute: one Newton-Schulz matrix per block.

    ``block_rows`` is the repeating BlockShard block-size sequence on dim 0;
    DistMuon runs one independent Newton-Schulz per block. With
    ``(nope, rope)`` the blocks alternate per head, so each block is exactly
    one logical projection of one head -- the per-logical-projection
    granularity of torchtitan#4692 -- without any compute-time splitting.
    """
    return ComputeLayout(
        shardings_by_mesh_axis={
            MeshAxisName.DP_SHARD.value: BlockShard(dim=0, block_sizes=block_rows),
            f"{MeshAxisName.DP_SHARD.value}_{MeshAxisName.CP.value}": BlockShard(
                dim=0, block_sizes=block_rows
            ),
        },
        compute_dtype=torch.bfloat16,
    )


def _build_muon_configs(
    model_config,
    *,
    parallelism: ParallelismConfig | None = None,
) -> tuple[str, dict[str, ComputeLayout], tuple[BucketConfig, ...]]:
    """Derive (pattern, compute_sharding_by_fqn, bucket_configs) for DSv4.1.

    Muon takes the 2D hidden-layer projections, the MoE router gate, the
    shared experts, and the routed experts. Everything else (embeddings, the
    LM head, norms, attn_sink, expert_bias, the HC coefficients) stays on
    AdamW. Routed experts use the per-expert (``Shard(0)``) layout.
    """
    owned = _owned_layout()
    per_expert = _per_expert_layout(parallelism)

    attention_projections = ("wq_a", "wq_b", "wkv", "wo_a", "wo_b")
    shared_projections = ("w13", "w2")

    kv_sources = set(model_config.kv_source_layers)
    index_sources = set(model_config.index_source_layers)

    compute_sharding_by_fqn: dict[str, ComputeLayout] = {}
    for layer_id in range(model_config.n_layers):
        prefix = f"layers.{layer_id}"
        attention = model_config.layers[layer_id].attention
        head_dim = attention.head_dim
        rope_head_dim = attention.rope_head_dim
        o_lora_rank = attention.o_lora_rank
        index_head_dim = attention.index_head_dim

        for projection in attention_projections:
            fqn = f"{prefix}.attention.{projection}.weight"
            if projection in ("wq_b", "wkv"):
                # per head: [nope; rope] rows, one NS matrix per projection
                compute_sharding_by_fqn[fqn] = _block_layout(
                    head_dim - rope_head_dim, rope_head_dim
                )
            elif projection == "wo_a":
                # per group: one full o_lora_rank matrix, no fused parts
                compute_sharding_by_fqn[fqn] = _block_layout(o_lora_rank)
            else:
                compute_sharding_by_fqn[fqn] = owned

        if layer_id in kv_sources:
            compressor_rope_head_dim = attention.compressor.rope_head_dim
            fqn = f"{prefix}.attention.compressor.wkv.weight"
            # one block: [nope; rope] rows, one NS matrix per projection
            compute_sharding_by_fqn[fqn] = _block_layout(
                head_dim - compressor_rope_head_dim, compressor_rope_head_dim
            )
            if attention.compressor.wgate is not None:
                fqn = f"{prefix}.attention.compressor.wgate.weight"
                compute_sharding_by_fqn[fqn] = owned

        if layer_id in index_sources:
            index_rope_head_dim = attention.indexer.rope_head_dim
            fqn = f"{prefix}.attention.indexer.wq_b.weight"
            # per index head: [nope; rope] rows, one NS matrix per projection
            compute_sharding_by_fqn[fqn] = _block_layout(
                index_head_dim - index_rope_head_dim, index_rope_head_dim
            )
            fqn = f"{prefix}.attention.indexer.weights_proj.weight"
            compute_sharding_by_fqn[fqn] = owned
            if attention.indexer.wk is not None:
                fqn = f"{prefix}.attention.indexer.wk.weight"
                compute_sharding_by_fqn[fqn] = _block_layout(
                    index_head_dim - index_rope_head_dim, index_rope_head_dim
                )

        fqn = f"{prefix}.feed_forward.router.gate.weight"
        compute_sharding_by_fqn[fqn] = owned

        for projection in shared_projections:
            fqn = f"{prefix}.feed_forward.shared_experts.{projection}.weight"
            compute_sharding_by_fqn[fqn] = owned

        for projection in ("w13", "w2"):
            fqn = f"{prefix}.feed_forward.routed_experts.{projection}.weight"
            compute_sharding_by_fqn[fqn] = per_expert

    # The suffixes are unique per parameter name, so plain alternation
    # anchors them at the end of the FQN without layer prefixes.
    pattern_names = tuple(
        dict.fromkeys(fqn.split(".", 2)[2] for fqn in compute_sharding_by_fqn)
    )
    muon_pattern = (
        "(?:" + "|".join(name.replace(".", r"\.") for name in pattern_names) + ")$"
    )

    expert_fqns = tuple(
        fqn for fqn in compute_sharding_by_fqn if ".feed_forward.routed_experts." in fqn
    )
    dense_fqns = tuple(
        fqn
        for fqn in compute_sharding_by_fqn
        if ".feed_forward.routed_experts." not in fqn
    )
    assert len(dense_fqns) + len(expert_fqns) == len(compute_sharding_by_fqn)

    bucket_configs = (
        BucketConfig(name="dsv41-muon-dense", patterns=dense_fqns),
        BucketConfig(name="dsv41-muon-expert", patterns=expert_fqns),
    )
    return muon_pattern, compute_sharding_by_fqn, bucket_configs


def _muon_optimizer_block(
    model_config,
    *,
    parallelism: ParallelismConfig | None = None,
) -> OptimizersContainer.Config:
    """DistMuon for the selected 2D weights; AdamW handles the rest.

    The scalar settings follow the DSv4/DSv4.1 optimizer sections where the
    existing API allows a parameter-only change: update RMS 0.18, Muon
    momentum/weight decay 0.95/0.1, AdamW beta1/beta2 0.9/0.95 and eps 1e-20,
    and no weight decay on biases and scaling factors. ``_NS_SCHEDULE`` is
    consumed by the AscendDistMuon override; update RMS 0.18 comes from the
    dsv4-only ``match_rms_adamw_dsv4`` mode in
    ``patches/dist_muon_learning_rate.py``.
    """
    muon_pattern, compute_sharding_by_fqn, bucket_configs = _build_muon_configs(
        model_config,
        parallelism=parallelism,
    )
    return OptimizersContainer.Config(
        optimizers=[
            DistMuon.Config(
                pattern=muon_pattern,
                bucket_configs=bucket_configs,
                compute_sharding_by_fqn=compute_sharding_by_fqn,
                lr=8e-4,
                weight_decay=0.1,
                momentum=0.95,
                nesterov=True,
                adjust_lr_fn="match_rms_adamw_dsv4",
                ns_steps=len(_NS_SCHEDULE),
                ns_coefficients=_NS_SCHEDULE,
            ),
            # biases and scaling factors do not use weight decay: the engram
            # q/k gates are scale parameters like the hc coefficients, while
            # their table and fused projection stay on AdamW like every
            # other embedding (Muon takes the hidden projections only)
            AdamW.Config(
                pattern=r".*(?:\.bias|expert_bias|attn_sink\.weight|hc_(?:base|scale)|engram\.(?:q|k)_weight)$",
                lr=8e-4,
                betas=(0.9, 0.95),
                eps=1e-20,
                weight_decay=0.0,
            ),
            AdamW.Config(
                pattern=r".*",
                lr=8e-4,
                betas=(0.9, 0.95),
                eps=1e-20,
                weight_decay=0.1,
            ),
        ],
    )


def _adamw_optimizer_block() -> OptimizersContainer.Config:
    """Upstream-shaped single AdamW block for the HyperParallel entrypoint.

    DistMuon is not validated under HyperParallel FSDP; that recipe stays on
    pure AdamW until the combination is exercised.
    """
    return OptimizersContainer.Config(
        optimizers=[AdamW.Config(pattern=r".*", lr=8e-4)],
    )


def _deepseek_v4_1_debugmodel_npu(
    *,
    flavor: str,
    parallelism_cls: type[ParallelismConfig],
    tp: int,
    ep: int,
    changes: Callable[[Trainer.Config], None],
    seq_len: int | None = None,
    muon: bool = True,
) -> Trainer.Config:
    """Build the selected model recipe with TorchTitan's C4 test dataset."""
    parallelism = parallelism_cls(
        tensor_parallel_degree=tp,
        expert_parallel_degree=ep,
        enable_sequence_parallel=(tp > 1),
    )
    # the engram hash space derives from this tokenizer's compressed vocab
    # (a weight-space constant): the upstream C4 test tokenizer (not the
    # dataloader assets, which are downloaded at runtime)
    model = build_model_config(
        flavor,
        parallelism=parallelism,
        seq_len=seq_len,
        engram_tokenizer_path=HF_ASSETS_PATH,
    )
    config = Trainer.Config(
        model=model,
        hf_assets_path=HF_ASSETS_PATH,
        loss=ChunkedLossWrapper.Config(
            loss_fn=CrossEntropyLoss.Config(
                global_vocab_size=decoder_vocab_size(model),
            ),
        ),
        dataloader=GrainDataLoader.Config(
            dataset=ConcatThenSplitPackingConfig(dataset=DATASETS["c4_test"]),
            shuffle=False,
        ),
        optim=Optim.Config(
            optimizer=(
                _muon_optimizer_block(model, parallelism=parallelism)
                if muon
                else _adamw_optimizer_block()
            ),
            lr_scheduler=LRSchedulersContainer.Config(
                warmup_steps=2,
                decay_ratio=0.8,
                decay_type="linear",
                min_lr_factor=0.0,
            ),
        ),
        training=TrainingConfig(
            num_tokens_per_microbatch_per_dp_rank=128,
            max_context_length=model.max_context_length,
            steps=10,
            disable_cuda_graphs=True,
        ),
        parallelism=parallelism,
        checkpointer=None,
        activation_remat=None,
        metrics=MetricsProcessor.Config(log_freq=1),
        debug=DebugConfig(seed=42, deterministic=True),
    )
    changes(config)
    if tp != 1 and any(
        isinstance(optimizer, DistMuon.Config)
        for optimizer in config.optim.optimizer.optimizers
    ):
        raise ValueError(
            "DistMuon requires tensor_parallel_degree=1: the Newton-Schulz "
            "update needs the full gradient matrix"
        )
    return config


def deepseek_v4_1_debugmodel_npu(
    *, tp: int = 1, ep: int = 1, muon: bool = True
) -> Trainer.Config:
    """Validate the DeepSeek V4.1 debug model with DistMuon and native FSDP."""
    return _deepseek_v4_1_debugmodel_npu(
        flavor="debugmodel",
        parallelism_cls=ParallelismConfig,
        tp=tp,
        ep=ep,
        changes=npu_changes,
        muon=muon,
    )


def deepseek_v4_1_debugmodel_head512_npu(
    *,
    tp: int = 1,
    ep: int = 1,
) -> Trainer.Config:
    """Validate the 512-wide debug model with the fused CSA2 and indexer."""
    return _deepseek_v4_1_debugmodel_npu(
        flavor="debugmodel_head512",
        parallelism_cls=ParallelismConfig,
        tp=tp,
        ep=ep,
        # hidden=512 is below the CANN Compressor minimum of 1024.
        changes=lambda config: npu_fused_changes(config, fused_compressor=False),
        muon=True,
    )


def deepseek_v4_1_debugmodel_hyper_npu(
    *,
    tp: int = 1,
    ep: int = 1,
) -> Trainer.Config:
    """Validate the DeepSeek V4.1 debug model with AdamW and HyperParallel FSDP."""
    return _deepseek_v4_1_debugmodel_npu(
        flavor="debugmodel",
        parallelism_cls=HyperParallelismConfig,
        tp=tp,
        ep=ep,
        changes=npu_changes,
        muon=False,
    )


def deepseek_v4_1_stripped_npu(
    *, tp: int = 1, ep: int = 1, seq_len: int = 4096, muon: bool = True
) -> Trainer.Config:
    """Use the three-layer full-width flavor with four routed experts."""
    return _deepseek_v4_1_debugmodel_npu(
        parallelism_cls=ParallelismConfig,
        tp=tp,
        ep=ep,
        flavor="deepseek_v4_1_stripped",
        changes=npu_changes,
        seq_len=seq_len,
        muon=muon,
    )


def _apply_quantization(
    config: Trainer.Config,
    *,
    linear: Callable[..., ModelConfigTransform],
    grouped: Callable[..., ModelConfigTransform] | None,
) -> Trainer.Config:
    # wo_a reads its weight directly in an einsum; replacing its Linear
    # compute would not quantize that projection. Keep selection paths BF16.
    dense = frozenset(
        f"layers.{index}.attention.{projection}"
        for index in range(len(config.model.layers))
        for projection in ("wq_a", "wq_b", "wkv", "wo_b")
    )
    transforms = [linear(fqns=dense)]
    if grouped is not None:
        experts = frozenset(
            f"layers.{index}.feed_forward.routed_experts.{projection}"
            for index in range(len(config.model.layers))
            for projection in ("w13", "w2")
        )
        transforms.append(grouped(fqns=experts))
    config = apply_transforms(config, transforms)
    if grouped is None:
        from torchtitan_ascend.overrides.common.linear.grouped_linear import (
            npu_grouped_linear,
        )

        add_override(config, npu_grouped_linear)
    return config


def deepseek_v4_1_debugmodel_npu_mxfp8(
    *, tp: int = 1, ep: int = 1, experts_in_mxfp8: bool = True
) -> Trainer.Config:
    """Use MXFP8 attention projections and optionally routed experts."""
    # MXFP8 recipes keep AdamW: the DistMuon combination is not validated.
    return _apply_quantization(
        deepseek_v4_1_debugmodel_npu(tp=tp, ep=ep, muon=False),
        linear=MXFP8LinearTransform,
        grouped=MXFP8GroupedLinearTransform if experts_in_mxfp8 else None,
    )


def deepseek_v4_1_stripped_npu_mxfp8(
    *,
    tp: int = 1,
    ep: int = 1,
    seq_len: int = 4096,
    experts_in_mxfp8: bool = True,
) -> Trainer.Config:
    """Use MXFP8 on the three-layer full-width recipe with TorchTitan's C4 test data."""
    return _apply_quantization(
        deepseek_v4_1_stripped_npu(tp=tp, ep=ep, seq_len=seq_len, muon=False),
        linear=MXFP8LinearTransform,
        grouped=MXFP8GroupedLinearTransform if experts_in_mxfp8 else None,
    )


def _hif8_transform_factories(
    quantization: HIF8Config,
) -> tuple[partial[HIF8LinearTransform], partial[HIF8GroupedLinearTransform]]:
    validate_hif8_config(quantization)
    return (
        partial(HIF8LinearTransform, quantization=quantization),
        partial(HIF8GroupedLinearTransform, quantization=quantization),
    )


def deepseek_v4_1_debugmodel_npu_hif8(
    *,
    tp: int = 1,
    ep: int = 1,
    experts_in_hif8: bool = True,
    quantization: HIF8Config = HIF8Config(),
) -> Trainer.Config:
    """Use per-tensor HIF8 attention projections and optionally routed experts."""
    # HIF8 recipes keep AdamW: the DistMuon combination is not validated.
    linear, grouped = _hif8_transform_factories(quantization)
    return _apply_quantization(
        deepseek_v4_1_debugmodel_npu(tp=tp, ep=ep, muon=False),
        linear=linear,
        grouped=grouped if experts_in_hif8 else None,
    )


def deepseek_v4_1_stripped_npu_hif8(
    *,
    tp: int = 1,
    ep: int = 1,
    seq_len: int = 4096,
    experts_in_hif8: bool = True,
    quantization: HIF8Config = HIF8Config(),
) -> Trainer.Config:
    """Use HIF8 on the three-layer full-width recipe with TorchTitan's C4 test data."""
    linear, grouped = _hif8_transform_factories(quantization)
    return _apply_quantization(
        deepseek_v4_1_stripped_npu(tp=tp, ep=ep, seq_len=seq_len, muon=False),
        linear=linear,
        grouped=grouped if experts_in_hif8 else None,
    )


def apply_w4a8(config: Trainer.Config) -> Trainer.Config:
    """Convert only native routed expert projections in an isolated config."""
    from torchtitan.config.transform import apply_transforms

    from torchtitan_ascend.overrides.quantization.w4a8 import W4A8QATTransform

    return apply_transforms(
        config,
        [
            W4A8QATTransform(
                include=[
                    "layers.*.feed_forward.routed_experts.w13",
                    "layers.*.feed_forward.routed_experts.w2",
                ]
            )
        ],
    )


def deepseek_v4_1_debugmodel_npu_w4a8(*, tp: int = 1, ep: int = 1) -> Trainer.Config:
    """Use W4A8 QAT only for the debug model's routed expert projections."""
    return apply_w4a8(deepseek_v4_1_debugmodel_npu(tp=tp, ep=ep, muon=False))


def deepseek_v4_1_stripped_npu_w4a8(
    *, tp: int = 1, ep: int = 1, seq_len: int = 4096
) -> Trainer.Config:
    """Use W4A8 QAT only for the full-width recipe's routed expert projections."""
    return apply_w4a8(
        deepseek_v4_1_stripped_npu(tp=tp, ep=ep, seq_len=seq_len, muon=False)
    )
