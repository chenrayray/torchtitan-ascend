# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
# Adapted from TorchTitan training recipes. See LICENSE-BSD-3-Clause.

"""Kimi K3.1 training recipes on Ascend."""

from typing import Literal

from torch import finfo, float32

from torchtitan.components.data.multimodal.mm_datasets import (
    MM_DATASETS,
    MMSamplePackingConfig,
)
from torchtitan.components.loss import ChunkedLossWrapper, CrossEntropyLoss
from torchtitan.components.optim import (
    AdamW,
    LRSchedulersContainer,
    Optim,
    OptimizersContainer,
)
from torchtitan.components.tokenizer import MultiModalTokenizer
from torchtitan.config import apply_overrides, derive, OverrideConfig, TrainingConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.config.transform import apply_transforms
from torchtitan.distributed.activation_remat import DefaultActivationRematConfig
from torchtitan.models.common.config_utils import decoder_vocab_size
from torchtitan.models.kimi_k3 import KIMI_K3_SPECIAL_TOKENS
from torchtitan.models.kimi_k3.attention import KimiMLAAttention
from torchtitan.models.kimi_k3.flavors import _kimi_k3
from torchtitan.observability.metrics import MetricsProcessor
from torchtitan.trainer import Trainer
from torchtitan_recipes.tests.models.kimi_k3 import (
    _dist_muon_optimizer,
    _kimi_k3_multimodal_dataloader,
    _KimiK3TrainerConfig,
)

from torchtitan_ascend.config import override_target
from torchtitan_ascend.config.override_utils import add_override
from torchtitan_ascend.models.kimi_k3_1 import build_model_config
from torchtitan_ascend.models.kimi_k3_1.flavors import _make_dsa_config
from torchtitan_ascend.models.kimi_k3_1.model import (
    KimiK31Model,
    KimiK31TransformerBlock,
)

from torchtitan_ascend_recipes.models.kimi_k3 import kimi_k3_npu_adapter


_REDUCED_SEQ_LEN = 16384


def kimi_k3_1_npu_adapter(config: Trainer.Config) -> None:
    """Apply Ascend KDA, Lightning Indexer, sparse attention, and fused indexer KL."""
    from torchtitan_ascend.overrides.kimi_k3_1.dsa import npu_lightning_indexer
    from torchtitan_ascend.overrides.kimi_k3_1.lig_kl import npu_lig_kl

    kimi_k3_npu_adapter(config)
    config.override.imports = [
        *config.override.imports,
        override_target(npu_lightning_indexer),
        override_target(npu_lig_kl),
    ]


def kimi_k3_1_npu_fusion(config: Trainer.Config) -> None:
    """Apply the optional normalization, MLP, attention residual, and vision fusions."""
    from torchtitan_ascend.overrides.common.activation.situglu import npu_situ_glu
    from torchtitan_ascend.overrides.common.linear.grouped_linear import (
        npu_grouped_linear,
    )
    from torchtitan_ascend.overrides.common.norm import npu_gated_rmsnorm, npu_rmsnorm
    from torchtitan_ascend.overrides.kimi_k3.attn_res import npu_attn_res
    from torchtitan_ascend.overrides.kimi_k3.packed_vision_attention import (
        npu_packed_vision_attention,
    )

    # Apply child overrides before a routed-expert override claims their parent.
    apply_overrides(
        OverrideConfig(
            imports=[
                override_target(npu_situ_glu),
                override_target(npu_grouped_linear),
            ]
        ),
        config,
    )
    config.override.imports = [
        *config.override.imports,
        override_target(npu_rmsnorm),
        override_target(npu_gated_rmsnorm),
        override_target(npu_attn_res),
    ]
    config.model.vision_encoder = npu_packed_vision_attention(
        config.model.vision_encoder,
        use_ascend_rotary=True,
    )


def kimi_k3_1_hyper_parallel_optimizers(config: Trainer.Config) -> None:
    """Replace DistMuon and AdamW with swapped HyperParallel optimizers."""
    from torchtitan_ascend.overrides.hyper_parallel.optim import (
        hyper_parallel_optimizers_container,
        HyperParallelSwapOptimizerConfig,
    )

    add_override(
        config,
        hyper_parallel_optimizers_container,
        kwargs={
            "swap": HyperParallelSwapOptimizerConfig(
                swap_times=16,
                min_numel=1024,
                packed_swap=True,
            ),
        },
    )


def kimi_k3_1_mc2_save_activations(config: Trainer.Config) -> None:
    """Retain MC2 combine, KDA projections, shared w13 and pure DSA indexer KL."""
    from torchtitan.distributed.activation_remat import ActivationRematConfig

    config.activation_remat = ActivationRematConfig(
        save_regions=[
            "*token_dispatcher.combine",
            "attention.q_proj.linear",
            "attention.k_proj.linear",
            "attention.v_proj.linear",
            "attention.output_gate.linear",
            "feed_forward.shared_experts.w13.linear",
            "attention.inner_attention.indexer_kl",
            "attention.output_proj.linear",
        ],
        recompute_regions=[],
    )


def kimi_k3_1_cp_transform(
    config: Trainer.Config, *, kda_cp_backend: Literal["ulysses", "kcp"] = "ulysses"
) -> Trainer.Config:
    """Apply contiguous DSA CP and the selected KDA CP backend in place."""
    from torchtitan.config.transform import (
        ContextParallelTransform,
        convert_config_type,
    )
    from torchtitan.models.common.attention.cp_kda import ContextParallelInnerKDA
    from torchtitan.models.common.attention.kda import InnerKDA, KDA

    from torchtitan_ascend.config.override_utils import add_override, swap_override

    from torchtitan_ascend.models.kimi_k3_1.dsa import (
        KimiDSAAttention,
        KimiDSALatentAttention,
    )
    from torchtitan_ascend.overrides.kimi_k3_1.dsa import npu_lightning_indexer, npu_sfa
    from torchtitan_ascend.overrides.kimi_k3_1.dsa_cp import (
        AllGatherDSAIndexer,
        AllToAllVDSALatentAttention,
        npu_cp_lig_kl,
        npu_cp_lightning_indexer,
        npu_cp_sfa,
    )
    from torchtitan_ascend.overrides.kimi_k3_1.lig_kl import npu_lig_kl

    if kda_cp_backend == "ulysses":
        from torchtitan_ascend.overrides.common.attention.ulysses_cp_kda import (
            npu_cp_kda,
        )
    elif kda_cp_backend == "kcp":
        from torchtitan_ascend.overrides.common.attention.kcp_cp_kda import npu_cp_kda
    else:
        raise ValueError(f"Unknown Ascend KDA CP backend: {kda_cp_backend}")

    parallel = config.parallelism
    cp = parallel.context_parallel_degree
    if cp < 2:
        raise ValueError("Kimi DSA CP requires context_parallel_degree >= 2.")
    if parallel.context_parallel_load_balancer is not None:
        raise ValueError("DSA CP requires contiguous shards without a load balancer.")
    if kda_cp_backend == "ulysses":
        partitions = cp * parallel.tensor_parallel_degree
        for layer in config.model.layers:
            attention = layer.attention
            if isinstance(attention, KDA.Config) and attention.n_heads % partitions:
                raise ValueError(
                    f"KDA heads ({attention.n_heads}) must be divisible by TP * CP ({partitions})"
                )

    ContextParallelTransform(
        inner_attention_map={
            KimiDSALatentAttention: AllToAllVDSALatentAttention,
            InnerKDA: ContextParallelInnerKDA,
        }
    ).transform(config.model)
    # The DSA indexer is a sibling of inner_attention and gathers its own keys.
    for layer in config.model.layers:
        if isinstance(layer.attention, KimiDSAAttention.Config):
            layer.attention.indexer = convert_config_type(
                layer.attention.indexer, AllGatherDSAIndexer
            )

    add_override(config, npu_cp_kda)
    swap_override(config, remove=npu_lightning_indexer, add=npu_cp_lightning_indexer)
    swap_override(config, remove=npu_sfa, add=npu_cp_sfa)
    swap_override(config, remove=npu_lig_kl, add=npu_cp_lig_kl)
    # Validate the new topology only after its inner attentions are in place.
    config.__post_init__()
    return config


def kimi_k3_1_pro_npu(
    *,
    hf_assets_path: str = "./tests/assets/tokenizer",
    seq_len: int = 2048,
    parallelism: ParallelismConfig | None = None,
) -> Trainer.Config:
    """Build a BF16 training recipe for the released K3.1 Pro architecture."""
    if parallelism is None:
        parallelism = ParallelismConfig(enable_sequence_parallel=False)
    model = build_model_config(
        "Kimi-K3.1-Pro", parallelism=parallelism, seq_len=seq_len, multimodal=True
    )
    dataloader = _kimi_k3_multimodal_dataloader(MM_DATASETS["cc12m"])
    dataloader.dataset = MMSamplePackingConfig(
        dataset=dataloader.dataset,
        num_packing_bins=1,
    )
    vocab_size = decoder_vocab_size(model)
    config = Trainer.Config(
        model=model,
        hf_assets_path=hf_assets_path,
        tokenizer=MultiModalTokenizer.Config(**KIMI_K3_SPECIAL_TOKENS),
        dataloader=dataloader,
        loss=ChunkedLossWrapper.Config(
            loss_fn=CrossEntropyLoss.Config(global_vocab_size=vocab_size),
        ),
        optim=Optim.Config(
            optimizer=OptimizersContainer.Config(
                optimizers=[AdamW.Config(pattern=r".*", lr=1e-5)],
            ),
        ),
        training=TrainingConfig(
            max_context_length=seq_len,
            num_tokens_per_microbatch_per_dp_rank=seq_len,
            dtype="bfloat16",
            disable_cuda_graphs=True,
        ),
        parallelism=parallelism,
        activation_remat=None,
    )
    kimi_k3_1_npu_adapter(config)
    return config


def kimi_k3_1_reduced_npu(
    *,
    seq_len: int = _REDUCED_SEQ_LEN,
    parallelism: ParallelismConfig | None = None,
    attn_backend: str = "varlen",
) -> Trainer.Config:
    """Build an eight-layer, full-width multimodal recipe with 64 experts."""
    if parallelism is None:
        parallelism = ParallelismConfig()
    base = _kimi_k3(attn_backend, seq_len=seq_len, parallelism=parallelism)
    vision = base.vision_encoder
    for norm in (vision.block.norm1, vision.block.norm2, vision.final_norm):
        norm.eps = finfo(float32).eps
    base.layers = base.layers[:8]
    num_experts = 64
    for layer in base.layers[1:]:
        moe = layer.feed_forward
        moe.num_experts = num_experts
        moe.router.num_experts = num_experts
        moe.router.gate.out_features = num_experts
        moe.routed_experts.w13.group_size = num_experts
        moe.routed_experts.w2.group_size = num_experts
        moe.routed_experts.token_dispatcher.num_experts = num_experts
    layers = []
    for layer in base.layers:
        if isinstance(layer.attention, KimiMLAAttention.Config):
            attention = _make_dsa_config(
                layer.attention,
                num_index_heads=32,
                index_head_dim=128,
                index_topk=2048,
            )
            layer = derive(layer, KimiK31TransformerBlock.Config, attention=attention)
        layers.append(layer)
    model = derive(base, KimiK31Model.Config, layers=layers)
    dataloader = _kimi_k3_multimodal_dataloader(MM_DATASETS["cc12m-test"])
    dataloader.dataset = MMSamplePackingConfig(
        dataset=dataloader.dataset,
        num_packing_bins=1,
    )
    vocab_size = decoder_vocab_size(model)
    config = _KimiK3TrainerConfig(
        model=model,
        loss=ChunkedLossWrapper.Config(
            loss_fn=CrossEntropyLoss.Config(
                global_vocab_size=vocab_size,
            ),
        ),
        hf_assets_path="./tests/assets/tokenizer",
        tokenizer=MultiModalTokenizer.Config(**KIMI_K3_SPECIAL_TOKENS),
        dataloader=dataloader,
        optim=Optim.Config(
            optimizer=_dist_muon_optimizer(
                model,
                muon_lr=1e-5,
                adamw_lr=1e-5,
                parallelism=parallelism,
            ),
            lr_scheduler=LRSchedulersContainer.Config(
                warmup_steps=2,
                decay_ratio=0.8,
                decay_type="linear",
                min_lr_factor=0.0,
            ),
        ),
        training=TrainingConfig(
            num_tokens_per_microbatch_per_dp_rank=seq_len,
            max_context_length=model.max_context_length,
            steps=10,
            dtype="bfloat16",
            disable_cuda_graphs=True,
        ),
        parallelism=parallelism,
        checkpointer=None,
        activation_remat=DefaultActivationRematConfig(),
        metrics=MetricsProcessor.Config(log_freq=1),
    )
    kimi_k3_1_npu_adapter(config)
    return config


def kimi_k3_1_reduced_w4a8_npu(
    *,
    seq_len: int = _REDUCED_SEQ_LEN,
    parallelism: ParallelismConfig | None = None,
    attn_backend: str = "varlen",
) -> Trainer.Config:
    """Enable W4A8 only for routed expert projections in the reduced recipe."""
    from torchtitan_ascend.overrides.quantization import W4A8QATTransform

    return apply_transforms(
        kimi_k3_1_reduced_npu(
            seq_len=seq_len, parallelism=parallelism, attn_backend=attn_backend
        ),
        [
            W4A8QATTransform(
                include=[
                    "layers.*.feed_forward.routed_experts.w13",
                    "layers.*.feed_forward.routed_experts.w2",
                ]
            )
        ],
    )


def _kimi_k3_1_reduced_mxfp8(
    *,
    seq_len: int,
    parallelism: ParallelismConfig | None,
    attn_backend: str,
    dense: bool,
    moe: bool,
) -> Trainer.Config:
    from torchtitan_ascend.models.kimi_k3_1.dsa import KimiDSAAttention
    from torchtitan_ascend.overrides.quantization.mxfp8 import MXFP8Transform

    if parallelism is None:
        parallelism = ParallelismConfig(
            data_parallel_shard_degree=8,
            expert_parallel_degree=8,
            enable_sequence_parallel=False,
        )
    config = kimi_k3_1_reduced_npu(
        seq_len=seq_len, parallelism=parallelism, attn_backend=attn_backend
    )
    dense_projections = set()
    if dense:
        dense_projections.update(
            f"layers.0.feed_forward.{projection}" for projection in ("w13", "w2")
        )
        dense_projections.update(
            f"layers.{index}.attention.wo"
            for index, layer in enumerate(config.model.layers)
            if isinstance(layer.attention, KimiDSAAttention.Config)
        )
        dense_projections.update(
            f"layers.{index}.feed_forward.shared_experts.{projection}"
            for index in range(1, 8)
            for projection in ("w13", "w2")
        )
    grouped_projections = (
        frozenset(
            f"layers.{index}.feed_forward.routed_experts.{projection}"
            for index in range(1, 8)
            for projection in ("w13", "w2")
        )
        if moe
        else frozenset()
    )
    config = apply_transforms(
        config,
        [
            MXFP8Transform(
                dense=frozenset(dense_projections), grouped=grouped_projections
            )
        ],
    )
    if not moe:
        from torchtitan_ascend.overrides.common.linear.grouped_linear import (
            npu_grouped_linear,
        )

        apply_overrides(
            OverrideConfig(imports=[override_target(npu_grouped_linear)]), config
        )
    return config


def kimi_k3_1_reduced_mxfp8_dense_npu(
    *,
    seq_len: int = 2304,
    parallelism: ParallelismConfig | None = None,
    attn_backend: str = "varlen",
) -> Trainer.Config:
    """Use MXFP8 for the dense FFN, shared FFNs, and DSA output projections."""
    return _kimi_k3_1_reduced_mxfp8(
        seq_len=seq_len,
        parallelism=parallelism,
        attn_backend=attn_backend,
        dense=True,
        moe=False,
    )


def kimi_k3_1_reduced_mxfp8_moe_npu(
    *,
    seq_len: int = 2304,
    parallelism: ParallelismConfig | None = None,
    attn_backend: str = "varlen",
) -> Trainer.Config:
    """Use MXFP8 for the seven routed expert layers."""
    return _kimi_k3_1_reduced_mxfp8(
        seq_len=seq_len,
        parallelism=parallelism,
        attn_backend=attn_backend,
        dense=False,
        moe=True,
    )


def kimi_k3_1_reduced_mxfp8_npu(
    *,
    seq_len: int = 2304,
    parallelism: ParallelismConfig | None = None,
    attn_backend: str = "varlen",
) -> Trainer.Config:
    """Enable MXFP8 dense and routed expert projections in the Debug recipe."""
    return _kimi_k3_1_reduced_mxfp8(
        seq_len=seq_len,
        parallelism=parallelism,
        attn_backend=attn_backend,
        dense=True,
        moe=True,
    )
