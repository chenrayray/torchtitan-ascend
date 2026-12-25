# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
# Adapted from TorchTitan training recipes. See LICENSE.

"""Kimi K3.1 training recipes on Ascend."""

from typing import Literal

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
from torchtitan.config import apply_overrides, OverrideConfig, TrainingConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.config.transform import apply_transforms, ModelConfigTransform
from torchtitan.distributed.activation_remat import (
    DefaultActivationRematConfig,
    FullActivationRematConfig,
)
from torchtitan.models.common.activation import SiTUGLU
from torchtitan.models.common.config_utils import decoder_vocab_size
from torchtitan.models.common.linear import GroupedLinear
from torchtitan.models.common.moe import RoutedExperts
from torchtitan.models.kimi_k3 import KIMI_K3_SPECIAL_TOKENS
from torchtitan.observability.metrics import MetricsProcessor
from torchtitan.trainer import Trainer
from torchtitan_recipes.tests.models.kimi_k3 import (
    _dist_muon_optimizer,
    _kimi_k3_multimodal_dataloader,
    _KimiK3TrainerConfig,
)

from torchtitan_ascend.config import override_target
from torchtitan_ascend.extensions.hyper_parallel.fsdp.parallelism import (
    HyperParallelismConfig,
)
from torchtitan_ascend.models.kimi_k3_1 import build_model_config

from torchtitan_ascend_recipes.models import kimi_k3


_KIMI_K31_23B_SEQ_LEN = 16384


def apply_npu_adapter(config: Trainer.Config, *, concat_qkv: bool = False) -> None:
    """Apply Ascend KDA, Lightning Indexer, sparse attention, and fused indexer KL."""
    from torchtitan_ascend.overrides.kimi_k3_1.dsa import npu_lightning_indexer
    from torchtitan_ascend.overrides.kimi_k3_1.lig_kl import npu_lig_kl

    kimi_k3.apply_npu_adapter(config, concat_qkv=concat_qkv)
    config.override.imports = [
        *config.override.imports,
        override_target(npu_lightning_indexer),
        override_target(npu_lig_kl),
    ]


def apply_npu_fusion(config: Trainer.Config) -> None:
    """Apply the optional normalization, MLP, attention residual, and vision fusions."""
    from torchtitan_ascend.overrides.common.activation.situglu import npu_situ_glu
    from torchtitan_ascend.overrides.common.linear.grouped_linear import (
        npu_grouped_linear,
    )
    from torchtitan_ascend.overrides.common.sigmoid_gated_rmsnorm import (
        npu_gated_rmsnorm,
    )
    from torchtitan_ascend.overrides.common.tile_rmsnorm import npu_rmsnorm
    from torchtitan_ascend.overrides.kimi_k3.attn_res import npu_attn_res
    from torchtitan_ascend.overrides.kimi_k3.packed_vision_attention import (
        npu_packed_vision_attention,
    )
    from torchtitan_ascend.overrides.tile_rotary_mul import TileVisionRoPE

    # A routed-expert parent override owns its projection and activation subtree.
    for _, experts, *_ in config.model.traverse(RoutedExperts.Config):
        if type(experts.activation_fn) is SiTUGLU.Config:
            experts.activation_fn = npu_situ_glu(experts.activation_fn)
        if type(experts.w13) is GroupedLinear.Config:
            experts.w13 = npu_grouped_linear(experts.w13)
        if type(experts.w2) is GroupedLinear.Config:
            experts.w2 = npu_grouped_linear(experts.w2)
    config.override.imports = [
        *config.override.imports,
        override_target(npu_situ_glu),
        override_target(npu_grouped_linear),
        override_target(npu_rmsnorm),
        override_target(npu_gated_rmsnorm),
        override_target(npu_attn_res),
    ]
    config.model.vision_encoder = npu_packed_vision_attention(
        config.model.vision_encoder,
        use_ascend_rotary=True,
        fused_rope_apply=TileVisionRoPE.apply_rotary_emb,
    )


def apply_hyper_parallel_optimizers(config: Trainer.Config) -> None:
    """Replace DistMuon and AdamW with swapped HyperParallel optimizers."""
    from torchtitan_ascend.config.override_utils import add_override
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


def apply_mc2_save_activations(config: Trainer.Config) -> None:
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


def apply_cp_transform(
    config: Trainer.Config,
    *,
    kda_cp_backend: Literal["ulysses", "kcp", "kcp_p2p"] = "ulysses",
) -> Trainer.Config:
    """Apply contiguous DSA CP and the selected KDA CP backend in place."""
    from torchtitan.config.transform import (
        ContextParallelTransform,
        convert_config_type,
    )
    from torchtitan.models.common.attention.cp_kda import ContextParallelInnerKDA
    from torchtitan.models.common.attention.kda import InnerKDA, KDA

    from torchtitan_ascend.config.override_utils import swap_override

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

    kimi_k3.apply_kda_cp_override(config, kda_cp_backend)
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
        "kimi-k3.1-pro", parallelism=parallelism, seq_len=seq_len, multimodal=True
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
    apply_npu_adapter(config)
    return config


def kimi_k3_1_pro_1node_hyper_npu(
    *,
    hf_assets_path: str = "./tests/assets/tokenizer",
    seq_len: int = 4096,
    parallelism: HyperParallelismConfig | None = None,
) -> Trainer.Config:
    """Build a full-width 20-layer, 24-expert recipe with HyperParallel FSDP2."""
    if parallelism is None:
        parallelism = HyperParallelismConfig()
        parallelism.enable_sequence_parallel = False
    elif (
        not isinstance(parallelism, HyperParallelismConfig)
        or parallelism.fsdp_backend != "hyper_parallel"
    ):
        raise ValueError("The Hyper recipe requires the hyper_parallel FSDP backend")
    config = kimi_k3_1_pro_npu(
        hf_assets_path=hf_assets_path, seq_len=seq_len, parallelism=parallelism
    )
    config.model.layers = config.model.layers[:20]
    num_experts = 24
    for layer in config.model.layers[1:]:
        moe = layer.feed_forward
        moe.num_experts = num_experts
        moe.router.num_experts = num_experts
        moe.router.gate.out_features = num_experts
        moe.routed_experts.w13.group_size = num_experts
        moe.routed_experts.w2.group_size = num_experts
        moe.routed_experts.token_dispatcher.num_experts = num_experts
    config.training.dtype = "float32"
    config.training.mixed_precision_param = "bfloat16"
    config.training.mixed_precision_reduce = "float32"
    config.activation_remat = FullActivationRematConfig()
    return config


def kimi_k3_1_23B_npu(  # noqa: N802
    *,
    seq_len: int = _KIMI_K31_23B_SEQ_LEN,
    parallelism: ParallelismConfig | None = None,
    attn_backend: str = "varlen",
) -> Trainer.Config:
    """Build an eight-layer, full-width multimodal recipe with 64 experts."""
    if parallelism is None:
        parallelism = ParallelismConfig()
    model = build_model_config(
        "kimi-k3.1-23B",
        parallelism=parallelism,
        seq_len=seq_len,
        attn_backend=attn_backend,
        multimodal=True,
    )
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
    apply_npu_adapter(config)
    return config


def kimi_k3_1_23B_w4a8_npu(  # noqa: N802
    *,
    seq_len: int = _KIMI_K31_23B_SEQ_LEN,
    parallelism: ParallelismConfig | None = None,
    attn_backend: str = "varlen",
) -> Trainer.Config:
    """Enable W4A8 only for routed expert projections in the 23B recipe."""
    from torchtitan_ascend.overrides.quantization import W4A8QATTransform

    return apply_transforms(
        kimi_k3_1_23B_npu(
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


def apply_mxfp8(config: Trainer.Config, *, dense: bool, moe: bool) -> Trainer.Config:
    """Return a copy with the selected decoder projections converted to MXFP8."""
    from torchtitan.models.common.feed_forward import DenseFeedForward
    from torchtitan.models.common.moe import MoE

    from torchtitan_ascend.models.kimi_k3_1.dsa import KimiDSAAttention
    from torchtitan_ascend.overrides.quantization.mxfp8 import (
        MXFP8GroupedLinearTransform,
        MXFP8LinearTransform,
    )

    dense_projections = set()
    grouped_projections = set()
    for index, layer in enumerate(config.model.layers):
        if dense:
            if isinstance(layer.attention, KimiDSAAttention.Config):
                dense_projections.add(f"layers.{index}.attention.wo")
            # Both dense FFNs and shared experts use DenseFeedForward.
            for fqn, *_ in layer.traverse(DenseFeedForward.Config):
                dense_projections.update(
                    f"layers.{index}.{fqn}.{projection}" for projection in ("w13", "w2")
                )
        if moe and isinstance(layer.feed_forward, MoE.Config):
            grouped_projections.update(
                f"layers.{index}.feed_forward.routed_experts.{projection}"
                for projection in ("w13", "w2")
            )
    transforms: list[ModelConfigTransform] = []
    if dense_projections:
        transforms.append(MXFP8LinearTransform(fqns=frozenset(dense_projections)))
    if grouped_projections:
        transforms.append(
            MXFP8GroupedLinearTransform(fqns=frozenset(grouped_projections))
        )
    if not transforms:
        raise ValueError(
            "MXFP8 requires at least one dense or routed expert projection"
        )
    config = apply_transforms(config, transforms)
    if not moe:
        from torchtitan_ascend.overrides.common.linear.grouped_linear import (
            npu_grouped_linear,
        )

        apply_overrides(
            OverrideConfig(imports=[override_target(npu_grouped_linear)]), config
        )
    return config


def kimi_k3_1_23B_mxfp8_dense_npu(  # noqa: N802
    *,
    seq_len: int = 2304,
    parallelism: ParallelismConfig | None = None,
    attn_backend: str = "varlen",
) -> Trainer.Config:
    """Use MXFP8 for the dense FFN, shared FFNs, and DSA output projections."""
    if parallelism is None:
        parallelism = ParallelismConfig(
            data_parallel_shard_degree=8,
            expert_parallel_degree=8,
            enable_sequence_parallel=False,
        )
    config = kimi_k3_1_23B_npu(
        seq_len=seq_len, parallelism=parallelism, attn_backend=attn_backend
    )
    return apply_mxfp8(config, dense=True, moe=False)


def kimi_k3_1_23B_mxfp8_moe_npu(  # noqa: N802
    *,
    seq_len: int = 2304,
    parallelism: ParallelismConfig | None = None,
    attn_backend: str = "varlen",
) -> Trainer.Config:
    """Use MXFP8 for the seven routed expert layers."""
    if parallelism is None:
        parallelism = ParallelismConfig(
            data_parallel_shard_degree=8,
            expert_parallel_degree=8,
            enable_sequence_parallel=False,
        )
    config = kimi_k3_1_23B_npu(
        seq_len=seq_len, parallelism=parallelism, attn_backend=attn_backend
    )
    return apply_mxfp8(config, dense=False, moe=True)


def kimi_k3_1_23B_mxfp8_npu(  # noqa: N802
    *,
    seq_len: int = 2304,
    parallelism: ParallelismConfig | None = None,
    attn_backend: str = "varlen",
) -> Trainer.Config:
    """Enable MXFP8 dense and routed expert projections in the 23B recipe."""
    if parallelism is None:
        parallelism = ParallelismConfig(
            data_parallel_shard_degree=8,
            expert_parallel_degree=8,
            enable_sequence_parallel=False,
        )
    config = kimi_k3_1_23B_npu(
        seq_len=seq_len, parallelism=parallelism, attn_backend=attn_backend
    )
    return apply_mxfp8(config, dense=True, moe=True)
