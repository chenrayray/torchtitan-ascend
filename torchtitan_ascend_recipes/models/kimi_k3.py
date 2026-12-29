# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
# Adapted from TorchTitan training recipes. See LICENSE.

"""Kimi K3 on Ascend using upstream recipes and Ascend KDA kernels."""

from dataclasses import dataclass
from typing import Literal

from torchtitan.components.data.multimodal.mm_datasets import (
    MM_DATASETS,
    MMSamplePackingConfig,
)
from torchtitan.components.loss import ChunkedLossWrapper, CrossEntropyLoss
from torchtitan.components.optim import LRSchedulersContainer, Optim
from torchtitan.components.tokenizer import MultiModalTokenizer
from torchtitan.config import derive, PrecisionConfig, TrainingConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.config.transform import (
    apply_transforms,
    ContextParallelTransform,
    ModelConfigTransform,
)
from torchtitan.distributed.activation_remat import DefaultActivationRematConfig
from torchtitan.models.common.activation import SiTUGLU
from torchtitan.models.common.attention.cp_kda import ContextParallelInnerKDA
from torchtitan.models.common.attention.cp_mla import (
    AllGatherKVMLAFlexAttention,
    UlyssesMLAAttention,
)
from torchtitan.models.common.attention.kda import InnerKDA, KDA
from torchtitan.models.common.attention.mla import MLAAttention
from torchtitan.models.common.config_utils import decoder_vocab_size
from torchtitan.models.common.moe import RoutedExperts
from torchtitan.models.kimi_k3 import KIMI_K3_SPECIAL_TOKENS
from torchtitan.models.kimi_k3.attention import KimiMLAAttention
from torchtitan.models.kimi_k3.model import KimiK3Model
from torchtitan.observability.metrics import MetricsProcessor
from torchtitan.trainer import Trainer
from torchtitan_recipes.models.kimi_k3 import dist_muon_optimizer
from torchtitan_recipes.tests.models.kimi_k3 import (
    _kimi_k3_multimodal_dataloader,
    _KimiK3TrainerConfig,
    kimi_k3_debugmodel,
)

from torchtitan_ascend.config import override_target
from torchtitan_ascend.config.override_utils import add_override
from torchtitan_ascend.models.kimi_k3.flavors import build_model_config
from torchtitan_ascend.overrides.common.metrics import BatchFlopsMetricsProcessor
from torchtitan_ascend.overrides.kimi_k3.replay_training import AscendKimiTrainingEngine
from torchtitan_ascend.overrides.moonep.experts import npu_moonep
from torchtitan_ascend.overrides.moonep.settings import ExpertPrecision, MoonEPConfig
from torchtitan_ascend.overrides.moonep.training import MoonEPTrainer

_GATED_RMSNORM_REGION = "gated_rmsnorm"


def apply_npu_adapter(
    config: Trainer.Config,
    *,
    concat_qkv: bool = False,
    fused_conv_silu_grad: bool = False,
) -> None:
    """Apply Ascend KDA kernels, batch FLOPs metrics, and runtime settings."""
    from torchtitan_ascend.overrides.common.attention.kda import npu_kda

    config.model.local_compile.regions = [
        region
        for region in config.model.local_compile.regions
        if region != _GATED_RMSNORM_REGION
    ]
    # Cold-cache Triton compile takes minutes; init must cover it (train_timeout tier starts after step 1).
    config.comm.init_timeout_seconds = max(config.comm.init_timeout_seconds, 1800)
    config.comm.train_timeout_seconds = max(config.comm.train_timeout_seconds, 600)
    if type(config.metrics) is MetricsProcessor.Config:
        config.metrics = derive(config.metrics, BatchFlopsMetricsProcessor.Config)

    config.override.imports = [
        *config.override.imports,
        (
            override_target(npu_kda),
            {"concat_qkv": concat_qkv, "fused_conv_silu_grad": fused_conv_silu_grad},
        ),
    ]


def apply_npu_fusion(config: Trainer.Config) -> None:
    """Apply Ascend fused operators."""
    from torchtitan_ascend.overrides.common.activation.situglu import npu_situ_glu
    from torchtitan_ascend.overrides.common.attention.fusion_attention import (
        npu_fusion_attention,
    )
    from torchtitan_ascend.overrides.common.norm import npu_rmsnorm
    from torchtitan_ascend.overrides.common.sigmoid_gated_rmsnorm import (
        npu_gated_rmsnorm,
    )
    from torchtitan_ascend.overrides.kimi_k3.attn_res import npu_attn_res
    from torchtitan_ascend.overrides.kimi_k3.packed_vision_attention import (
        npu_packed_vision_attention,
    )
    from torchtitan_ascend.overrides.tile_rotary_mul import TileVisionRoPE

    # Parent overrides own their subtrees; exact child overrides skip these configs.
    for _, experts, *_ in config.model.traverse(RoutedExperts.Config):
        if type(experts.activation_fn) is SiTUGLU.Config:
            experts.activation_fn = npu_situ_glu(experts.activation_fn)
    config.override.imports = [
        *config.override.imports,
        override_target(npu_situ_glu),
        override_target(npu_fusion_attention),
        override_target(npu_rmsnorm),
        override_target(npu_gated_rmsnorm),
        override_target(npu_attn_res),
    ]
    config.model.vision_encoder = npu_packed_vision_attention(
        config.model.vision_encoder,
        use_ascend_rotary=True,
        fused_rope_apply=TileVisionRoPE.apply_rotary_emb,
    )


def apply_kda_cp_override(
    config: Trainer.Config, backend: Literal["ulysses", "kcp", "kcp_p2p"]
) -> None:
    """Select the Ascend KDA state exchange for a Kimi CP recipe."""
    from torchtitan_ascend.overrides.common.attention.kda import npu_kda

    if backend == "ulysses":
        from torchtitan_ascend.overrides.common.attention.ulysses_cp_kda import (
            npu_cp_kda,
        )
    elif backend in {"kcp", "kcp_p2p"}:
        from torchtitan_ascend.overrides.common.attention.kcp_cp_kda import npu_cp_kda
    else:
        raise ValueError(f"Unknown Ascend KDA CP backend: {backend}")
    kwargs = {"use_p2p": True} if backend == "kcp_p2p" else {}
    local_kda = override_target(npu_kda)
    for entry in config.override.imports:
        if isinstance(entry, tuple) and entry[0] == local_kda:
            if "concat_qkv" in entry[1]:
                kwargs["concat_qkv"] = entry[1]["concat_qkv"]
            break
    add_override(config, npu_cp_kda, kwargs=kwargs or None)


def apply_cp_transform(
    config: Trainer.Config,
    *,
    kda_cp_backend: Literal["ulysses", "kcp", "kcp_p2p"] = "ulysses",
    mla_cp_backend: Literal["ulysses", "allgather_kv"] = "ulysses",
) -> Trainer.Config:
    """Return a transformed copy using the selected KDA and MLA CP backends."""
    if mla_cp_backend not in {"ulysses", "allgather_kv"}:
        raise ValueError(f"Unknown MLA CP backend: {mla_cp_backend}")
    parallel = config.parallelism
    if parallel.context_parallel_degree < 2:
        raise ValueError("Ascend KDA CP requires context_parallel_degree >= 2")
    if parallel.context_parallel_load_balancer is not None:
        raise ValueError(
            "Ascend KDA CP requires contiguous partitions without a load balancer"
        )
    for layer in config.model.layers:
        if kda_cp_backend == "ulysses" and isinstance(layer.attention, KDA.Config):
            heads = layer.attention.n_heads
            partitions = (
                parallel.tensor_parallel_degree * parallel.context_parallel_degree
            )
            if heads % partitions:
                raise ValueError(
                    f"KDA heads ({heads}) must be divisible by TP * CP ({partitions}) for Ulysses"
                )

    mla_cp = (
        UlyssesMLAAttention
        if mla_cp_backend == "ulysses"
        else AllGatherKVMLAFlexAttention
    )
    transformed = apply_transforms(
        config,
        [
            ContextParallelTransform(
                inner_attention_map={
                    MLAAttention: mla_cp,
                    InnerKDA: ContextParallelInnerKDA,
                }
            )
        ],
    )
    apply_kda_cp_override(transformed, kda_cp_backend)
    return transformed


def kimi_k3_debugmodel_npu(
    *, parallelism: ParallelismConfig | None = None, attn_backend: str = "varlen"
) -> Trainer.Config:
    """Build the NPU debug recipe with DistMuon and multimodal test data."""
    config = kimi_k3_debugmodel(parallelism=parallelism, attn_backend=attn_backend)
    config.dataloader.dataset = MMSamplePackingConfig(
        dataset=config.dataloader.dataset,
        num_packing_bins=1,
    )
    config.optim.optimizer = dist_muon_optimizer(
        config.model,
        muon_lr=1e-5,
        adamw_lr=1e-5,
        parallelism=config.parallelism,
    )
    apply_npu_adapter(config)
    return config


def kimi_k3_7b_npu(
    *, parallelism: ParallelismConfig | None = None, attn_backend: str = "varlen"
) -> Trainer.Config:
    """Build the 13-layer, 32-expert NPU recipe with 2 MiB-aligned expert shards."""
    # Validate the requested topology after replacing the eight-expert debug model.
    config = kimi_k3_debugmodel(attn_backend=attn_backend)
    config.dataloader.dataset = MMSamplePackingConfig(
        dataset=config.dataloader.dataset,
        num_packing_bins=1,
    )
    if parallelism is not None:
        config.parallelism = parallelism
    config.model = build_model_config(
        "kimi-k3-7B",
        parallelism=config.parallelism,
        seq_len=config.model.max_context_length,
        attn_backend=attn_backend,
    )
    config.optim.optimizer = dist_muon_optimizer(
        config.model,
        muon_lr=1e-5,
        adamw_lr=1e-5,
        parallelism=config.parallelism,
    )
    config.__post_init__()
    apply_npu_adapter(config)
    return config


def kimi_k3_debugmodel_w4a8_npu(
    *, parallelism: ParallelismConfig | None = None, attn_backend: str = "varlen"
) -> Trainer.Config:
    """Opt into W4A8 for native routed experts; keep the BF16 recipe unchanged."""
    from torchtitan_ascend.overrides.quantization import W4A8QATTransform

    return apply_transforms(
        kimi_k3_debugmodel_npu(parallelism=parallelism, attn_backend=attn_backend),
        [
            W4A8QATTransform(
                include=[
                    "layers.*.feed_forward.routed_experts.w13",
                    "layers.*.feed_forward.routed_experts.w2",
                ]
            )
        ],
    )


def kimi_k3_7b_moonep(
    *, parallelism: ParallelismConfig | None = None, attn_backend: str = "varlen"
) -> MoonEPTrainer.Config:
    """Build the same 7B model and optimizer with MoonEP expert transport."""
    if parallelism is None:
        parallelism = ParallelismConfig(
            expert_parallel_degree=2, data_parallel_shard_degree=2
        )
    config = kimi_k3_7b_npu(parallelism=parallelism, attn_backend=attn_backend)
    return apply_moonep(config)


def get_quantization_transforms(
    config: Trainer.Config, *, precision: ExpertPrecision, dense: bool, moe: bool
) -> list[ModelConfigTransform]:
    """Share Kimi decoder selection across native EP and MoonEP."""
    if precision == "bf16":
        return []
    if precision == "w4a8" and dense:
        raise ValueError(
            "W4A8 does not support dense projections or shared experts. "
            "Set dense=False to quantize only routed experts."
        )

    from torchtitan.models.common.feed_forward import DenseFeedForward
    from torchtitan.models.common.moe import MoE

    from torchtitan_ascend.models.kimi_k3_1.dsa import KimiDSAAttention
    from torchtitan_ascend.overrides.quantization import (
        HIF8GroupedLinearTransform,
        HIF8LinearTransform,
        MXFP8GroupedLinearTransform,
        MXFP8LinearTransform,
        W4A8QATTransform,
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
        linear = {
            "mxfp8": MXFP8LinearTransform,
            "hifloat8": HIF8LinearTransform,
        }[precision]
        transforms.append(linear(fqns=dense_projections))
    if grouped_projections:
        if precision == "w4a8":
            transforms.append(W4A8QATTransform(include=sorted(grouped_projections)))
        elif precision == "hifloat8":
            transforms.append(HIF8GroupedLinearTransform(fqns=grouped_projections))
        else:
            transforms.append(MXFP8GroupedLinearTransform(fqns=grouped_projections))
    if not transforms:
        raise ValueError("Quantization requires at least one decoder projection")
    return transforms


def apply_moonep(
    config: Trainer.Config,
    *,
    expert_precision: ExpertPrecision = "bf16",
    dense: bool = True,
) -> MoonEPTrainer.Config:
    """Quantize stock projections together before MoonEP takes over dispatch."""
    settings = MoonEPConfig(expert_precision=expert_precision)
    settings.validate()
    transforms = get_quantization_transforms(
        config, precision=expert_precision, dense=dense, moe=True
    )
    result = apply_transforms(config, transforms)
    add_override(result, npu_moonep)
    return derive(result, MoonEPTrainer.Config, moonep=settings)


def apply_replay_config(
    config: Trainer.Config,
    *,
    capacity_mb: int,
    keep_rate: float,
    num_offload_layers: int,
) -> None:
    """Configure FP8 matrix outputs and original-precision attention replay."""
    from torchtitan_ascend.models.kimi_k3_1.dsa import KimiDSAAttention
    from torchtitan_ascend.overrides.kimi_k3.op_replay import KimiOpReplayConfig

    layers = config.model.layers
    if not 0 < num_offload_layers <= len(layers):
        raise ValueError(f"num_offload_layers must be in [1, {len(layers)}]")
    mm_ops = [
        "aten.linear.default",
        "aten.mm.default",
        "aten.matmul.default",
        "aten.bmm.default",
        "aten.addmm.default",
        "aten.baddbmm.default",
        "aten._grouped_mm.default",
        "npu.npu_grouped_matmul.default",
        "torchtitan_ascend.urma_dispatch_gmm.default",
        "torchtitan_ascend.urma_gmm_combine.default",
    ]
    projections = [f"layers.{{0-{num_offload_layers - 1}}}"]
    attention_modules = []
    attention_ops = ["torchtitan_ascend.varlen_attention.default"]
    for i, layer in enumerate(layers[:num_offload_layers]):
        prefix = f"layers.{i}.attention"
        if isinstance(layer.attention, KimiDSAAttention.Config):
            attention_modules.extend((f"{prefix}.indexer", f"{prefix}.inner_attention"))
            projections.append(f"{prefix}.inner_attention.wkv_b")
        elif isinstance(layer.attention, KimiMLAAttention.Config):
            attention_modules.append(f"{prefix}.inner_attention.inner_attention")
    if any(isinstance(layer.attention, KimiDSAAttention.Config) for layer in layers):
        if (
            config.parallelism.tensor_parallel_degree != 1
            or config.parallelism.context_parallel_degree != 1
        ):
            raise ValueError("Kimi masked DSA replay requires TP=1 and CP=1")
        attention_ops.extend(
            (
                *mm_ops,
                "npu.npu_lightning_indexer.default",
                "torchtitan_ascend.masked_dsa_attention.default",
                "torchtitan_ascend.dsa_indexer_kl_region.default",
            )
        )

    from fsdp_turbo.memory.op_replay.op_replay import OpReplayScopeConfig
    from fsdp_turbo.memory.swap.swap_manager import SwapPlanConfig

    config.activation_remat = KimiOpReplayConfig(
        swap_plan=SwapPlanConfig(
            capacity_mb=capacity_mb, keep_rate=keep_rate, eviction_policy="size_order"
        ),
        op_replay_scopes=(
            OpReplayScopeConfig(
                name="text_mm_gmm",
                apply_modules=projections,
                cache_ops=mm_ops,
                save_rng=False,
                quantizer="fp8_blockwise",
            ),
            OpReplayScopeConfig(
                name="attention",
                apply_modules=attention_modules,
                cache_ops=attention_ops,
                save_rng=False,
                quantizer=None,
            ),
        ),
        num_offload_layers=num_offload_layers,
    )


class AscendKimiTrainer(Trainer):
    engine_cls = AscendKimiTrainingEngine

    @dataclass(kw_only=True, slots=True)
    class Config(_KimiK3TrainerConfig):
        use_urma: bool = False


def kimi_k3_93l_npu_64p(
    *,
    model: KimiK3Model.Config | None = None,
    capacity_mb: int = 16384,
    keep_rate: float = 0.5,
) -> Trainer.Config:
    """Build the 64-rank, 93-layer multimodal K3 recipe with EP4 and activation offload."""
    parallelism = ParallelismConfig(
        data_parallel_shard_degree=64, expert_parallel_degree=4
    )
    if model is None:
        model = build_model_config(
            "kimi-k3-93l-28e", seq_len=8192, parallelism=parallelism
        )
    seq_len = model.max_context_length
    dataloader = _kimi_k3_multimodal_dataloader(MM_DATASETS["cc12m"])
    dataloader.dataset = MMSamplePackingConfig(
        dataset=dataloader.dataset, num_packing_bins=1
    )
    config = _KimiK3TrainerConfig(
        loss=ChunkedLossWrapper.Config(
            loss_fn=CrossEntropyLoss.Config(
                global_vocab_size=decoder_vocab_size(model)
            ),
        ),
        hf_assets_path="./tests/assets/tokenizer",
        tokenizer=MultiModalTokenizer.Config(**KIMI_K3_SPECIAL_TOKENS),
        metrics=MetricsProcessor.Config(log_freq=1),
        model=model,
        dataloader=dataloader,
        optim=Optim.Config(
            optimizer=dist_muon_optimizer(
                model,
                muon_lr=8e-4,
                adamw_lr=8e-4,
                parallelism=parallelism,
            ),
            lr_scheduler=LRSchedulersContainer.Config(
                warmup_steps=2,
                decay_ratio=0.8,
                decay_type="linear",
                min_lr_factor=0.0,
            ),
        ),
        precision=PrecisionConfig(dtype="bfloat16"),
        training=TrainingConfig(
            num_tokens_per_microbatch_per_dp_rank=seq_len,
            num_tokens_per_train_step=seq_len
            * parallelism.data_parallel_shard_degree
            * 8,
            steps=10,
            disable_accelerator_graphs=True,
        ),
        parallelism=parallelism,
        checkpointer=None,
        activation_remat=DefaultActivationRematConfig(),
    )
    config.debug.seed = 147
    apply_npu_adapter(config, concat_qkv=True, fused_conv_silu_grad=True)
    apply_npu_fusion(config)
    config.override.imports.append(
        "torchtitan_ascend.overrides.common.moe.urma.npu_urma_routed_experts"
    )
    apply_replay_config(
        config, capacity_mb=capacity_mb, keep_rate=keep_rate, num_offload_layers=80
    )
    return derive(config, AscendKimiTrainer.Config, use_urma=True)
