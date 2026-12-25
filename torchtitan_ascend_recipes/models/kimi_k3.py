# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
# Adapted from TorchTitan training recipes. See LICENSE.

"""Kimi K3 on Ascend using upstream recipes and Ascend KDA kernels."""

from typing import Literal

from torchtitan.components.data.multimodal.mm_datasets import MMSamplePackingConfig

from torchtitan.config import derive
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.config.transform import (
    apply_transforms,
    ContextParallelTransform,
    ModelConfigTransform,
)
from torchtitan.models.common.activation import SiTUGLU
from torchtitan.models.common.attention.cp_kda import ContextParallelInnerKDA
from torchtitan.models.common.attention.cp_mla import (
    AllGatherKVMLAFlexAttention,
    UlyssesMLAAttention,
)
from torchtitan.models.common.attention.kda import InnerKDA, KDA
from torchtitan.models.common.attention.mla import MLAAttention
from torchtitan.models.common.moe import RoutedExperts
from torchtitan.observability.metrics import MetricsProcessor
from torchtitan.trainer import Trainer
from torchtitan_recipes.tests.models.kimi_k3 import (
    _dist_muon_optimizer,
    kimi_k3_debugmodel,
)

from torchtitan_ascend.config import override_target
from torchtitan_ascend.config.override_utils import add_override
from torchtitan_ascend.models.kimi_k3.flavors import build_model_config
from torchtitan_ascend.overrides.common.metrics import BatchFlopsMetricsProcessor
from torchtitan_ascend.overrides.moonep.experts import npu_moonep
from torchtitan_ascend.overrides.moonep.settings import ExpertPrecision, MoonEPConfig
from torchtitan_ascend.overrides.moonep.training import MoonEPTrainer

_GATED_RMSNORM_REGION = "gated_rmsnorm"


def apply_npu_adapter(config: Trainer.Config, *, concat_qkv: bool = False) -> None:
    """Apply Ascend KDA kernels, batch FLOPs metrics, and runtime settings."""
    from torchtitan_ascend.overrides.common.attention.kda import npu_kda

    config.model.local_compile_regions = [
        region
        for region in config.model.local_compile_regions
        if region != _GATED_RMSNORM_REGION
    ]
    # Cold-cache Triton compile takes minutes; init must cover it (train_timeout tier starts after step 1).
    config.comm.init_timeout_seconds = max(config.comm.init_timeout_seconds, 1800)
    config.comm.train_timeout_seconds = max(config.comm.train_timeout_seconds, 600)
    if type(config.metrics) is MetricsProcessor.Config:
        config.metrics = derive(config.metrics, BatchFlopsMetricsProcessor.Config)

    config.override.imports = [
        *config.override.imports,
        (override_target(npu_kda), {"concat_qkv": concat_qkv}),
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
    config.optim.optimizer = _dist_muon_optimizer(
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
        seq_len=config.training.max_context_length,
        attn_backend=attn_backend,
    )
    config.optim.optimizer = _dist_muon_optimizer(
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
