# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Qwen4-35B-A3B recipe on the local Flash-Next port.

``qwen4_35b_a3b`` trains the released geometry on the C4 test split through
the standard TorchTitan data path with the Flash-Next optimizer policy. It is
launched through ``torchtitan_ascend.train`` with
``MODULE=torchtitan_ascend_recipes.models.qwen4_native``.
"""

from copy import copy, deepcopy
from typing import Any, cast

from torchtitan.components.data import ConcatThenSplitPackingConfig, GrainDataLoader
from torchtitan.components.data.collators import TextCollator
from torchtitan.components.data.text_datasets import DATASETS
from torchtitan.components.loss import ChunkedLossWrapper, CrossEntropyLoss
from torchtitan.components.optim import LRSchedulersContainer, Optim
from torchtitan.config import DebugConfig, derive, TrainingConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.activation_remat import FullActivationRematConfig
from torchtitan.observability.metrics import MetricsProcessor
from torchtitan.trainer import Trainer

from torchtitan_ascend.config import override_target
from torchtitan_ascend.config.override_utils import (
    add_override,
    has_override,
    swap_override,
)
from torchtitan_ascend.models.qwen3_8_flash_next.attention import QSAIndexerLoss
from torchtitan_ascend.models.qwen4_native import build_model_config, enable_qsa_fusion
from torchtitan_ascend.overrides.common.attention.fusion_attention import (
    npu_fusion_attention,
)
from torchtitan_ascend.overrides.common.attention.gdn import npu_gated_delta_net
from torchtitan_ascend.overrides.qwen4_native import (
    host_vp_ngram_embedding,
    npu_host_ple_optimizer,
)
from torchtitan_ascend_recipes.models.qwen3_8_flash_next import make_dist_muon_optimizer


def apply_npu_adapter(config: Trainer.Config) -> None:
    """Install the default Ascend overrides for Qwen4."""
    config.override.imports = [
        *config.override.imports,
        override_target(npu_gated_delta_net),
        override_target(host_vp_ngram_embedding),
    ]


def qwen4_35b_a3b(
    *,
    seq_len: int = 4096,
    tokens_per_microbatch: int | None = None,
    steps: int = 10,
    lr: float = 1e-5,
    hf_assets_path: str = "./assets/hf/Qwen4-35B-A3B",
) -> Trainer.Config:
    """Train the released 35B-A3B geometry on C4-test with FSDP2 and EP8.

    Shape: 40 layers (10 QSA + 30 GDN), hidden 2,048, 256 experts top-8,
    hyper-connection rank 256, 10M-base PLE table padded to 512 rows. The
    optimizer is the Flash-Next policy (DistMuon for matrix projections,
    host-resident sparse Adam for the PLE table, AdamW for the rest).
    """
    if tokens_per_microbatch is None:
        tokens_per_microbatch = 2 * seq_len
    parallelism = ParallelismConfig(
        data_parallel_shard_degree=8,
        expert_parallel_degree=8,
        enable_sequence_parallel=False,
    )
    model = build_model_config(
        "35B-A3B",
        seq_len=seq_len,
        parallelism=parallelism,
        indexer_loss=cast(Any, QSAIndexerLoss.Config)(coeff=1.0, reduce_mesh="loss"),
    )
    model.local_compile_regions = []
    enable_qsa_fusion(model)
    optimizer = npu_host_ple_optimizer(
        make_dist_muon_optimizer(model, parallelism=parallelism, lr=lr)
    )
    config = Trainer.Config(
        model=model,
        parallelism=parallelism,
        hf_assets_path=hf_assets_path,
        loss=ChunkedLossWrapper.Config(
            loss_fn=CrossEntropyLoss.Config(global_vocab_size=model.vocab_size),
        ),
        dataloader=GrainDataLoader.Config(
            dataset=ConcatThenSplitPackingConfig(dataset=DATASETS["c4_test"]),
            collator=TextCollator.Config(),
            shuffle=False,
        ),
        optim=Optim.Config(
            optimizer=optimizer,
            lr_scheduler=LRSchedulersContainer.Config(
                warmup_steps=5,
                decay_ratio=0.8,
                decay_type="linear",
                min_lr_factor=0.0,
            ),
        ),
        training=TrainingConfig(
            dtype="float32",
            mixed_precision_param="bfloat16",
            mixed_precision_reduce="float32",
            num_tokens_per_microbatch_per_dp_rank=tokens_per_microbatch,
            max_context_length=model.max_context_length,
            steps=steps,
            disable_cuda_graphs=True,
        ),
        checkpointer=None,
        activation_remat=FullActivationRematConfig(),
        metrics=MetricsProcessor.Config(log_freq=1),
        debug=DebugConfig(seed=42, deterministic=False),
    )
    apply_npu_adapter(config)
    return config


def qwen4_35b_a3b_mm(**kwargs) -> Trainer.Config:
    """Build the vision-enabled recipe. Supply a multimodal tokenizer and loader."""
    config = qwen4_35b_a3b(**kwargs)
    config.model = build_model_config(
        "35B-A3B_mm",
        seq_len=config.training.max_context_length,
        parallelism=config.parallelism,
        indexer_loss=cast(Any, QSAIndexerLoss.Config)(coeff=1.0, reduce_mesh="loss"),
    )
    config.model.local_compile_regions = []
    enable_qsa_fusion(config.model)
    add_override(config, npu_fusion_attention)
    return config


def apply_multimodal_fusions(
    config: Trainer.Config,
    *,
    gdn: str = "bnsd",
    qsa_indexer: str = "ascendc",
    qhc: str = "ascendc",
    residual_injection: str = "both",
) -> None:
    """Select the fixed-document Qwen4-35B-A3B multimodal training path."""
    from torchtitan_ascend.models.qwen4_native import Qwen38FlashNextModel
    from torchtitan_ascend.overrides.qwen4_native import fusion, layers, qsa

    if gdn not in ("bnsd", "turbo"):
        raise ValueError("GDN requires bnsd or turbo")
    if qsa_indexer not in ("ascendc", "triton") or qhc not in ("ascendc", "triton"):
        raise ValueError("QSA indexer and QHC require ascendc or triton")
    if residual_injection not in ("both", "attention", "mlp", "none"):
        raise ValueError("Unknown QHC residual injection scope")
    p, training, model = config.parallelism, config.training, config.model
    if (
        p.tensor_parallel_degree,
        p.context_parallel_degree,
        p.pipeline_parallel_degree,
    ) != (1, 1, 1):
        raise ValueError("Qwen4 multimodal fusion requires TP1, CP1 and PP1")
    if (
        training.dtype,
        training.mixed_precision_param,
        training.mixed_precision_reduce,
    ) != ("float32", "bfloat16", "float32"):
        raise ValueError(
            "Expected FP32 master parameters, BF16 compute and FP32 reduction"
        )
    if type(model) is not Qwen38FlashNextModel.Config or model.vision_encoder is None:
        raise ValueError("Expected an unfused 35B-A3B_mm model")
    seq_len = model.max_context_length
    if (
        seq_len <= 0
        or training.max_context_length != seq_len
        or training.num_tokens_per_microbatch_per_dp_rank % seq_len
    ):
        raise ValueError(
            "Expected matching sequence lengths and complete documents per microbatch"
        )
    from torchtitan_ascend.overrides.common.activation.swiglu import npu_fused_swiglu
    from torchtitan_ascend.overrides.common.linear.grouped_linear import (
        npu_grouped_linear,
    )
    from torchtitan_ascend.overrides.common.moe.token_dispatcher import (
        npu_token_dispatcher,
    )

    # Isolate nested configs before TorchTitan applies the selected factories.
    fused_model = derive(deepcopy(model), fusion.AscendQwen4Model.Config)
    fused_model.lm_head, config.loss = fusion.chunked_cross_entropy(
        fused_model, config.loss
    )
    config.model = fused_model
    config.override = copy(config.override)
    # Each parent factory owns its full subtree, including the base NPU adapters.
    add_override(
        config,
        fusion.npu_qwen4_gdn,
        kwargs={"seq_len": seq_len, "turbo_gdn": gdn == "turbo"},
    )
    swap_override(config, remove=npu_gated_delta_net, add=fusion.npu_qwen4_gdn)
    add_override(
        config,
        layers.npu_ple,
        kwargs={
            "seq_len": seq_len,
            "host_vp": has_override(config, host_vp_ngram_embedding),
        },
    )
    swap_override(config, remove=host_vp_ngram_embedding, add=layers.npu_ple)
    add_override(
        config,
        qsa.npu_qsa,
        kwargs={"seq_len": seq_len, "triton_indexer": qsa_indexer == "triton"},
    )
    qhc_kwargs = {"seq_len": seq_len, "triton_mix": qhc == "triton"}
    add_override(config, layers.npu_qhc_mixer, kwargs=qhc_kwargs)
    for factory in (layers.npu_attention_qhc, layers.npu_mlp_qhc):
        add_override(
            config,
            factory,
            kwargs={**qhc_kwargs, "residual_injection": residual_injection},
        )

    # Preserve explicitly selected factories and their keyword arguments.
    add_override(config, npu_grouped_linear, kwargs={"direct_weight_grad": True})
    add_override(config, npu_fused_swiglu)
    add_override(config, npu_token_dispatcher)
