# SPDX-License-Identifier: BSD-3-Clause

"""Qwen4 text reference backend with TorchTitan training lifecycle."""

import json
import math
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import cast

import torch
from torch import nn
from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from torchtitan.distributed.activation_remat import FullActivationRematConfig
from torchtitan.distributed.fsdp import (
    disable_fsdp_gradient_division,
    get_fsdp_reshard_after_forward_policy,
)
from torchtitan.models.base.model import BaseModel
from torchtitan.models.base.state_dict_adapter import StateDictAdapter

from .checkpoint import (
    digest,
    FP8_REPO,
    FP8_REVISION,
    INDEX_NAME,
    read_index,
    target_weights,
)
from .ple import Qwen4VocabEmbedding


@dataclass(kw_only=True, slots=True)
class Qwen4ActivationRematConfig(FullActivationRematConfig):
    """Use Transformers' layer-level recomputation with TorchTitan's lifecycle."""

    def apply(self, model):
        for layer in model.model.language_model.layers:
            layer.gradient_checkpointing = True
            layer._gradient_checkpointing_func = partial(
                checkpoint, use_reentrant=False
            )


class Qwen4TextStateDictAdapter(StateDictAdapter):
    """Prepared base weights have native text FQNs and no adapter state."""

    def __init__(self, model_config, hf_assets_path):
        del hf_assets_path
        # The prepared shard index is read by the HF storage reader. Native
        # training checkpoints are saved by DCP; FP8 has a separate exporter.
        super().__init__(model_config, None)

    def to_hf(self, state_dict, *, to_quantized_layout=False):
        if to_quantized_layout:
            raise ValueError("TorchTitan loads the prepared BF16 text checkpoint")
        return {
            name: value
            for name, value in state_dict.items()
            if not name.endswith((".lora_a.weight", ".lora_b.weight"))
        }

    def from_hf(self, hf_state_dict, *, is_quantized_layout=False):
        if is_quantized_layout:
            raise ValueError("TorchTitan loads the prepared BF16 text checkpoint")
        return hf_state_dict


class _BF16AdapterMatrix(nn.Linear):
    """Cast FP32 master weights only for this projection's computation."""

    def forward(self, inputs):
        weight = cast(nn.Linear, self).weight
        return F.linear(inputs, weight.to(dtype=inputs.dtype))


class Qwen4LoRAProjection(nn.Module):
    def __init__(self, original: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.weight = original.weight
        self.bias = original.bias
        self.scaling = alpha / rank
        self.lora_a: nn.Linear = _BF16AdapterMatrix(
            original.in_features,
            rank,
            bias=False,
            device=original.weight.device,
            dtype=torch.float32,
        )
        self.lora_b: nn.Linear = _BF16AdapterMatrix(
            rank,
            original.out_features,
            bias=False,
            device=original.weight.device,
            dtype=torch.float32,
        )

    def forward(self, inputs):
        base = F.linear(inputs, self.weight, self.bias)
        return base + self.lora_b(self.lora_a(inputs)) * self.scaling


class Qwen4TextModel(BaseModel):
    """Reuse the Transformers Qwen4 GDN, QSA, routed experts and PLE semantics."""

    state_dict_adapter_cls = Qwen4TextStateDictAdapter
    supports_pipeline_parallel = False
    _skip_lm_head = False

    @dataclass(kw_only=True, slots=True)
    class Config(BaseModel.Config):
        weights_path: str
        max_context_length: int = 1024
        rank: int = 8
        alpha: float = 16.0
        debug_fixture: bool = False
        ple_cpu_offload: bool = False
        ple_vocab_shard: bool = False
        trim_right_padding: bool = False

        def get_nparams_and_flops(self, model, seq_len):
            del seq_len
            # Matrix operations only. Frozen projections backpropagate to
            # inputs, while trainable adapters also compute weight gradients.
            config = model.model.language_model.config
            total = flops = 0
            for name, param in model.named_parameters():
                size = param.numel()
                total += size
                if (
                    param.ndim < 2
                    or ".ngram_embedding." in name
                    or ".embed_tokens." in name
                ):
                    continue
                if ".mlp.experts." in name:
                    size = size * config.num_experts_per_tok // config.num_experts
                flops += (6 if param.requires_grad else 4) * size
            return total, flops

    def __init__(self, config: Config):
        super().__init__()
        from transformers import Qwen4MoeConfig
        from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextModel

        weights = Path(config.weights_path)
        receipt = json.loads((weights / "qwen4_training_weights.json").read_text())
        if receipt["index_sha256"] != digest(weights / INDEX_NAME):
            raise ValueError("Prepared Qwen4 weight index does not match its receipt")
        if not config.debug_fixture and (
            receipt["source"] != FP8_REPO or receipt["revision"] != FP8_REVISION
        ):
            raise ValueError("The recipe requires the pinned official FP8 source")
        hf = Qwen4MoeConfig.from_pretrained(weights, local_files_only=True).text_config
        if hf.tie_word_embeddings:
            raise ValueError("The Qwen4 text recipe requires untied embeddings")
        hf._attn_implementation = "eager"
        hf._experts_implementation = "eager"
        hf.use_cache = False
        self._ple_cpu_offload = config.ple_cpu_offload
        self._ple_vocab_shard = config.ple_vocab_shard
        self._trim_right_padding = config.trim_right_padding
        self.model = nn.Module()
        self.model.language_model = Qwen4MoeTextModel(hf).to(dtype=self.parameter_dtype)
        self.lm_head = nn.Linear(
            hf.hidden_size, hf.vocab_size, bias=False, dtype=self.parameter_dtype
        )
        self._configure_trainable_parameters(config, weights, hf.layer_types)

    parameter_dtype = torch.bfloat16
    sharded_compute_dtype = None

    def _configure_trainable_parameters(self, config, weights, layer_types):
        if config.rank <= 0 or not 0 < config.alpha < float("inf"):
            raise ValueError("LoRA rank and alpha must be positive")
        model = cast(nn.Module, self)
        model.requires_grad_(False)
        index = read_index(weights)
        targets = target_weights({"text_config": {"layer_types": layer_types}}, index)
        for key in targets:
            parent_name, name = key.removesuffix(".weight").rsplit(".", 1)
            parent = model.get_submodule(parent_name)
            linear = getattr(parent, name)
            setattr(
                parent, name, Qwen4LoRAProjection(linear, config.rank, config.alpha)
            )
        self._expected_trainable = frozenset(
            f"{key.removesuffix('.weight')}.lora_{side}.weight"
            for key in targets
            for side in ("a", "b")
        )

    def to_empty(self, *, device, recurse=True):
        if (
            not self._ple_cpu_offload
            or not recurse
            or torch.device(device).type == "cpu"
        ):
            return super().to_empty(device=device, recurse=recurse)
        ngrams = [
            layer.ple.ple_embedding
            for layer in self.model.language_model.layers
            if layer.ple is not None
        ]
        tables = [(ngram, ngram._modules.pop("ngram_embedding")) for ngram in ngrams]
        try:
            super().to_empty(device=device, recurse=recurse)
        finally:
            for ngram, table in tables:
                ngram.add_module("ngram_embedding", table)
        for _, table in tables:
            table.to_empty(device="cpu")
        return self

    def init_states(self, *, buffer_device=None):
        # Trainer materializes empty storage before loading the frozen base.
        # The prepared checkpoint carries PLE hash buffers, but not RoPE frequencies.
        rope = self.model.language_model.rotary_emb
        if rope.rope_type != "default":
            raise ValueError("The Qwen4 recipe expects the official default RoPE")
        inv_freq, _ = rope.compute_default_rope_parameters(rope.config)
        device = buffer_device if buffer_device is not None else rope.inv_freq.device
        rope.inv_freq = inv_freq.to(device=device, dtype=torch.float32)
        rope.original_inv_freq = rope.inv_freq.clone()
        model = cast(nn.Module, self)
        for module in model.modules():
            if isinstance(module, Qwen4LoRAProjection):
                nn.init.kaiming_uniform_(module.lora_a.weight, a=math.sqrt(5))
                nn.init.zeros_(module.lora_b.weight)
        actual = {
            name for name, value in model.named_parameters() if value.requires_grad
        }
        if actual != self._expected_trainable:
            raise RuntimeError("Qwen4 trainable parameters do not match the recipe")

    def preprocess_inputs(self, input_dict, **kwargs):
        # The recipe provides one right-padded sequence per microbatch.
        attention = ~input_dict["padding_mask"]
        if self._trim_right_padding:
            length = int(attention.sum().item())
            return input_dict["input"][:length], input_dict["labels"][:length], {}, {}
        return (
            input_dict["input"],
            input_dict["labels"],
            {"attention_mask": attention.unsqueeze(0)},
            {},
        )

    def forward(self, tokens, *, attention_mask=None):
        hidden = self.model.language_model(
            input_ids=tokens.unsqueeze(0),
            attention_mask=attention_mask,
            use_cache=False,
        ).last_hidden_state.squeeze(0)
        return hidden if self._skip_lm_head else self.lm_head(hidden)

    def _parallelize(self, parallelism_context):
        # The reference decoder owns ordinary HF modules. Only FSDP2 acts on
        # them, without the Module protocol's tensor-parallel transformations.
        if any(
            (
                parallelism_context.tp_enabled,
                parallelism_context.cp_enabled,
                parallelism_context.ep_enabled,
                parallelism_context.dp_replicate_enabled,
            )
        ):
            raise ValueError("The Qwen4 reference recipe supports single rank or FSDP2")
        if self._ple_cpu_offload and parallelism_context.fsdp_enabled:
            raise ValueError("Qwen4 CPU PLE placement is only available on one rank")
        if (
            self._ple_vocab_shard
            and self._trim_right_padding
            and parallelism_context.fsdp_enabled
        ):
            raise ValueError(
                "Qwen4 PLE vocabulary sharding requires fixed-length batches"
            )

    def _apply_fsdp(self, *, parallelism_context, training, parallelism):
        if not parallelism_context.fsdp_enabled:
            return
        if training.enable_cpu_offload:
            raise ValueError(
                "The initial Qwen4 FSDP recipe does not declare CPU offload"
            )
        # Transformers supplies ordinary parameters. FSDP2 creates their
        # DTensor storage on the data-parallel shard mesh.
        mesh = parallelism_context.get_mesh("dp_shard")
        reshard = get_fsdp_reshard_after_forward_policy(
            parallelism.fsdp_reshard_after_forward, pp_enabled=False
        )
        kwargs = {
            "mesh": mesh,
            "mp_policy": MixedPrecisionPolicy(
                param_dtype=self.sharded_compute_dtype,
                reduce_dtype=torch.float32,
                cast_forward_inputs=False,
            ),
            "reshard_after_forward": reshard,
        }
        model = self.model.language_model
        if self._ple_vocab_shard:
            ignored = set()
            for layer in model.layers:
                if layer.ple is None:
                    continue
                ngram = layer.ple.ple_embedding
                ngram.ngram_embedding = self._shard_vocab(ngram.ngram_embedding, mesh)
                ignored.add(ngram.ngram_embedding.weight)
            kwargs["ignored_params"] = ignored
        fully_shard(model.embed_tokens, **kwargs)
        for layer in model.layers:
            self._shard_layer_components(layer, kwargs)
            fully_shard(layer, **kwargs)
        fully_shard(self.lm_head, **kwargs)
        fully_shard(self, **kwargs)
        disable_fsdp_gradient_division(self)

    def _shard_vocab(self, embedding, mesh):
        return Qwen4VocabEmbedding(embedding, mesh)

    def _shard_layer_components(self, layer, kwargs) -> None:
        for module in layer.modules():
            if isinstance(module, Qwen4LoRAProjection):
                fully_shard(module.lora_a, **kwargs)
                fully_shard(module.lora_b, **kwargs)
