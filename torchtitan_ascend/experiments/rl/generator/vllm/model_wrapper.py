# SPDX-License-Identifier: BSD-3-Clause
"""Run TorchTitan text policies with vLLM-Ascend paged attention."""

from contextlib import nullcontext
from copy import deepcopy

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.tensor import DTensor, Replicate
from torchtitan.config import TrainingConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.parallelism_context import ParallelismContext
from torchtitan.models.common.decoder import Decoder

from .attention import configure_hybrid_state, configure_paged_attention


class AscendTorchTitanModel(nn.Module):
    """Adapt a TorchTitan decoder to vLLM model I/O and paged attention."""

    is_text_generation_model = True

    @classmethod
    def configure_vllm_model(cls, model_config):
        configure_hybrid_state(cls, model_config)

    def __init__(self, *, model_config: Decoder.Config, vllm_config, prefix="") -> None:
        super().__init__()
        parallel = vllm_config.parallel_config
        dp = parallel.data_parallel_size
        if (
            parallel.tensor_parallel_size != 1
            or parallel.pipeline_parallel_size != 1
            or parallel.enable_expert_parallel != (dp > 1)
        ):
            raise ValueError("The resident model requires TP=PP=1 and DP=EP")
        self.parallelism_context = None
        if dp > 1:
            self.parallelism_context = ParallelismContext(
                dp_replicate=1,
                dp_shard=dp,
                cp=1,
                tp=1,
                pp=1,
                ep=dp,
                world_size=dist.get_world_size(),
                enable_sequence_parallel=False,
            )
        if dp > 1 and model_config.first_moe is None:
            raise ValueError("Ascend expert parallel generation requires a MoE policy")
        if getattr(model_config, "vision_encoder", None) is not None:
            raise ValueError("Ascend rollout currently requires a text-only policy")
        self.config = deepcopy(model_config)
        for index, layer in enumerate(self.config.layers):
            configure_paged_attention(layer.attention, layer_index=index)
        if self.parallelism_context is None:
            self.model = self.config.build()
        else:
            with self._spmd(), torch.device("meta"):
                self.model = self.config.build()
            self.model = self.model.parallelize(
                parallelism_context=self.parallelism_context,
                parallelism=ParallelismConfig(
                    data_parallel_shard_degree=dp,
                    expert_parallel_degree=dp,
                    enable_sequence_parallel=False,
                    fsdp_reshard_after_forward="never",
                ),
                training=TrainingConfig(),
                local_compile_regions=[],
                activation_remat=None,
                dump_folder="",
            )
            self.model.to_empty(device=vllm_config.device_config.device)
        self.model._skip_lm_head = True
        with torch.no_grad(), self._spmd():
            self.model.init_weights(buffer_device=None)

    def get_policy_model(self) -> Decoder:
        """Expose the native module and its state dict for TorchStore updates."""
        return self.model

    def _spmd(self):
        if self.parallelism_context is None:
            return nullcontext()
        return self.parallelism_context.activate_spmd()

    def embed_input_ids(self, input_ids):
        return self.model.tok_embeddings(input_ids)

    def forward(
        self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None
    ):
        if (
            input_ids is None
            or inputs_embeds is not None
            or intermediate_tensors is not None
        ):
            raise ValueError("The text policy expects token IDs")
        with self._spmd():
            result = self.model(input_ids, positions=positions, attention_metadata=None)
        if isinstance(result, DTensor):
            if not all(isinstance(p, Replicate) for p in result.placements):
                raise ValueError("vLLM requires replicated hidden states")
            result = result.to_local()
        return result

    def compute_logits(self, hidden_states):
        with self._spmd():
            return self.model.lm_head(hidden_states)
