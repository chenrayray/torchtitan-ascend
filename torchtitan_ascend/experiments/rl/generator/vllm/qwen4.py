# SPDX-License-Identifier: BSD-3-Clause
"""Serve the Qwen4 text policy with the Qwen4 model shipped in vLLM-Ascend."""

import logging
import os
from dataclasses import dataclass, field

import torch
import torch.distributed as dist
import torch_npu
from torchtitan.models.common import HiMidLoLinear
from torchtitan.rl.generator.vllm.config import VLLMCudaGraphConfig

from torchtitan.rl.generator.vllm.engine import VLLMEngine
from vllm import EngineArgs
from vllm.config import set_current_vllm_config
from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
from vllm.model_executor.model_loader.reload import finish_reload, start_reload
from vllm.platforms import current_platform


class Qwen4VLLMEngine(VLLMEngine):
    @dataclass(kw_only=True, slots=True)
    class Config(VLLMEngine.Config):
        cuda_graph: VLLMCudaGraphConfig = field(
            default_factory=lambda: VLLMCudaGraphConfig(mode="NONE")
        )

    def __init__(self, config, *, model, model_path, **kwargs):
        if (
            config.cuda_graph.mode != "NONE"
            or config.extra_engine_args
            or config.session_kv_holder is not None
        ):
            raise ValueError("Qwen4 GRPO requires the fixed eager engine configuration")
        if not kwargs["reset_kv_cache_on_model_state_dict_load"]:
            raise ValueError("Policy updates require a KV reset")

        from vllm.triton_utils import dispatcher

        from torchtitan_ascend._setup import qwen4_dispatcher_context

        with qwen4_dispatcher_context(dispatcher):
            super().__init__(config, model=model, model_path=model_path, **kwargs)
        self._prepare_policy(model, model_path)

        # vLLM has now selected the local device and registered its kernels.
        # Monarch dedicates this process to a single Qwen4 generator.
        from .qwen4_kernels import apply_rollout_kernels

        apply_rollout_kernels()

    @staticmethod
    def _setup(model, *, parallelism, checkpointer, dist_moe_runtime, batch_invariant):
        # Native vLLM owns the decoder. TorchStore provides all policy weights.
        if checkpointer is not None or dist_moe_runtime is not None or batch_invariant:
            raise ValueError("Use TorchStore and native Ascend deterministic kernels")
        if current_platform.device_type != "npu":
            raise RuntimeError("Qwen4 GRPO requires vLLM-Ascend")
        torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
        torch.empty(1, device="npu")

    def _build_engine_args(
        self,
        model,
        *,
        parallelism,
        model_path,
        max_num_seqs,
        model_dtype,
        gpu_memory_limit,
        max_num_batched_tokens,
        seed,
    ):
        if (
            parallelism.tensor_parallel_degree != 4
            or parallelism.data_parallel_degree != 1
            or parallelism.expert_parallel_degree != 1
        ):
            raise ValueError("Qwen4 rollout uses one tensor-parallel replica")
        if not isinstance(model.lm_head, HiMidLoLinear.Config):
            raise ValueError("Qwen4 TP4 rollout requires a FP32 policy head")
        return EngineArgs(
            model=model_path,
            dtype=model_dtype,
            load_format="dummy",
            tensor_parallel_size=4,
            distributed_executor_backend="external_launcher",
            max_model_len=model.max_context_length,
            max_num_seqs=max_num_seqs,
            max_num_batched_tokens=max_num_batched_tokens,
            gpu_memory_utilization=gpu_memory_limit,
            hf_overrides={"head_dtype": "float32"},
            language_model_only=True,
            enable_chunked_prefill=True,
            enforce_eager=True,
            skip_tokenizer_init=True,
            enable_prefix_caching=False,
            enable_return_routed_experts=False,
            generation_config="vllm",
            logprobs_mode="processed_logprobs",
            scheduling_policy="priority",
            seed=seed or 0,
            engram_config={"cpu_offload": True, "dp_shared_memory": False},
            additional_config={"rl_config": {"enabled": True}, "weight_nz_mode": 0},
        )

    def _prepare_policy(self, model, model_path):
        from vllm_ascend.models.qwen4_exp import AscendQwen4ExpForConditionalGeneration

        self._model = self._get_model()

        cfg = self._engine.vllm_config
        model_config = cfg.model_config
        if (
            cfg.aux_output_config.enable_return_routed_experts
            or cfg.cache_config.enable_prefix_caching
        ):
            raise ValueError(
                "Exact policy requires independent routing and no prefix cache"
            )
        if torch_npu.npu._get_deterministic_level() != 3:
            raise RuntimeError("Generator lost NPU deterministic level 3")
        if (
            model_config.head_dtype != torch.float32
            or model_config.hf_text_config.indexer_budget != 2048
        ):
            raise ValueError("Expected FP32 logits and a 2048-token QSA budget")
        logging.getLogger(__name__).info(
            "Qwen4 rollout rank=%d level=3 replay=False prefix_cache=False",
            dist.get_rank(),
        )
        if not isinstance(self._model, AscendQwen4ExpForConditionalGeneration):
            raise TypeError(
                f"Expected the vLLM-Ascend Qwen4 model, got {type(self._model)}"
            )
        # TorchStore reshards the trainer's DTensors into one complete CPU
        # snapshot per TP rank. The only real decoder here belongs to vLLM.
        with torch.device("meta"):
            template = model.build()
        self._adapter = template.state_dict_adapter_cls(model, model_path)
        dtype = model_config.dtype
        buffers = dict(template.named_buffers())
        self._prefetched = {
            name: torch.empty_like(
                t,
                device="cpu",
                dtype=t.dtype if name in buffers else dtype,
                pin_memory=True,
            )
            for name, t in template.state_dict().items()
        }

    @property
    def prefetched_model_state_dict(self):
        return self._prefetched

    @torch.inference_mode()
    def load_prefetched_model_state_dict(self):
        config = self._engine.vllm_config
        # Keep each module's keys together for vLLM's recursive weight loader.
        weights = self._adapter.to_hf(self._prefetched)
        with set_current_vllm_config(config):
            start_reload(self._model)
            loaded = self._model.load_weights(iter(sorted(weights.items())))
            DefaultModelLoader(config.load_config).track_weights_loading(
                self._model, loaded
            )
            finish_reload(self._model, config.model_config, torch.device("npu"))

        if not self._engine.reset_prefix_cache(reset_running_requests=True):
            raise RuntimeError("Could not reset the Qwen4 KV cache after reload")
        torch.npu.synchronize()
        # Rank zero must wait for every TP shard before acknowledging the policy.
        dist.barrier()
        logging.getLogger(__name__).info(
            "Qwen4 TP rank %d applied the prefetched TorchStore policy", dist.get_rank()
        )

    def shutdown(self) -> None:
        super().shutdown()
        self._engine.engine_core.shutdown()
