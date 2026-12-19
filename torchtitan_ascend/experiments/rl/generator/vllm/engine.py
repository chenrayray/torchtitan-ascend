# SPDX-License-Identifier: BSD-3-Clause
"""Drive the Ascend eager vLLM engine from TitanRL's generator loop."""

import logging
import os
from dataclasses import dataclass
from pkgutil import resolve_name

import torch
import torch.distributed as dist
from torch.distributed._state_dict_utils import _create_cpu_state_dict
from torchtitan.rl.generator.engine import GenerationEngine
from torchtitan.rl.generator.vllm.engine import VLLMEngine
from vllm import EngineArgs, LLMEngine
from vllm.model_executor.models import ModelRegistry
from vllm.platforms import current_platform

logger = logging.getLogger(__name__)


def _register_policy_model(architecture, wrapper_path, model_config):
    wrapper = resolve_name(wrapper_path)

    # This engine uses the in-process external launcher, with one engine per actor.
    class PolicyModelFromConfig(wrapper):
        def __init__(self, *, vllm_config, prefix=""):
            super().__init__(
                model_config=model_config, vllm_config=vllm_config, prefix=prefix
            )

    configure_model = getattr(PolicyModelFromConfig, "configure_vllm_model", None)
    if configure_model is not None:
        configure_model(model_config)
    ModelRegistry.register_model(architecture, PolicyModelFromConfig)


def _register_policy_config_parser(architecture, model_config):
    from torchtitan.models.common.attention import LinearAttention
    from torchtitan.rl.generator.vllm.registry import model_config_to_hf_config_dict
    from vllm.transformers_utils.config import PretrainedConfig, register_config_parser
    from vllm.transformers_utils.config_parser_base import ConfigParserBase

    config_format = "ascend_torchtitan_policy"

    @register_config_parser(config_format)
    class PolicyConfigParser(ConfigParserBase):
        def parse(
            self, model, trust_remote_code, revision=None, code_revision=None, **kwargs
        ):
            config = model_config_to_hf_config_dict(model_config)
            config["architectures"] = [architecture]
            config["layer_types"] = [
                "linear_attention"
                if isinstance(layer.attention, LinearAttention.Config)
                else "full_attention"
                for layer in model_config.layers
            ]
            return config, PretrainedConfig.from_dict(config)

    return config_format


class AscendVLLMEngine(VLLMEngine):
    @dataclass(kw_only=True, slots=True)
    class Config(GenerationEngine.Config):
        model_architecture: str
        model_wrapper: str
        """Import path for a wrapper accepting model_config and exposing get_policy_model()."""
        kv_cache_memory_bytes: int | None = None
        metadata_from_policy: bool = False
        """Describe vLLM cache geometry from the supplied TorchTitan policy."""

    def __init__(
        self,
        config: Config,
        *,
        model,
        parallelism,
        model_path,
        max_num_seqs,
        model_dtype,
        gpu_memory_limit,
        max_num_batched_tokens,
        checkpointer,
        dist_moe_runtime,
        debug,
        reset_kv_cache_on_model_state_dict_load,
        rank,
        generator_name,
        output_dir,
    ):
        dp = parallelism.data_parallel_degree
        ep = parallelism.expert_parallel_degree
        if parallelism.tensor_parallel_degree != 1 or ep != dp or not 0 <= rank < dp:
            raise ValueError("The Ascend resident engine requires TP=1 and DP=EP")
        if (
            checkpointer is not None
            or dist_moe_runtime is not None
            or debug.batch_invariant
        ):
            raise ValueError(
                "Use TorchStore initialization and the eager Ascend engine"
            )
        if not reset_kv_cache_on_model_state_dict_load:
            raise ValueError("The Ascend engine requires a KV reset at policy update")
        if current_platform.device_type != "npu":
            raise RuntimeError("The Ascend generation engine requires vLLM-Ascend")

        # The engine loop is a separate thread in the actor process. Warm up
        # its NPU context before the worker first calls the caching allocator.
        torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
        torch.empty(1, device="npu")
        self._generator_name = generator_name
        self._reset_kv_cache_on_model_state_dict_load = True
        self._session_kv_holder = None
        _register_policy_model(config.model_architecture, config.model_wrapper, model)
        config_format = "auto"
        if config.metadata_from_policy:
            config_format = _register_policy_config_parser(
                config.model_architecture, model
            )
        self._engine = LLMEngine.from_engine_args(
            EngineArgs(
                model=model_path,
                config_format=config_format,
                hf_overrides={"architectures": [config.model_architecture]},
                dtype=model_dtype,
                load_format="dummy",
                data_parallel_size=dp,
                enable_expert_parallel=ep > 1,
                distributed_executor_backend="external_launcher",
                max_model_len=model.max_context_length,
                max_num_seqs=max_num_seqs,
                max_num_batched_tokens=max_num_batched_tokens,
                gpu_memory_utilization=gpu_memory_limit,
                kv_cache_memory_bytes=config.kv_cache_memory_bytes,
                enforce_eager=True,
                skip_tokenizer_init=True,
                enable_prefix_caching=False,
                generation_config="vllm",
                logprobs_mode="processed_logprobs",
                scheduling_policy="priority",
                seed=debug.seed or 0,
            ),
            enable_multiprocessing=False,
        )
        # The in-process worker returns the live TorchTitan policy module.
        (self._model,) = self._engine.apply_model(
            lambda wrapper: wrapper.get_policy_model()
        )
        self._prefetched = _create_cpu_state_dict(
            self._model.state_dict(), pin_memory=True
        )
        self._expert_parallel = ep > 1
        model_class = type(self._model)
        logger.info(
            "%s DP rank %d runs %s.%s on NPU",
            generator_name,
            self._engine.vllm_config.parallel_config.data_parallel_rank,
            model_class.__module__,
            model_class.__qualname__,
        )

    @property
    def prefetched_model_state_dict(self) -> dict[str, torch.Tensor]:
        return self._prefetched

    def load_prefetched_model_state_dict(self) -> None:
        self._model.load_state_dict(self._prefetched, strict=True)
        if not self._engine.reset_prefix_cache(reset_running_requests=True):
            raise RuntimeError("Could not reset vLLM KV cache after the policy update")
        torch.npu.synchronize()
        if self._expert_parallel:
            # Rank zero acknowledges the update to the router. Wait until
            # every expert rank has installed the policy and reset its KV.
            dist.barrier()
        logger.info(
            "%s DP rank %d applied the prefetched TorchStore policy",
            self._generator_name,
            self._engine.vllm_config.parallel_config.data_parallel_rank,
        )
