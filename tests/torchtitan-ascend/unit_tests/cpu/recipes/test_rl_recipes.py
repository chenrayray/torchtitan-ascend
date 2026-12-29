# SPDX-License-Identifier: BSD-3-Clause
"""CPU tests for parameterized Ascend RL recipe builders without env globals."""

import importlib.abc
import importlib.machinery
import importlib.util
import sys
from types import ModuleType

import pytest

import torchtitan_ascend
from torchtitan_ascend_recipes.rl import alphabet_sort

_OPTIONAL_RL_ROOTS = ("torchstore", "vllm", "monarch", "renderers")


class _OptionalRLStubFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Synthesize package modules for optional RL runtimes absent on CPU CI."""

    def __init__(self, missing_roots: set[str], created: list[str]) -> None:
        self._missing_roots = missing_roots
        self._created = created

    def find_spec(self, fullname: str, path=None, target=None):
        root = fullname.split(".", 1)[0]
        if root not in self._missing_roots:
            return None
        return importlib.machinery.ModuleSpec(fullname, self, is_package=True)

    def create_module(self, spec):
        mod = ModuleType(spec.name)
        mod.__path__ = []  # type: ignore[attr-defined]

        def _fake_getattr(attr: str) -> object:
            if attr.startswith("__"):
                raise AttributeError(attr)
            if spec.name == "vllm.utils" and attr == "torch_utils":
                return importlib.import_module("vllm.utils.torch_utils")
            if attr == "MultiModalFieldConfig":
                return type(
                    "MultiModalFieldConfig",
                    (),
                    {"batched": staticmethod(lambda modality: modality)},
                )
            if attr == "support_torch_compile":
                return lambda **kwargs: lambda cls: cls
            if attr == "endpoint":
                return lambda fn: fn

            class _StubObj:
                def __class_getitem__(cls, _item):
                    return cls

                def __init__(self, *_args: object, **_kwargs: object) -> None:
                    pass

                def __getattr__(self, _item: str) -> object:
                    return _StubObj()

                def __call__(self, *_args: object, **_kwargs: object) -> object:
                    return _StubObj()

            return _StubObj

        mod.__getattr__ = _fake_getattr  # type: ignore[attr-defined]
        self._created.append(spec.name)
        return mod

    def exec_module(self, module) -> None:
        return None


def test_build_ascend_rl_config_uses_explicit_arguments_without_env(monkeypatch):
    torchtitan_ascend.setup()
    for key in (
        "TITANRL_HF_ASSETS",
        "TITANRL_OUTPUT",
        "TITANRL_NPU_DEVICES",
        "TITANRL_DATASET",
        "TITANRL_PROFILE",
    ):
        monkeypatch.delenv(key, raising=False)

    missing = {
        root
        for root in _OPTIONAL_RL_ROOTS
        if root not in sys.modules and importlib.util.find_spec(root) is None
    }
    created: list[str] = []
    finder = _OptionalRLStubFinder(missing, created)
    monkeypatch.setattr(sys, "meta_path", [finder, *sys.meta_path])

    try:
        config = alphabet_sort.build_ascend_rl_config(
            (0, 1),
            ((2, 3),),
            hf_assets_path="/tmp/hf-qwen",
            dump_folder="/tmp/rl-out",
            seq_len=256,
            steps=5,
        )

        assert config.hf_assets_path == "/tmp/hf-qwen"
        assert config.dump_folder == "/tmp/rl-out"
        assert config.num_generators == 1
        assert config.async_loop.num_training_steps == 5
        assert config.trainer.training.steps == 5
        assert config.trainer.training.num_tokens_per_microbatch_per_dp_rank == 256

        seen_calls: list[tuple[int, int]] = []
        base_model = config.trainer.model

        def _fake_policy(seq_len: int, parallelism):
            seen_calls.append((seq_len, parallelism.data_parallel_shard_degree))
            return base_model

        alphabet_sort.set_rl_policy_models(config, _fake_policy, dp=2)
        assert seen_calls == [(config.trainer.model.max_context_length, 2)] * 2
        assert config.trainer.parallelism.expert_parallel_degree == 2
        assert config.generator.parallelism.expert_parallel_degree == 2
    finally:
        for mod_name in created:
            sys.modules.pop(mod_name, None)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        (
            {
                "trainer_devices": (0,),
                "generator_devices": ((1,),),
                "hf_assets_path": "/tmp/hf",
                "dump_folder": "/tmp/out",
                "seq_len": 250,
            },
            "multiple of 8",
        ),
        (
            {
                "trainer_devices": (0,),
                "generator_devices": ((1,),),
                "hf_assets_path": "",
                "dump_folder": "/tmp/out",
                "seq_len": 256,
            },
            "non-empty paths",
        ),
    ],
)
def test_build_ascend_rl_config_validates_inputs_before_runtime_imports(kwargs, match):
    with pytest.raises(ValueError, match=match):
        alphabet_sort.build_ascend_rl_config(**kwargs)


def test_cli_rl_entry_raises_value_error_when_env_is_missing(monkeypatch):
    monkeypatch.delenv("TITANRL_NPU_DEVICES", raising=False)
    with pytest.raises(ValueError, match="TITANRL_NPU_DEVICES"):
        alphabet_sort.rl_grpo_qwen3_0_6b_ascend()
