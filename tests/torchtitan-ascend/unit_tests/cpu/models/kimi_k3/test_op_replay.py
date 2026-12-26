# SPDX-License-Identifier: BSD-3-Clause
"""Check per-invocation replay ordering separately from device swap transport."""

import pytest
import torch
import torch_remat
from torch.utils._python_dispatch import TorchDispatchMode

from torchtitan_ascend.overrides.kimi_k3.op_replay import (
    _checkpoint_with_replay,
    KimiOpReplayConfig,
)


@pytest.mark.parametrize("rate", [-0.1, 1.1, float("nan")])
def test_invalid_hbm_retention(rate):
    SwapPlanConfig = pytest.importorskip(
        "fsdp_turbo.memory.swap.swap_manager"
    ).SwapPlanConfig
    with pytest.raises(ValueError, match="keep_rate"):
        KimiOpReplayConfig(
            swap_plan=SwapPlanConfig(keep_rate=rate), op_replay_scopes=()
        )


def test_unknown_eviction_policy():
    SwapPlanConfig = pytest.importorskip(
        "fsdp_turbo.memory.swap.swap_manager"
    ).SwapPlanConfig
    with pytest.raises(ValueError, match="eviction_policy"):
        KimiOpReplayConfig(
            swap_plan=SwapPlanConfig(eviction_policy="size_first"), op_replay_scopes=()
        )


def test_replay_config_preserves_model_and_overrides():
    pytest.importorskip("fsdp_turbo")
    from torchtitan_ascend_recipes.models.kimi_k3 import (
        apply_replay_config,
        kimi_k3_7b_npu,
    )

    base = kimi_k3_7b_npu()
    model = base.model
    original_imports = list(base.override.imports)
    apply_replay_config(base, capacity_mb=1024, keep_rate=0.25, num_offload_layers=8)
    replay = base.activation_remat
    assert replay.swap_plan.eviction_policy == "size_order"
    assert replay.swap_plan.keep_rate == 0.25
    assert base.model is model
    assert base.override.imports == original_imports
    assert isinstance(replay, KimiOpReplayConfig)


def test_overlapping_microbatches_replay_their_own_matmuls():
    replay = pytest.importorskip("fsdp_turbo.memory.op_replay.op_replay")

    quantizers = []

    class Cache(dict):
        def put(self, tensor, quantizer=None):
            quantizers.append(None if quantizer is None else quantizer.name)
            key = object()
            self[key] = tensor.detach().clone()
            return key

    class CountReplayMatmuls(TorchDispatchMode):
        count = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func == torch.ops.aten.mm.default and torch_remat.is_recomputing():
                self.count += 1
            return func(*args, **(kwargs or {}))

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.projection = torch.nn.Linear(5, 5, bias=False)

        def forward(self, x, weight):
            return torch.sin(self.projection(torch.mm(x, weight)))

    block = Block()
    cache = Cache()
    scopes = [
        replay.OpReplayScopeConfig(
            apply_modules=[target],
            cache_ops=["aten.mm.default"],
            quantizer=quantizer,
            save_rng=False,
        )
        for target, quantizer in (("", None), ("projection", "fp8_blockwise"))
    ]
    make_context = replay.build_op_replay_context_fn(
        block, scopes, use_reentrant=False, op_cache=cache
    )
    wrapped = _checkpoint_with_replay(block.forward, "layers.0", make_context)
    weight = torch.randn(7, 5, requires_grad=True)
    batches = [torch.randn(n, 7, requires_grad=True) for n in (3, 4)]
    inputs = [weight, block.projection.weight, *batches]
    expected = torch.autograd.grad(sum(block(x, weight).sum() for x in batches), inputs)
    monitor = CountReplayMatmuls()
    with monitor:
        outputs = [wrapped(x, weight) for x in batches]
        assert quantizers == [None, "fp8_blockwise"] * 2
        assert len(cache) == 4
        actual = torch.autograd.grad(sum(y.sum() for y in outputs), inputs)
    assert monitor.count == 0
    assert not cache
    for reference, result in zip(expected, actual, strict=True):
        torch.testing.assert_close(result, reference)


@pytest.mark.parametrize("axis", ["tensor_parallel_degree", "context_parallel_degree"])
def test_masked_dsa_replay_requires_local_attention(axis):
    from torchtitan.config.parallelism import ParallelismConfig

    from torchtitan_ascend_recipes.models.kimi_k3 import apply_replay_config
    from torchtitan_ascend_recipes.models.kimi_k3_1 import kimi_k3_1_23B_npu

    cfg = kimi_k3_1_23B_npu()
    cfg.parallelism = ParallelismConfig(**{axis: 2})
    with pytest.raises(ValueError, match="TP=1 and CP=1"):
        apply_replay_config(cfg, capacity_mb=1024, keep_rate=0.25, num_offload_layers=8)
