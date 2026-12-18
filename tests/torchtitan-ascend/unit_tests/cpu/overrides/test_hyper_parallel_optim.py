# SPDX-License-Identifier: BSD-3-Clause
"""HyperParallel override, distributed updates, swap, and checkpoint regressions."""

from dataclasses import replace
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import distribute_tensor, Replicate, Shard
from torch.distributed.tensor.placement_types import _StridedShard
from torch.testing import assert_close
from torchtitan.components.optim import AdamW, DistMuon, Optim, OptimizersContainer
from torchtitan.config import apply_overrides, OverrideConfig

from torchtitan_ascend.config.override_utils import add_override
from torchtitan_ascend.overrides.hyper_parallel.optim import (
    hyper_parallel_optimizers_container,
    HyperParallelAdamW,
    HyperParallelMuon,
    HyperParallelOptimizersContainer,
    HyperParallelSwapOptimizerConfig,
)


@pytest.mark.parametrize("invalid", [None, "moment_dtype", "adjust_lr_fn"])
@pytest.mark.parametrize("momentum_mode", [None, "legacy", "vanilla"])
def test_optimizer_override(invalid, momentum_mode):
    adamw = AdamW.Config(pattern="bias", lr=3e-4, betas=(0.8, 0.9))
    muon = DistMuon.Config(
        pattern="weight",
        compute_sharding_by_fqn={},
        bucket_configs=(),
        adjust_lr_fn="match_rms_adamw",
    )
    if invalid:
        setattr(adamw if invalid == "moment_dtype" else muon, invalid, "unsupported")
    config = Optim.Config(
        optimizer=OptimizersContainer.Config(optimizers=[muon, adamw])
    )
    trainer = SimpleNamespace(override=OverrideConfig())
    swap = HyperParallelSwapOptimizerConfig(swap_times=2, min_numel=1, packed_swap=True)
    kwargs = {"swap": swap}
    if momentum_mode is not None:
        kwargs["momentum_mode"] = momentum_mode
    add_override(trainer, hyper_parallel_optimizers_container, kwargs=kwargs)
    if invalid:
        with pytest.raises(ValueError, match=invalid):
            apply_overrides(trainer.override, config)
        return
    apply_overrides(trainer.override, config)
    assert isinstance(config.optimizer, HyperParallelOptimizersContainer.Config)
    actual_muon, actual_adamw = config.optimizer.optimizers
    assert isinstance(actual_muon, HyperParallelMuon.Config)
    assert isinstance(actual_adamw, HyperParallelAdamW.Config)
    assert (actual_adamw.lr, actual_adamw.betas) == (3e-4, (0.8, 0.9))
    assert actual_muon.ns_coefficients == (muon.ns_coefficients,) * muon.ns_steps
    assert actual_muon.momentum_mode == (momentum_mode or "vanilla")
    assert actual_muon.overlap_shard_comm is True
    assert actual_muon.swap is actual_adamw.swap is swap


def _round_trip(rank, rendezvous, device_type, optimizer_cls, packed):
    torch.set_num_threads(1)
    if device_type != "cpu":
        torch.accelerator.set_device_index(rank)
    dist.init_process_group(
        backend=dist.get_default_backend_for_device(device_type),
        init_method=rendezvous,
        rank=rank,
        world_size=4,
        timeout=timedelta(seconds=120),
    )
    try:
        mesh = init_device_mesh(device_type, (2, 2))
        device = torch.device(device_type, rank) if device_type != "cpu" else "cpu"
        config = optimizer_cls.Config(pattern="weight", lr=0.03, weight_decay=0.1)
        swap = None
        if packed is not None:
            swap = HyperParallelSwapOptimizerConfig(
                swap_times=2, min_numel=1, packed_swap=packed
            )
        for placement in (Shard(0), Replicate(), _StridedShard(0, split_factor=2)):
            layout = (placement, Shard(0))
            value = torch.arange(128, device=device).reshape(16, 8) / 37
            reference = nn.Parameter(value.clone())
            # Backend selection is global: build the dense reference first.
            reference_optimizer = (
                torch.optim.AdamW([reference], lr=0.03, weight_decay=0.1, fused=True)
                if optimizer_cls is HyperParallelAdamW
                else optimizer_cls(config, params=[reference])
            )

            def build(value):
                model = nn.Module()
                tensor = distribute_tensor(value.clone(), mesh, layout)
                model.weight = nn.Parameter(tensor)
                container = HyperParallelOptimizersContainer.Config(
                    optimizers=[replace(config, swap=swap)]
                ).build(model_parts=[model])
                return model.weight, container

            parameter, container = build(value)
            assert container.state_dict()["param_groups.weight.step"] == 0
            for step in range(1, 4):
                gradient = torch.sin(value + step)
                reference.grad = gradient.clone()
                parameter.grad = distribute_tensor(gradient.clone(), mesh, layout)
                reference_optimizer.step()
                container.step()
                assert_close(parameter.full_tensor(), reference, rtol=2e-3, atol=2e-3)
                checkpoint = container.state_dict()
                assert checkpoint["param_groups.weight.step"] == step
                for name, expected in reference_optimizer.state[reference].items():
                    if name == "step":
                        continue
                    saved = checkpoint[f"state.weight.{name}"]
                    assert saved.placements == layout
                    expected = distribute_tensor(
                        expected, mesh, layout, src_data_rank=None
                    ).to_local()
                    assert_close(
                        saved.to_local().cpu(), expected.cpu(), rtol=1e-6, atol=1e-8
                    )
                if step == 1:
                    parameter, container = build(parameter.full_tensor().detach())
                    container.load_state_dict(checkpoint)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("optimizer_cls", [HyperParallelAdamW, HyperParallelMuon])
@pytest.mark.parametrize("packed", [None, False, True])
@pytest.mark.parametrize(
    "device_type", ["cpu", pytest.param("accelerator", marks=pytest.mark.multi_gpu)]
)
def test_distributed_round_trip(tmp_path, optimizer_cls, packed, device_type):
    if device_type == "accelerator":
        if torch.accelerator.device_count() < 4:
            pytest.skip("requires four accelerator devices")
        device_type = torch.accelerator.current_accelerator().type
    elif not dist.is_gloo_available():
        pytest.skip("requires Gloo")
    mp.spawn(
        _round_trip,
        args=(f"file://{tmp_path / 'pg'}", device_type, optimizer_cls, packed),
        nprocs=4,
    )
