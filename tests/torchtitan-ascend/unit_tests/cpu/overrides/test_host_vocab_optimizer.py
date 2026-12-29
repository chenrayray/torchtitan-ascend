# SPDX-License-Identifier: BSD-3-Clause
"""CPU contracts for Host optimizer ownership, clipping, and checkpoint state."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.device_mesh import init_device_mesh
from torchtitan.components.optim import (
    Adam,
    AdamW,
    LRSchedulersContainer,
    OptimizersContainer,
)
from torchtitan.components.optim.optim import GradientClipper
from torchtitan.components.optim.optimizer import BaseOptimizer

from torchtitan_ascend.overrides.vocab_parallel import (
    npu_host_vocab_clipper,
    npu_host_vocab_optim,
)
from torchtitan_ascend.overrides.vocab_parallel.host_vocab_optimizer import (
    _ACTIVE_ROW_GRADS,
)


@pytest.fixture
def host_model(tmp_path):
    pytest.importorskip("fsdp_turbo")
    from fsdp_turbo.distributed.vocab_parallel import (
        host_vocab_row_grads,
        vocab_parallelize_modules,
    )
    from fsdp_turbo.fsdp_turbo_config import VPPlanConfig

    dist.init_process_group(
        "gloo", init_method=(tmp_path / "rendezvous").as_uri(), rank=0, world_size=1
    )
    try:
        mesh = init_device_mesh("cpu", (1,), mesh_dim_names=("vp",))
        model = torch.nn.Module()
        model.embedding = torch.nn.Embedding(5, 3)
        model.projection = torch.nn.Linear(model.embedding.embedding_dim, 2)
        vocab_parallelize_modules(
            model, mesh, VPPlanConfig(apply_modules=["embedding"], host_by_cpu=True)
        )
        yield model, host_vocab_row_grads(model), mesh
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("separate_host_group", [False, True])
def test_optimizer_routing_preserves_dense_and_host_options(
    host_model, separate_host_group
):
    from fsdp_turbo.optimizer.cpu_sparse_optimizer import VocabSparseAdam

    model, rows, _ = host_model
    host = Adam.Config(pattern=r"^embedding\.", lr=0.0, fused=False)
    dense = AdamW.Config(
        pattern=r".*", lr=0.01, betas=(0.8, 0.97), eps=2e-7, fused=False
    )
    groups = [host, dense] if separate_host_group else [dense]
    original = OptimizersContainer.Config(optimizers=groups)
    container = npu_host_vocab_optim(original).build(model_parts=[model])
    sparse, ordinary = container.optimizers
    assert isinstance(sparse, VocabSparseAdam)
    assert isinstance(ordinary, torch.optim.AdamW)
    assert sparse.param_groups[0]["param_names"] == ["embedding.weight"]
    assert ordinary.param_groups[0]["param_names"] == [
        "projection.weight",
        "projection.bias",
    ]
    for key in ("lr", "betas", "eps"):
        assert sparse.param_groups[0][key] == getattr(groups[0], key)
        assert ordinary.param_groups[0][key] == getattr(dense, key)
    assert sparse.param_groups[0].get("weight_decay", 0) == 0
    assert ordinary.param_groups[0]["weight_decay"] == dense.weight_decay
    scheduler = LRSchedulersContainer.Config(warmup_steps=0, min_lr_factor=1.0).build(
        optimizers=container, training_steps=1
    )
    assert "lr/_HostVocabSparseAdam" in scheduler.get_metrics()
    assert original.optimizers == groups


@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("weight_decay", 0.01),
        ("lr", -0.01),
        ("betas", (1.0, 0.99)),
        ("eps", 0.0),
    ],
)
def test_invalid_host_group(host_model, option, value):
    model, rows, _ = host_model
    host = Adam.Config(pattern=r"^embedding\.", fused=False, **{option: value})
    dense = AdamW.Config(pattern=r".*", fused=False)
    config = OptimizersContainer.Config(optimizers=[host, dense])
    with pytest.raises(ValueError, match=option):
        npu_host_vocab_optim(config).build(model_parts=[model])
    assert _ACTIVE_ROW_GRADS.get(model.embedding.weight) is None


def test_host_ledger_registration_is_atomic(host_model):
    model, rows, _ = host_model
    weight = model.embedding.weight
    sparse = Adam.Config(pattern=r"^embedding\.", fused=False)
    config = npu_host_vocab_optim(OptimizersContainer.Config(optimizers=[sparse]))
    # Routing succeeds, but the parent container detects unclaimed dense weights.
    with pytest.raises(ValueError, match="Parameter mismatch"):
        config.build(model_parts=[model])
    assert _ACTIVE_ROW_GRADS.get(weight) is None
    config.optimizers.append(AdamW.Config(pattern=r".*", fused=False))
    container = config.build(model_parts=[model])
    assert _ACTIVE_ROW_GRADS.get(weight) is rows[weight]
    assert len(container.optimizers) == 2


def test_cold_checkpoint_and_sparse_moment_restore(host_model, tmp_path):
    model, rows, _ = host_model
    config = OptimizersContainer.Config(
        optimizers=[Adam.Config(pattern=r".*", fused=False)]
    )
    routed = npu_host_vocab_optim(config)
    container = routed.build(model_parts=[model])
    weight = model.embedding.weight
    initial = weight.to_local().detach().clone()
    state = container.state_dict()
    assert state["state.embedding.weight.step"] == 0
    assert torch.count_nonzero(state["state.embedding.weight.exp_avg"].to_local()) == 0
    assert torch.equal(weight.to_local(), initial)
    assert all(param.grad is None for param in model.parameters())

    rows[weight].add(torch.tensor([1]), torch.tensor([[1.0, 0.0, 2.0]]))
    container.step()
    assert not torch.equal(weight.to_local()[1], initial[1])
    assert torch.equal(weight.to_local()[0], initial[0])
    fresh = routed.build(model_parts=[model])
    fresh.load_state_dict(container.state_dict())
    checkpoint = tmp_path / "step-1"
    dcp.save({"optimizer": container}, checkpoint_id=checkpoint)
    for _ in range(2):
        dcp.load({"optimizer": fresh}, checkpoint_id=checkpoint)
        assert fresh.state_dict().keys() == container.state_dict().keys()
    restored = fresh.optimizers[0].state[weight]
    assert restored["step"] == 1
    for key in ("exp_avg", "exp_avg_sq"):
        expected = container.optimizers[0].state[weight][key].to_local()
        assert torch.count_nonzero(expected) == 2
        assert torch.equal(restored[key].to_local(), expected)


@pytest.mark.parametrize(
    "dense_value,row_value,max_norm",
    [(3.0, 4.0, 1.0), (0.0, 0.0, 1.0), (3.0, 4.0, 0.0)],
)
def test_dense_and_sparse_rows_share_one_clip_coefficient(
    host_model, dense_value, row_value, max_norm
):
    model, rows, mesh = host_model
    parameter = model.projection.bias
    parameter.grad = torch.tensor([dense_value, 0.0])
    ledger = rows[model.embedding.weight]
    ledger.add(torch.tensor([1]), torch.tensor([[row_value, 0.0, 0.0]]))
    clipper = npu_host_vocab_clipper(GradientClipper.Config()).build()
    ctx = SimpleNamespace(get_mesh=lambda _: mesh)
    with pytest.raises(ValueError, match="materialized row gradients"):
        clipper.clip_grad_norm_(
            list(model.parameters()), max_norm, parallelism_context=ctx
        )
    config = OptimizersContainer.Config(
        optimizers=[Adam.Config(pattern=r".*", fused=False)]
    )
    container = npu_host_vocab_optim(config).build(model_parts=[model])
    assert len(container.optimizers) == 2
    norm = clipper.clip_grad_norm_(
        [model.embedding.weight, parameter],
        max_norm,
        parallelism_context=ctx,
    )
    expected_norm = torch.tensor((dense_value**2 + row_value**2) ** 0.5)
    coefficient = (max_norm / (expected_norm + 1e-6)).clamp(max=1.0)
    torch.testing.assert_close(norm, expected_norm, rtol=0, atol=0)
    torch.testing.assert_close(parameter.grad[0], dense_value * coefficient)
    torch.testing.assert_close(ledger.pending().values()[0, 0], row_value * coefficient)


def test_dense_muon_and_host_sparse_adam_update_together(host_model):
    from fsdp_turbo.optimizer.cpu_sparse_optimizer import VocabSparseAdam
    from torch.distributed.tensor import DTensor, Shard
    from torchtitan.components.optim import DistMuon
    from torchtitan.config.override import apply_overrides
    from torchtitan.distributed.flex_shard import BucketConfig, ComputeLayout, Owned

    from torchtitan_ascend.config.override_utils import add_override
    from torchtitan_ascend.overrides.dist_muon import AscendDistMuon, npu_dist_muon
    from torchtitan_ascend_recipes.models.hy4_flash import hy4_flash_debugmodel
    from torchtitan_ascend_recipes.models.vocab_parallel import apply_vocab_parallel

    model, rows, _ = host_model
    mesh = init_device_mesh("cpu", (1,), mesh_dim_names=("dp_shard",))

    def as_dtensor(tensor):
        return DTensor.from_local(tensor.detach(), mesh, [Shard(0)])

    model.projection.weight = torch.nn.Parameter(as_dtensor(model.projection.weight))
    fqn = "projection.weight"
    base = hy4_flash_debugmodel()
    muon = DistMuon.Config(
        pattern=r"^projection\.weight$",
        compute_sharding_by_fqn={
            fqn: ComputeLayout(
                shardings_by_mesh_axis={"dp_shard": Owned()},
                compute_dtype=torch.bfloat16,
            )
        },
        bucket_configs=[BucketConfig(patterns=(fqn,))],
    )
    base.optim.optimizer.optimizers.insert(0, muon)
    add_override(base, npu_dist_muon)
    host = apply_vocab_parallel(
        base, vocab_parallel_size=2, vp_plan={"host_by_cpu": True}
    )
    assert base.optim.optimizer.optimizers[0] is muon
    apply_overrides(host.override, host)
    container = _build_optimizers(host, model)
    sparse, dense, bias = container.optimizers
    assert isinstance(sparse, VocabSparseAdam)
    assert isinstance(dense, AscendDistMuon)
    assert isinstance(bias, torch.optim.AdamW)
    projection = model.projection.weight
    weight = model.embedding.weight
    projection.grad = as_dtensor(torch.ones_like(projection.to_local()))
    rows[weight].add(torch.tensor([1]), torch.tensor([[1.0, 0.0, 2.0]]))
    dense_before = projection.to_local().detach().clone()
    host_before = weight.to_local().detach().clone()
    container.step()
    assert not torch.equal(projection.to_local(), dense_before)
    assert not torch.equal(weight.to_local()[1], host_before[1])
    assert torch.equal(weight.to_local()[0], host_before[0])


def _build_optimizers(host, model):
    return host.optim.build(
        model_parts=[model],
        parallelism_context=None,
        training_steps=10,
        pp_has_last_stage=True,
    ).optimizers


def test_host_vp_preserves_custom_container_and_dense_optimizer(host_model):
    from fsdp_turbo.optimizer.cpu_sparse_optimizer import VocabSparseAdam

    class CustomContainer(OptimizersContainer):
        class Config(OptimizersContainer.Config):
            __slots__ = ()

    class SGDConfig(BaseOptimizer.Config):
        __slots__ = ()

        def build(self, *, params, parallelism_context=None):
            return torch.optim.SGD(params, lr=0.25)

    model, _, _ = host_model
    dense = SGDConfig(pattern=".*")
    config = CustomContainer.Config(optimizers=[dense])
    with pytest.raises(ValueError, match="lr, betas, and eps"):
        npu_host_vocab_optim(config).build(model_parts=[model])

    config.optimizers.insert(0, Adam.Config(pattern=r"^embedding\."))
    container = npu_host_vocab_optim(config).build(model_parts=[model])
    assert isinstance(container, CustomContainer)
    sparse, ordinary = container.optimizers
    assert isinstance(sparse, VocabSparseAdam) and isinstance(ordinary, torch.optim.SGD)
    bias = model.projection.bias
    initial = bias.detach().clone()
    bias.grad = torch.ones_like(bias)
    container.step()
    torch.testing.assert_close(bias, initial - 0.25)


@pytest.mark.parametrize("packed", [False, True])
def test_host_vp_preserves_hyper_parallel_swap(host_model, packed):
    pytest.importorskip("hyper_parallel")
    from fsdp_turbo.optimizer.cpu_sparse_optimizer import VocabSparseAdam
    from hyper_parallel.core.optimizer.swap_optimizer import is_swap_optimizer

    from torchtitan.config.override import apply_overrides

    from torchtitan_ascend.config.override_utils import add_override
    from torchtitan_ascend.overrides.hyper_parallel.optim import (
        hyper_parallel_optimizers_container,
        HyperParallelOptimizersContainer,
        HyperParallelSwapOptimizerConfig,
    )

    from torchtitan_ascend_recipes.models.hy4_flash import hy4_flash_debugmodel
    from torchtitan_ascend_recipes.models.vocab_parallel import apply_vocab_parallel

    model, rows, _ = host_model
    host = apply_vocab_parallel(
        hy4_flash_debugmodel(), vocab_parallel_size=2, vp_plan={"host_by_cpu": True}
    )
    host.optim.optimizer.optimizers = [AdamW.Config(pattern=".*", lr=0.01)]
    swap = HyperParallelSwapOptimizerConfig(
        swap_times=2, min_numel=1, packed_swap=packed
    )
    add_override(host, hyper_parallel_optimizers_container, kwargs={"swap": swap})
    apply_overrides(host.override, host)
    container = _build_optimizers(host, model)
    assert isinstance(container, HyperParallelOptimizersContainer)
    sparse, dense = container.optimizers
    assert isinstance(sparse, VocabSparseAdam) and is_swap_optimizer(dense)
    assert sparse.param_groups[0]["lr"] == dense.param_groups[0]["lr"]
    assert sparse.param_groups[0]["initial_lr"] == 0.01
    assert dense.param_groups[0]["param_names"] == [
        "projection.weight",
        "projection.bias",
    ]

    weight = model.embedding.weight
    rows[weight].add(torch.tensor([1]), torch.tensor([[1.0, 0.0, 2.0]]))
    model.projection.weight.grad = torch.ones_like(model.projection.weight)
    container.step()
    state = deepcopy(container.state_dict())
    fresh = _build_optimizers(host, model)
    fresh.load_state_dict(state)
    restored = fresh.state_dict()
    for name in ("embedding.weight", "projection.weight"):
        for key in ("exp_avg", "exp_avg_sq"):
            fqn = f"state.{name}.{key}"
            torch.testing.assert_close(restored[fqn], state[fqn], rtol=0, atol=0)
