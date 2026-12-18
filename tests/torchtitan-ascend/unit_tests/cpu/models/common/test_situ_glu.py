# SPDX-License-Identifier: BSD-3-Clause
"""CPU contracts; these tests do not establish NPU accuracy."""

import importlib
import sys
from types import ModuleType

import pytest
import torch
from torch.testing import assert_close

import torchtitan_ascend.overrides.common.activation.situglu as MODULE


def situ_reference(packed, *, beta, linear_beta, **ignored):
    gate, up = packed.chunk(2, -1)
    if linear_beta:
        up = linear_beta * torch.tanh(up / linear_beta)
    return beta * torch.tanh(gate / beta) * gate.sigmoid() * up


@pytest.mark.parametrize("linear_beta", [None, 2.0, 25.0])
@pytest.mark.parametrize("noncontiguous", [False, True])
def test_situ_layout_and_backward(monkeypatch, linear_beta, noncontiguous):
    seen = []

    def fwd(packed, **kwargs):
        seen.append((packed.shape, kwargs))
        return situ_reference(packed, **kwargs)

    def bwd(dy, packed, **kwargs):
        with torch.enable_grad():
            x = packed.detach().requires_grad_()
            return torch.autograd.grad(situ_reference(x, **kwargs), x, dy)[0]

    monkeypatch.setattr(MODULE, "_operators", lambda: (fwd, bwd))
    x = torch.randn(3, 2, 11, dtype=torch.float64)
    if noncontiguous:
        x = x.transpose(0, 2).contiguous().transpose(0, 2)
    x.requires_grad_()
    ref_x = x.detach().clone().requires_grad_()
    actual = MODULE.situ_glu(x, 4.0, linear_beta)
    expected = situ_reference(
        ref_x.flatten(-2), beta=4.0, linear_beta=linear_beta or 0.0
    )
    dy = torch.randn_like(actual)
    actual.backward(dy)
    expected.backward(dy)
    assert_close(actual, expected, atol=0, rtol=0)
    assert_close(x.grad, ref_x.grad, atol=0, rtol=0)
    assert seen[0][1]["activate_left"] is True
    assert seen[0][1]["linear_beta"] == (linear_beta or 0.0)


def test_situ_rejects_wrong_layout():
    with pytest.raises(ValueError):
        MODULE.situ_glu(torch.randn(2, 3, 7), 4.0, None)
    with pytest.raises(ValueError):
        MODULE.situ_glu(torch.randn(2, 2, 7), 4.0, 0.0)


@pytest.mark.parametrize("offsets", [None, torch.tensor([0, 2, 5])])
def test_situ_accepts_packed_gate_up(monkeypatch, offsets):
    packed = torch.randn(5, 2, 7, requires_grad=True)
    calls = []

    def fused(gate_up, beta, linear_beta):
        calls.append((gate_up, beta, linear_beta))
        return gate_up[:, 0] * gate_up[:, 1]

    monkeypatch.setattr(MODULE, "situ_glu", fused)
    actual = MODULE.npu_situ_glu(
        MODULE.SiTUGLU.Config(beta=4.0, linear_beta=25.0)
    ).build()(packed, offsets=offsets)
    expected = packed[:, 0] * packed[:, 1]
    assert calls[0][0] is packed
    assert calls[0][1:] == (4.0, 25.0)
    assert_close(actual, expected, rtol=0, atol=0)
    assert_close(
        torch.autograd.grad(actual.sum(), packed)[0],
        torch.autograd.grad(expected.sum(), packed)[0],
    )


def test_fusion_composes_with_moonep_without_early_override():
    from torchtitan.config import apply_overrides

    from torchtitan_ascend.overrides.moonep.experts import MoonEPRoutedExperts
    from torchtitan_ascend_recipes.models.kimi_k3 import (
        apply_npu_fusion,
        kimi_k3_7b_moonep,
    )

    config = kimi_k3_7b_moonep()
    apply_npu_fusion(config)
    apply_overrides(config.override, config)
    experts = list(config.model.traverse(MoonEPRoutedExperts.Config))
    assert experts
    assert all(
        type(expert.activation_fn) is MODULE.AscendSiTUGLU.Config
        for _, expert, *_ in experts
    )


@pytest.fixture
def mc2_override():
    """Import the MC2 override with a stub backend; CPU hosts have no torch_npu."""
    package = importlib.import_module("torchtitan_ascend.overrides.common.moe")
    registry = importlib.import_module("torchtitan.config.override")._REGISTRY
    module = f"{package.__name__}.mc2_routed_experts"
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(sys.modules, "torch_npu", ModuleType("torch_npu"))
        for name in ("mc2_gmm", "permute", "mc2_routed_experts"):
            qualified = f"{package.__name__}.{name}"
            mp.setitem(sys.modules, qualified, None)
            del sys.modules[qualified]
            mp.setattr(package, name, None, raising=False)
        # Drop the registration made by the stubbed copy, so a later import of
        # the purged modules re-runs their decorators instead of failing.
        target = f"{module}.npu_mc2_routed_experts"
        mp.delitem(registry, target, raising=False)
        try:
            yield importlib.import_module(module)
        finally:
            registry.pop(target, None)


def test_fusion_composes_with_mc2_without_early_override(mc2_override):
    from torchtitan.config import apply_overrides

    from torchtitan_ascend.config.override_utils import add_override
    from torchtitan_ascend_recipes.models.kimi_k3 import (
        apply_npu_fusion,
        kimi_k3_debugmodel_npu,
    )

    config = kimi_k3_debugmodel_npu()
    add_override(config, mc2_override.npu_mc2_routed_experts)
    apply_npu_fusion(config)
    apply_overrides(config.override, config)
    experts = list(config.model.traverse(mc2_override.AscendMC2RoutedExperts.Config))
    assert experts
    assert all(
        type(expert.activation_fn) is MODULE.AscendSiTUGLU.Config
        for _, expert, *_ in experts
    )


def test_kimi_k31_fusion_owns_routed_projection_and_activation_configs():
    from torchtitan.config import apply_overrides
    from torchtitan.models.common.moe import RoutedExperts

    from torchtitan_ascend.overrides.common.linear.grouped_linear import (
        AscendGroupedLinear,
    )
    from torchtitan_ascend_recipes.models.kimi_k3_1 import (
        apply_npu_fusion,
        kimi_k3_1_23B_npu,
    )

    config = kimi_k3_1_23B_npu()
    apply_npu_fusion(config)
    apply_overrides(config.override, config)
    experts = list(config.model.traverse(RoutedExperts.Config))
    assert experts
    assert all(
        type(expert.activation_fn) is MODULE.AscendSiTUGLU.Config
        and type(expert.w13) is AscendGroupedLinear.Config
        and type(expert.w2) is AscendGroupedLinear.Config
        for _, expert, *_ in experts
    )
