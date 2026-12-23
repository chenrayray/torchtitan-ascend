# SPDX-License-Identifier: BSD-3-Clause
"""Full expert backward over CPU reference transport."""

from types import SimpleNamespace

import pytest
import torch
import torch_remat as remat

from torchtitan_ascend import setup

setup()

from torchtitan_ascend.overrides.moonep import ops


class ReferenceRuntime:
    ep_rank = 0
    num_local_experts = 2
    num_experts = 4
    communication_options = {}

    def __init__(self):
        self.phase = "forward"
        self.events = {}

    def record(self, event):
        assert not remat.is_recomputing(), "MoonEP communication must not replay"
        key = (self.phase, event)
        self.events[key] = self.events.get(key, 0) + 1

    def stage_weights(self, projections):
        self.record("stage_weights")

    def call(self, method, *args, **kwargs):
        self.record(method)
        if method == "dispatch":
            if "plan" in kwargs:
                return args[0].clone(), None, None, None
            return (
                args[0].clone(),
                args[1].flatten().clone(),
                torch.tensor([2, 4, 4, 4, 4, 4]),
                object(),
            )
        if method == "combine":
            score_grad = kwargs.get("route_weights_nvs")
            return (
                kwargs["hidden_nvsh"].clone(),
                None if score_grad is None else score_grad[:, None].clone(),
                None,
            )
        raise AssertionError(method)

    def prefetch(self, plan, projections):
        self.record("prefetch")
        return iter(projections)

    def reduce(self, plan, grads, dtypes):
        self.record("reduce")
        return tuple(value[:2].to(dtype).clone() for value, dtype in zip(grads, dtypes))

    def trace(self, event):
        pass


def reference_rows_mm(x, projection, ends, *, transpose=True):
    weights, _ = projection
    pieces = []
    start = 0
    for index, end in enumerate(ends.tolist()):
        matrix = weights[index].T if transpose else weights[index]
        pieces.append(x[start:end] @ matrix)
        start = end
    return torch.cat(pieces)


def activation(x, *, offsets):
    return torch.nn.functional.silu(x[:, 0]) * x[:, 1]


@pytest.mark.parametrize("recompute_dispatch", [False, True])
def test_full_backward_matches_reference_with_and_without_remat(
    monkeypatch, recompute_dispatch
):
    monkeypatch.setattr(ops, "_plans", {})
    monkeypatch.setattr(ops, "_expert_calls", {})
    runtime = ReferenceRuntime()

    def weight_grad(dy, x, ends):
        runtime.record("weight_grad")
        pieces = []
        start = 0
        for end in ends.tolist():
            pieces.append(dy[start:end].T @ x[start:end])
            start = end
        return torch.stack(pieces)

    monkeypatch.setattr(ops, "rows_mm", reference_rows_mm)
    monkeypatch.setattr(ops, "weight_grad", weight_grad)
    monkeypatch.setattr(ops, "current_runtime", lambda: runtime)
    generator = torch.Generator().manual_seed(42)
    initial = [
        torch.randn(shape, generator=generator)
        for shape in [(4, 3), (3, 3), (1, 3), (2, 2, 4, 3), (2, 3, 4), (3,), (3,)]
    ]
    dy = torch.randn(4, 3, generator=generator)
    results = []
    for remat_enabled in [False, True]:
        runtime.events = {}
        runtime.phase = "forward"
        x, dense, router, w13, w2, scale1, scale2 = [
            torch.nn.Parameter(value.clone()) for value in initial
        ]

        def forward(x):
            hidden = remat.region(
                torch.nn.functional.linear, "hidden", recompute=False
            )(x.cos(), dense)
            remat.recompute_needs_tensor(hidden)
            scores = torch.nn.functional.linear(hidden, router).sigmoid()
            projections = (
                (torch.cat([w13.flatten(1, 2), torch.zeros(2, 8, 3)]), None),
                (torch.cat([w2, torch.zeros(2, 3, 4)]), None),
            )
            ids = torch.zeros(4, 1, dtype=torch.int64)
            counts = torch.tensor([2, 2, 0, 0])
            if recompute_dispatch:
                y = ops.recomputed_experts(
                    activation,
                    projections,
                    hidden,
                    scores,
                    ids,
                    counts,
                    w13,
                    w2,
                    "moe",
                )
            else:
                dispatched, routes, ends, plan_id = ops.dispatch_tokens(
                    hidden, scores, ids, counts, "dispatch"
                )
                weighted = ops.routed_experts(
                    activation,
                    projections,
                    dispatched,
                    routes,
                    w13,
                    w2,
                    ends,
                    plan_id,
                    "experts",
                )
                y = ops.combine_tokens(weighted, plan_id, "combine")
            return y.sin() + hidden.sin() * scale1 + hidden.cos() * scale2

        y = (remat.checkpoint()(forward) if remat_enabled else forward)(x).clone()
        parameters = [dense, router, w13, w2, scale1, scale2]
        runtime.phase = "full"
        y.backward(dy)
        assert not ops._plans
        assert runtime.events["full", "stage_weights"] == 1
        assert runtime.events["full", "reduce"] == 1
        assert runtime.events["full", "dispatch"] == (2 if recompute_dispatch else 1)
        results.append([value.grad.clone() for value in [x, *parameters]])
    for expected, actual in zip(results[0], results[1]):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    # Check the gradient of each input against ordinary PyTorch autograd.
    hidden = torch.nn.functional.linear(x.cos(), dense)
    scores = torch.nn.functional.linear(hidden, router).sigmoid()
    ids = torch.tensor([0, 0, 1, 1])
    gate = torch.einsum("ri,rkoi->rko", hidden, w13[ids])
    expected = (
        torch.einsum("ri,roi->ro", activation(gate, offsets=None), w2[ids]) * scores
    )
    ref = expected.sin() + hidden.sin() * scale1 + hidden.cos() * scale2
    torch.testing.assert_close(y, ref)
    for param, grad in zip(
        [x, *parameters], torch.autograd.grad(ref, [x, *parameters], dy), strict=True
    ):
        torch.testing.assert_close(param.grad, grad)


def test_shared_home_follows_fsdp_parameter_replacement():
    from torchtitan_ascend.overrides.moonep.runtime import MoonEPRuntime

    home = torch.empty(2, 4, 3, dtype=torch.bfloat16)
    source = SimpleNamespace(
        weight=torch.nn.Parameter(torch.ones_like(home).view(2, 2, 2, 3))
    )
    projections = (SimpleNamespace(home=home, source=source),)
    runtime = object.__new__(MoonEPRuntime)
    runtime.stage_weights(projections)
    assert (home == 1).all()
    source.weight = torch.nn.Parameter(torch.full_like(source.weight, 3))
    runtime.stage_weights(projections)
    assert (home == 3).all()
    assert not home.requires_grad
