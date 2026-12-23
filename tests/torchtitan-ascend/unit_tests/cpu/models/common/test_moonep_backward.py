# SPDX-License-Identifier: BSD-3-Clause
"""Full expert backward over CPU reference transport."""

from types import SimpleNamespace

import pytest
import torch
import torch_remat as remat

from torchtitan_ascend import setup

setup()

from torchtitan_ascend.overrides.moonep import ops
from torchtitan_ascend.overrides.moonep.experts import MoonEPTokenDispatcher


class Dispatcher:
    num_max_tokens_per_rank = 4
    dispatch = MoonEPTokenDispatcher.dispatch
    combine = MoonEPTokenDispatcher.combine

    def __init__(self, runtime, redispatch):
        self.runtime = runtime
        self.communication_options = {"recompute_dispatch": redispatch}

    def _prepare_dispatch(self, *inputs):
        return inputs


class ReferenceRuntime:
    ep_rank = 1
    num_local_experts = 2
    num_experts = 6
    communication_options = {}
    ends = torch.tensor([0, 0, 2, 4, 4, 4, 4, 4])

    def __init__(self):
        self.grads = [None, None]
        self.phase = "forward"
        self.events = {}
        self.order = []

    def record(self, event):
        assert not remat.is_recomputing(), "MoonEP communication must not replay"
        self.order.append(event)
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
                self.ends,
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

    def stage_grad(self, index, grad):
        self.record("stage_grad")
        self.grads[index] = grad

    def reduce(self, plan, dtypes):
        self.record("reduce")
        return tuple(
            value[:2].to(dtype).clone() for value, dtype in zip(self.grads, dtypes)
        )


def reference_rows_mm(x, projection, ends, *, transpose=True):
    weights = projection.full_weight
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
    runtime = ReferenceRuntime()

    def weight_grad(dy, x, ends):
        assert ends.tolist() == [2, 4, 4, 4]
        runtime.record("weight_grad")
        pieces = []
        start = 0
        for end in ends.tolist():
            pieces.append(dy[start:end].T @ x[start:end])
            start = end
        return torch.stack(pieces)

    def counted_mm(x, projection, ends, **kwargs):
        runtime.record("projection" if kwargs.get("transpose", True) else "dx")
        assert torch.equal(ends, runtime.ends)
        return reference_rows_mm(x, projection, ends, **kwargs)

    monkeypatch.setattr(ops, "rows_mm", counted_mm)
    monkeypatch.setattr(ops, "weight_grad", weight_grad)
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
            # Rank 1's homes start at row 2. Remote rows must receive no tokens.
            projections = []
            for weight in (w13.flatten(1, 2), w2):
                full = weight.new_full((8, *weight.shape[1:]), torch.nan)
                full[2:4] = weight
                projections.append(SimpleNamespace(full_weight=full))
            ids = torch.tensor([[2], [2], [3], [3]])
            counts = torch.tensor([0, 0, 2, 2, 0, 0])
            y = ops.routed_experts(
                Dispatcher(runtime, recompute_dispatch),
                activation=activation,
                projections=projections,
                x_TD=hidden,
                scores_TK=scores,
                ids_TK=ids,
                counts_E=counts,
                w13_E2FD=w13,
                w2_EDF=w2,
                region="experts",
                recompute=remat_enabled,
            )
            return y.sin() + hidden.sin() * scale1 + hidden.cos() * scale2

        y = (remat.checkpoint()(forward) if remat_enabled else forward)(x).clone()
        parameters = [dense, router, w13, w2, scale1, scale2]
        runtime.phase = "full"
        y.backward(dy)
        assert runtime.events["forward", "stage_weights"] == 1
        assert runtime.events["full", "stage_weights"] == 1
        assert runtime.events["full", "weight_grad"] == 2
        assert runtime.events["full", "reduce"] == 1
        assert runtime.events["full", "dispatch"] == (
            2 if recompute_dispatch or remat_enabled else 1
        )
        assert runtime.events.get(("full", "projection"), 0) == (
            2 if remat_enabled else 0
        )
        assert runtime.order[-4:] == ["stage_grad", "dx", "combine", "reduce"]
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


def test_migrated_gradient_is_returned_before_workspace_reuse():
    from torchtitan_ascend.overrides.moonep.runtime import MoonEPRuntime

    runtime = object.__new__(MoonEPRuntime)
    full = torch.full((8, 1), torch.nan)
    pool = SimpleNamespace(
        grad_home=full[2:4], grads=full[6:], full_grad=full, reduce_buffer=full[6:]
    )
    runtime.pools = [pool]

    def submit(method, *, plan, projection_grads):
        assert method == "reduce_projection_grads"
        ((target, incoming),) = projection_grads
        torch.testing.assert_close(incoming, torch.tensor([[2.0], [0.0]]))
        target[2:4].add_(incoming)

    runtime.call = submit
    runtime.stage_grad(0, torch.tensor([[1.0], [0.0], [2.0], [0.0]]))
    (grad,) = runtime.reduce(object(), (torch.float32,))
    runtime.stage_grad(0, torch.zeros(4, 1))
    assert full[:2].isnan().all() and full[4:6].isnan().all()
    torch.testing.assert_close(grad, torch.tensor([[3.0], [0.0]]))
