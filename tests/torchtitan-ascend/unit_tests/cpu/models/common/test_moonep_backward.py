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

    def stage_grad(self, index, grad, *, active):
        self.record("stage_grad")
        self.grads[index] = grad

    def reduce(self, plan, dtypes):
        self.record("reduce")
        return tuple(
            value[:2].to(dtype).clone() for value, dtype in zip(self.grads, dtypes)
        )


def reference_rows_mm(x, weights, ends):
    pieces = []
    start = 0
    for index, end in enumerate(ends.tolist()):
        pieces.append(x[start:end] @ weights[index].T)
        start = end
    return torch.cat(pieces)


def activation(x, *, offsets):
    return torch.nn.functional.silu(x[:, 0]) * x[:, 1]


@pytest.mark.parametrize("recompute_dispatch", [False, True])
def test_full_backward_matches_reference_with_and_without_remat(recompute_dispatch):
    runtime = ReferenceRuntime()

    def grouped_mm(*, input_RI, weight_EOI, offsets_E):
        runtime.record("projection")
        assert offsets_E.tolist() == [2, 4]
        return reference_rows_mm(input_RI, weight_EOI, offsets_E)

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
                projections.append(
                    SimpleNamespace(
                        home=full[2:4],
                        pool=SimpleNamespace(weights=full[6:]),
                        source=SimpleNamespace(_grouped_mm=grouped_mm),
                    )
                )
            ids = torch.tensor([[2], [2], [3], [3]])
            routing_map = torch.nn.functional.one_hot(
                ids.squeeze(-1), num_classes=6
            ).bool()
            y = ops.routed_experts(
                Dispatcher(runtime, recompute_dispatch),
                activation=activation,
                projections=projections,
                x_TD=hidden,
                scores_TK=scores,
                ids_TK=ids,
                routing_map_TE=routing_map,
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
        assert runtime.events["full", "stage_grad"] == 2
        assert runtime.events["full", "reduce"] == 1
        assert runtime.events["full", "dispatch"] == (
            2 if recompute_dispatch or remat_enabled else 1
        )
        assert runtime.events.get(("full", "projection"), 0) == (
            2 if remat_enabled or recompute_dispatch else 0
        )
        assert runtime.order[-4:] == ["stage_grad", "stage_grad", "combine", "reduce"]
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
    from torchtitan_ascend.overrides.moonep.gmm import ActiveGroups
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
    # Only home 0 and migration slot 0 are live. The final end includes padding.
    groups = ActiveGroups.build(torch.tensor([2, 2, 5, 8]), 5, full.device)
    assert groups.ends.tolist() == [2, 8]
    assert groups.padded and groups.ranges == ((0, 0, 1), (1, 0, 1))
    runtime.stage_grad(0, torch.tensor([[1.0], [2.0]]), active=groups)
    (grad,) = runtime.reduce(object(), (torch.float32,))
    runtime.stage_grad(0, torch.zeros(2, 1), active=groups)
    assert full[:2].isnan().all() and full[4:6].isnan().all()
    torch.testing.assert_close(grad, torch.tensor([[3.0], [0.0]]))


@pytest.mark.parametrize(
    "checkpoint, empty", [(False, False), (True, False), (False, True)]
)
def test_active_experts_and_gradient_return(checkpoint, empty):
    from torchtitan_ascend.overrides.moonep.runtime import MoonEPRuntime

    class Runtime(ReferenceRuntime):
        stage_grad = MoonEPRuntime.stage_grad
        stage_weights = MoonEPRuntime.stage_weights

        def prefetch(self, plan, projections):
            self.record("prefetch")
            for projection in projections:
                projection.pool.weights[0].copy_(projection.home[1])
            return iter(projections)

        def reduce(self, plan, dtypes):
            self.record("reduce")
            for pool in self.pools:
                assert not pool.grads[1].count_nonzero()
                assert not pool.grad_home[1].count_nonzero()
            # Migration slot 0 belongs to the second expert.
            return tuple(pool.grad_home + pool.grads.flip(0) for pool in self.pools)

    def grouped_mm(*, input_RI, weight_EOI, offsets_E):
        assert not empty and offsets_E.tolist() == [1, 4]
        assert weight_EOI.shape[0] == 2 and torch.isfinite(weight_EOI).all()
        return reference_rows_mm(input_RI, weight_EOI, offsets_E)

    runtime = Runtime()
    runtime.ends = torch.tensor([0] * 8 if empty else [0, 0, 1, 1, 1, 1, 3, 3])
    generator = torch.Generator().manual_seed(42)
    x, scores, w13, w2 = [
        torch.nn.Parameter(torch.randn(shape, generator=generator))
        for shape in [(4, 3), (4,), (2, 2, 4, 3), (2, 3, 4)]
    ]
    projections = []
    for param in (w13, w2):
        home = torch.empty_like(param.view(2, -1, param.shape[-1]))
        pool = SimpleNamespace(
            weights=torch.full_like(home, torch.nan),
            grad_home=torch.full_like(home, torch.nan),
            grads=torch.full_like(home, torch.nan),
        )
        source = SimpleNamespace(weight=param, _grouped_mm=grouped_mm)
        projections.append(SimpleNamespace(home=home, pool=pool, source=source))
    runtime.pools = [p.pool for p in projections]

    def forward(x):
        return ops.routed_experts(
            Dispatcher(runtime, redispatch=False),
            activation=activation,
            projections=projections,
            x_TD=x.sin(),
            scores_TK=scores[:, None],
            ids_TK=torch.zeros(4, 1),
            routing_map_TE=torch.zeros(4, 6, dtype=torch.bool),
            w13_E2FD=w13,
            w2_EDF=w2,
            region="experts",
            recompute=checkpoint,
        ).cos()

    for _ in range(2):
        actual = (remat.checkpoint()(forward) if checkpoint else forward)(x)
        for projection in projections:
            projection.home.fill_(torch.nan)
            projection.pool.weights.fill_(torch.nan)
        ids = torch.tensor([0, 1, 1])
        packed = torch.einsum("ri,rkoi->rko", x[:3].sin(), w13[ids])
        output = torch.einsum("ri,roi->ro", activation(packed, offsets=None), w2[ids])
        expected = (
            torch.ones_like(x)
            if empty
            else torch.cat((output * scores[:3, None], x.new_zeros(1, 3))).cos()
        )
        torch.testing.assert_close(actual, expected)
        inputs = (x, scores, w13, w2)
        expected_grads = (
            tuple(torch.zeros_like(t) for t in inputs)
            if empty
            else torch.autograd.grad(expected.sum(), inputs)
        )
        torch.testing.assert_close(
            torch.autograd.grad(actual.sum(), inputs), expected_grads
        )
        with torch.no_grad():
            w13[1].add_(0.25)
            w2[1].mul_(0.75)
    assert runtime.events["forward", "prefetch"] == (4 if checkpoint else 2)
    assert runtime.events["forward", "reduce"] == 2
