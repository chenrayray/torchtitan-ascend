# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# TorchTitan portions retain BSD-3-Clause (see LICENSE).

"""Tests for per-step Newton-Schulz coefficients (override + runtime patch).

Mirrors torchtitan's test_dist_muon_ns_coefficients.py from pytorch/torchtitan#4920.
"""

import pytest
import torch

import torchtitan_ascend

torchtitan_ascend.setup()

from torchtitan.distributed.flex_shard.dist_muon import _zeropower_via_newtonschulz

from torchtitan_ascend.overrides.dist_muon import (
    _is_ns_coefficient_triple,
    _ns_coefficients_by_step,
    _valid_ns_schedule,
)


def _manual_per_step_ns(update, schedule, eps=1e-7):
    """Hand-written normalize-once + per-step coefficients reference."""
    result = update.to(dtype=torch.bfloat16, copy=True)
    if result.shape[-2] > result.shape[-1]:
        result = result.transpose(-2, -1)
        transposed = True
    else:
        transposed = False
    result.div_(result.norm(dim=(-2, -1), keepdim=True).clamp_min(eps))
    for a, b, c in schedule:
        gram = result @ result.T
        gram_update = torch.addmm(gram, gram, gram, beta=b, alpha=c)
        result = torch.addmm(result, gram_update, result, beta=a)
    return result.transpose(-2, -1) if transposed else result


@pytest.mark.filterwarnings("ignore:mkldnn_matmul failed.*")
def test_shared_triple_expands_to_repeated_schedule() -> None:
    """A shared triple expands into the same per-step sequence."""
    shared = (3.4445, -4.7750, 2.0315)
    assert _ns_coefficients_by_step(shared, ns_steps=3) == (shared,) * 3
    assert _ns_coefficients_by_step(shared, ns_steps=10) == (shared,) * 10


@pytest.mark.filterwarnings("ignore:mkldnn_matmul failed.*")
def test_triple_repeated_equals_per_step_schedule() -> None:
    """A shared triple repeated ns_steps times equals the same schedule."""
    update = torch.arange(1, 13, dtype=torch.float32).reshape(4, 3)
    shared = (3.4445, -4.7750, 2.0315)

    shared_result = _zeropower_via_newtonschulz(
        update, ns_coefficients=shared, ns_steps=3, eps=1e-7
    )
    repeated_result = _zeropower_via_newtonschulz(
        update, ns_coefficients=(shared, shared, shared), ns_steps=3, eps=1e-7
    )

    assert torch.equal(shared_result, repeated_result)
    assert torch.equal(shared_result, _manual_per_step_ns(update, (shared,) * 3))


@pytest.mark.filterwarnings("ignore:mkldnn_matmul failed.*")
def test_per_step_schedule_differs_from_shared_triple() -> None:
    """A genuinely per-step schedule changes the result."""
    update = torch.arange(1, 13, dtype=torch.float32).reshape(4, 3)
    shared = (3.4445, -4.7750, 2.0315)
    per_step = (shared, shared, (2.0, -1.5, 0.5))

    shared_result = _zeropower_via_newtonschulz(
        update, ns_coefficients=shared, ns_steps=3, eps=1e-7
    )
    per_step_result = _zeropower_via_newtonschulz(
        update, ns_coefficients=per_step, ns_steps=3, eps=1e-7
    )

    assert not torch.equal(shared_result, per_step_result)
    assert torch.equal(per_step_result, _manual_per_step_ns(update, per_step))


@pytest.mark.filterwarnings("ignore:mkldnn_matmul failed.*")
def test_patched_zeropower_transposed_and_batched() -> None:
    """Transposed 2D and batched inputs stay on the reference path."""
    torch.manual_seed(0)
    schedule = ((3.4445, -4.7750, 2.0315),) * 2 + ((2.0, -1.5, 0.5),)

    transposed = torch.randn(5, 8)
    assert torch.equal(
        _zeropower_via_newtonschulz(
            transposed, ns_coefficients=schedule, ns_steps=3, eps=1e-7
        ),
        _manual_per_step_ns(transposed, schedule),
    )

    batched = torch.randn(3, 8, 5)
    result = _zeropower_via_newtonschulz(
        batched, ns_coefficients=schedule, ns_steps=3, eps=1e-7
    )
    stacked = torch.stack([_manual_per_step_ns(batched[i], schedule) for i in range(3)])
    assert torch.equal(result, stacked)


def test_ns_coefficient_validation() -> None:
    shared = (3.4445, -4.7750, 2.0315)
    per_step = (shared, (2.0, -1.5, 0.5))

    assert _is_ns_coefficient_triple(shared)
    assert not _is_ns_coefficient_triple(per_step)

    assert _valid_ns_schedule(per_step, ns_steps=2)
    assert not _valid_ns_schedule(per_step, ns_steps=3)
    assert not _valid_ns_schedule((shared, (2.0, -1.5)), ns_steps=2)
    assert not _valid_ns_schedule(shared, ns_steps=1)
