# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# TorchTitan portions retain BSD-3-Clause (see LICENSE).

"""Ascend DistMuon with per-step Newton-Schulz coefficients."""

from dataclasses import dataclass
from typing import Any, cast, Literal

from torchtitan.components.optim import DistMuon
from torchtitan.config import derive, override

_DSV41_ADJUST_LR_FN = "match_rms_adamw_dsv4"

_NSCoefficients = tuple[float, float, float]
_NSCoefficientSchedule = _NSCoefficients | tuple[_NSCoefficients, ...]


def _is_ns_coefficient_triple(coefficients: object) -> bool:
    """Match torchtitan#4920: a single shared (a, b, c) triple."""
    return (
        isinstance(coefficients, tuple)
        and len(coefficients) == 3
        and all(isinstance(value, (int, float)) for value in coefficients)
    )


def _valid_ns_schedule(coefficients: object, ns_steps: int) -> bool:
    """Match torchtitan#4920: a per-step schedule of ``ns_steps`` triples."""
    return (
        isinstance(coefficients, tuple)
        and len(coefficients) == ns_steps
        and all(_is_ns_coefficient_triple(step) for step in coefficients)
    )


def _ns_coefficients_by_step(
    coefficients: _NSCoefficientSchedule,
    ns_steps: int,
) -> tuple[_NSCoefficients, ...]:
    """Expand the coefficients into one triple per Newton-Schulz step."""
    if _is_ns_coefficient_triple(coefficients):
        return (cast(_NSCoefficients, coefficients),) * ns_steps
    return cast(tuple[_NSCoefficients, ...], coefficients)


class AscendDistMuon(DistMuon):
    """DistMuon that accepts a per-step Newton-Schulz coefficient schedule."""

    @dataclass(kw_only=True, slots=True)
    class Config(DistMuon.Config):
        ns_coefficients: _NSCoefficientSchedule = (3.4445, -4.7750, 2.0315)
        adjust_lr_fn: (
            Literal[
                "original",
                "match_rms_adamw",
                "spectral_unclamped",
                "match_rms_adamw_dsv4",
            ]
            | None
        ) = None

    def _validate_groups(self) -> None:
        scheduled = []
        renamed_adjust_lr_fns = []
        try:
            for group in cast(Any, self).param_groups:
                coefficients = group["ns_coefficients"]
                if _is_ns_coefficient_triple(coefficients):
                    pass
                elif _valid_ns_schedule(coefficients, group["ns_steps"]):
                    scheduled.append((group, coefficients))
                    group["ns_coefficients"] = coefficients[0]
                else:
                    raise ValueError(
                        "ns_coefficients must be a (a, b, c) triple or a per-step "
                        "schedule whose length matches ns_steps"
                    )
                if group["adjust_lr_fn"] == _DSV41_ADJUST_LR_FN:
                    renamed_adjust_lr_fns.append(group)
                    group["adjust_lr_fn"] = "match_rms_adamw"
            return super()._validate_groups()
        finally:
            for group, coefficients in scheduled:
                group["ns_coefficients"] = coefficients
            for group in renamed_adjust_lr_fns:
                group["adjust_lr_fn"] = _DSV41_ADJUST_LR_FN


@override(
    target=DistMuon.Config,
    exact=True,
    description="DistMuon with per-step Newton-Schulz coefficients",
)
def npu_dist_muon(cfg: DistMuon.Config) -> AscendDistMuon.Config:
    return derive(cfg, AscendDistMuon.Config)
