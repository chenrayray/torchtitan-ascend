# SPDX-License-Identifier: BSD-3-Clause
"""Check the mHC dependency boundary without loading CANN or a device."""

import sys

import pytest


def test_mhc_loads_cann_only_when_building_a_valid_module(monkeypatch):
    monkeypatch.delitem(
        sys.modules,
        "torchtitan_ascend.overrides.deepseek_v4_1.ops._mhc_ops",
        raising=False,
    )
    monkeypatch.setitem(sys.modules, "cann_ops_transformer", None)

    from torchtitan_ascend.models.deepseek_v4_1.mhc import HcPost, HcPre
    from torchtitan_ascend.overrides.deepseek_v4_1.mhc_post import ascendc_mhc_post
    from torchtitan_ascend.overrides.deepseek_v4_1.mhc_pre import ascendc_mhc_pre

    pre = ascendc_mhc_pre(HcPre.Config(dim=512))
    post = ascendc_mhc_post(HcPost.Config())
    with pytest.raises(ValueError, match="supports hc_mult=4"):
        ascendc_mhc_pre(HcPre.Config(dim=8, hc_mult=2)).build()

    for config in (pre, post):
        monkeypatch.setattr("torchtitan_ascend.device.get_device_name", lambda: "CPU")
        with pytest.raises(RuntimeError, match="requires Ascend"):
            config.build()

        monkeypatch.setattr(
            "torchtitan_ascend.device.get_device_name", lambda: "Ascend950"
        )
        with pytest.raises(ModuleNotFoundError, match="cann_ops_transformer"):
            config.build()
