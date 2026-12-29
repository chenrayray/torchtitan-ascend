# SPDX-License-Identifier: BSD-3-Clause

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from torchtitan.observability import metrics as titan_metrics
from torchtitan.tools import utils

from torchtitan_ascend import setup


@pytest.fixture(autouse=True)
def apply_metrics_patch():
    setup()


@pytest.mark.parametrize(
    ("device_name", "peak_flops"),
    [
        ("Ascend910B1", 363.7248e12),
        ("Ascend910B2", 353.8944e12),
        ("910B2", 353.8944e12),
        ("Ascend910B2C", 353.8944e12),
        ("Ascend910B3", 294.912e12),
        ("Ascend910B4", 245.76e12),
        ("Ascend910B4-1", 245.76e12),
        ("Ascend910_93", 354e12),
    ],
)
def test_ascend_peak_flops(device_name, peak_flops):
    assert utils.get_peak_flops(device_name) == peak_flops


@pytest.mark.parametrize(
    ("device_name", "cube_core_num", "peak_flops"),
    [
        ("Ascend950PR_9599", 32, 432e12),
        ("Ascend950PR_9579", 28, 378e12),
        ("Ascend950DT", 36, 486e12),
        ("Ascend950DT_9582", 32, 432e12),
        ("Ascend950DT", 28, 378e12),
    ],
)
def test_ascend_950_peak_flops(monkeypatch, device_name, cube_core_num, peak_flops):
    monkeypatch.setattr(
        "torchtitan_ascend.patches.observability.metrics.get_cube_core_num",
        lambda: cube_core_num,
    )
    assert utils.get_peak_flops(device_name) == peak_flops


@pytest.mark.parametrize(
    ("device_name", "warning_device"),
    [
        ("Ascend910B", "Ascend910B"),
        ("Ascend910B20", "Ascend910B20"),
        ("Ascend910B4-2", "Ascend910B4-2"),
        ("Ascend950DT", "Ascend950DT with 24 Cube cores"),
    ],
)
@pytest.mark.parametrize("has_quantization", [False, True])
def test_unknown_ascend_peak_only_omits_mfu(
    monkeypatch, caplog, device_name, warning_device, has_quantization
):
    monkeypatch.setattr(
        "torchtitan_ascend.patches.observability.metrics.get_cube_core_num", lambda: 24
    )
    monitor = Mock(device_name=device_name)
    monitor.get_peak_stats.return_value = titan_metrics.DeviceMemStats(1, 1, 2, 2, 0, 0)
    metrics = titan_metrics.MetricsProcessor.Config().build(
        parallelism_context=SimpleNamespace(pp_enabled=False, non_data_parallel_size=1),
        device_memory_monitor=monitor,
        has_quantization=has_quantization,
    )
    assert metrics.gpu_peak_flops is None
    assert f"BF16 peak FLOPS unavailable for {warning_device};" in caplog.text

    metrics.ntokens_since_last_log = 16
    metrics.num_flops_per_token = 10**12
    metrics.data_loading_times = [0.0]
    metrics.step_last_log = 0
    metrics.loggers = [Mock()]
    with caplog.at_level("INFO", logger=titan_metrics.__name__):
        metrics.log_async(1, 0.0, 0.0, 0.0, num_flops=16 * 10**12)
        metrics.flush()
    assert "mfu: N/A" in caplog.text

    logged = metrics.loggers[0].log.call_args.args[0]
    assert logged["throughput(tps)"] > 0
    assert logged["tflops"] == pytest.approx(logged["throughput(tps)"])
    assert "mfu(%)" not in logged
