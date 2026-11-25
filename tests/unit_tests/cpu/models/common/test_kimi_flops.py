# SPDX-License-Identifier: Apache-2.0
"""CPU accounting regressions; no accelerator kernels or training are run."""

from contextlib import nullcontext
from dataclasses import replace
from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh

from torchtitan_ascend import setup

setup()

from torchtitan.components.data.types import TokenizedTrainingMicrobatch
from torchtitan.config import derive
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed import utils as dist_utils
from torchtitan.observability.metrics import DeviceMemStats, MetricsProcessor
from torchtitan.trainer import Trainer
from torchtitan.training_engine import ForwardBackwardResult, TrainingEngine
from torchtitan_recipes.tests.models.kimi_k3 import kimi_k3_debugmodel

from torchtitan_ascend.models.kimi_k3_1 import build_model_config
from torchtitan_ascend.models.kimi_k3_1.dsa import KimiDSAAttention
from torchtitan_ascend.overrides.common.metrics import BatchFlopsMetricsProcessor
from torchtitan_ascend.patches.observability import batch_flops
from torchtitan_ascend.patches.observability.kimi_flops import (
    build_kimi_flops_estimator,
    build_vision_flops_estimator,
    parameter_flops,
)
from torchtitan_ascend_recipes.models.kimi_k3 import kimi_k3_npu_adapter


@pytest.fixture(scope="module", params=["k3", "k31"])
def kimi(request):
    if request.param == "k3":
        config = kimi_k3_debugmodel().model
    else:
        config = build_model_config(
            "debugmodel",
            parallelism=ParallelismConfig(enable_sequence_parallel=False),
            seq_len=1152,
            multimodal=True,
        )
    # Only count meta parameters; the CUDA KDA constructor check is irrelevant.
    with patch("torchtitan.models.common.attention.kda.require_attn_gym"), torch.device(
        "meta"
    ):
        model = config.build()
    return config, model


def _vision_inputs(grids, *, videos=False):
    pixels_key = "pixel_values_videos" if videos else "pixel_values"
    grid_key = "grid_thw_videos" if videos else "grid_thw"
    patches = sum(t * h * w for t, h, w in grids)
    return {pixels_key: torch.empty(patches, 588), grid_key: torch.tensor(grids)}


def test_kimi_recipe_selects_batch_metrics_and_preserves_log_options():
    config = kimi_k3_debugmodel()
    config.metrics.log_freq = 3
    config.metrics.enable_tensorboard = True
    kimi_k3_npu_adapter(config)
    assert isinstance(config.metrics, BatchFlopsMetricsProcessor.Config)
    assert config.metrics.log_freq == 3
    assert config.metrics.enable_tensorboard


def test_text_counts_capacity(kimi):
    config, model = kimi
    estimate = build_kimi_flops_estimator(config, model, seq_len=1152)
    inputs = {"input": torch.zeros(32, dtype=torch.long)}
    full = estimate(inputs)
    inputs.update(
        padding_mask=torch.ones(32, dtype=torch.bool), positions=torch.zeros(32)
    )
    assert estimate(inputs) == full
    assert estimate({"input": torch.zeros(16, dtype=torch.long)}) * 2 == full


def test_multiple_images_are_independent_and_video_time_is_pooled(kimi):
    config, model = kimi
    estimate = build_vision_flops_estimator(config.vision_encoder, model.vision_encoder)
    first, second = [[1, 4, 4]], [[1, 6, 4]]
    assert estimate(_vision_inputs(first + second)) == (
        estimate(_vision_inputs(first)) + estimate(_vision_inputs(second))
    )
    assert estimate(
        {**_vision_inputs(first), **_vision_inputs(second, videos=True)}
    ) == (estimate(_vision_inputs(first + second)))
    vision = config.vision_encoder
    pair = 14 * vision.block.attn.dim * vision.num_layers
    projection = parameter_flops(model.vision_encoder.projector)
    outputs = 4 // vision.merge_kernel_size[0] * (4 // vision.merge_kernel_size[1])
    single = estimate(_vision_inputs(first))
    # Twice the frames: twice patch-linear work, 4x attention, one projector.
    expected = 2 * single + 2 * 16**2 * pair - outputs * projection
    assert estimate(_vision_inputs([[2, 4, 4]], videos=True)) == expected


def test_decoder_vision_tokens_are_not_added_twice(kimi):
    config, model = kimi
    estimate = build_kimi_flops_estimator(config, model, seq_len=1152)
    vision = build_vision_flops_estimator(config.vision_encoder, model.vision_encoder)
    inputs = {"input": torch.zeros(32, dtype=torch.long)}
    images = _vision_inputs([[1, 4, 4], [1, 6, 4]])
    assert estimate({**inputs, **images}) - estimate(inputs) == vision(images)


def test_estimator_is_captured_before_model_sharding(kimi):
    config, model = kimi
    seq_len = 1152
    nparams_and_flops = config.get_nparams_and_flops(model, seq_len)

    class BeforeShardingError(Exception):
        pass

    class Context:
        activate_spmd = staticmethod(nullcontext)

        @property
        def pp_enabled(self):
            assert engine._batch_flops_estimator(inputs) == estimate(inputs)
            raise BeforeShardingError

    engine = SimpleNamespace(
        device=torch.device("cpu"),
        model_config=config,
        parallelism_context=Context(),
        config=SimpleNamespace(
            loss=SimpleNamespace(build=lambda: None),
            metrics=BatchFlopsMetricsProcessor.Config(),
            training=SimpleNamespace(
                dtype="float32", max_context_length=seq_len, enable_cpu_offload=False
            ),
        ),
    )
    inputs = {"input": torch.zeros(32, dtype=torch.long)}
    estimate = build_kimi_flops_estimator(config, model, seq_len=seq_len)
    with (
        patch("torchtitan.models.common.attention.kda.require_attn_gym"),
        pytest.raises(BeforeShardingError),
    ):
        TrainingEngine._initialize_model(engine, hf_assets_path="")

    assert (engine.model_param_count, engine.num_flops_per_token) == nparams_and_flops
    assert engine._num_flops_since_last_log == 0
    assert batch_flops._initializing_engine.get() is None


def test_batch_metrics_require_a_kimi_model():
    from torchtitan_recipes.tests.models.llama3 import llama3_debugmodel

    config = llama3_debugmodel()
    config.metrics = BatchFlopsMetricsProcessor.Config()
    engine = SimpleNamespace(config=config, model_config=config.model)

    initialize = Mock()
    initialize_engine = batch_flops.initialize_model.__wrapped__(initialize)
    with pytest.raises(ValueError, match="require a Kimi K3 or K3.1 model"):
        initialize_engine(engine)
    initialize.assert_not_called()


def test_dsa_indexer_selection_training_and_teacher_are_separate():
    config = build_model_config(
        "debugmodel",
        parallelism=ParallelismConfig(enable_sequence_parallel=False),
        seq_len=1152,
    )
    attention = next(
        layer.attention
        for layer in config.layers
        if isinstance(layer.attention, KimiDSAAttention.Config)
    )
    no_aux = replace(
        attention, inner_attention=replace(attention.inner_attention, aux_loss=None)
    )
    indexer, inner = attention.indexer, attention.inner_attention
    length = 4096
    selected = min(length, indexer.index_topk)
    expected_aux = (
        6 * indexer.num_index_heads * indexer.index_head_dim
        + 2 * inner.n_heads * (inner.kv_lora_rank + inner.qk_rope_head_dim)
    ) * selected
    assert (
        attention.flops_per_token(length) - no_aux.flops_per_token(length)
        == expected_aux
    )


def test_upstream_train_loop_accumulates_all_microbatches_and_log_windows(
    kimi, monkeypatch
):
    config, model = kimi
    context = SimpleNamespace(
        dp_enabled=False,
        dp_cp_enabled=False,
        pp_enabled=False,
        non_data_parallel_size=1,
    )
    monitor = Mock(device_name="NVIDIA H100")
    monitor.get_peak_stats.return_value = SimpleNamespace(
        max_active_gib=1,
        max_active_pct=1,
        max_reserved_gib=2,
        max_reserved_pct=2,
        num_alloc_retries=0,
        num_ooms=0,
    )
    metrics_config = derive(
        MetricsProcessor.Config(log_freq=2), BatchFlopsMetricsProcessor.Config
    )
    metrics = metrics_config.build(
        parallelism_context=context, device_memory_monitor=monitor
    )
    metrics.logger = Mock()
    # A deliberately wrong legacy scalar must not leak into dynamic MFU.
    metrics.num_flops_per_token = 1
    estimate = build_kimi_flops_estimator(config, model, seq_len=1152)
    engine = SimpleNamespace(
        model_config=config,
        num_completed_steps=0,
        device=torch.device("cpu"),
        parallelism_context=context,
        ntokens_seen=0,
        _batch_flops_estimator=estimate,
        _num_flops_since_last_log=0,
        optim=SimpleNamespace(lr_schedulers=SimpleNamespace(get_metrics=lambda: {})),
    )
    original = Mock(return_value=ForwardBackwardResult(torch.tensor(1.0), []))
    engine.forward_backward = partial(
        batch_flops.forward_backward.__wrapped__(original), engine
    )

    def optim_step():
        engine.num_completed_steps += 1
        return torch.tensor(1.0)

    engine.optim_step = optim_step
    trainer = SimpleNamespace(
        engine=engine,
        metrics_processor=metrics,
        gradient_accumulation_steps=2,
        num_pp_microbatches=2,
    )
    monkeypatch.setattr("torchtitan.trainer.collect_aux_loss_metrics", lambda _: {})
    images = _vision_inputs([[1, 4, 4]])
    microbatch = TokenizedTrainingMicrobatch(
        input=torch.zeros(8, dtype=torch.long),
        labels=torch.zeros(8, dtype=torch.long),
        positions=torch.arange(8),
        padding_mask=torch.zeros(8, dtype=torch.bool),
        loss_token_counts=torch.tensor(8),
        routing_token_counts=torch.tensor([8]),
        model_kwargs=images,
    )

    def batches():
        while True:
            metrics.ntokens_since_last_log += 8
            metrics.data_loading_times.append(0)
            yield microbatch

    batch_flops.initialize_trainer.__wrapped__(lambda self: None)(trainer)
    iterator = batches()
    for _ in range(4):
        Trainer.train_step(trainer, iterator)
    assert original.call_count == 4
    calls = metrics.logger.log.call_args_list
    assert [call.args[1] for call in calls] == [1, 2, 4]
    for call, steps in zip(calls, (1, 1, 2), strict=True):
        logged = call.args[0]
        elapsed = logged["time_metrics/end_to_end(s)"] * steps
        expected = 4 * steps * estimate(microbatch.as_input_dict()) / elapsed
        assert logged["tflops"] == pytest.approx(expected / 1e12)
        assert logged["mfu(%)"] == pytest.approx(
            100 * expected / metrics.gpu_peak_flops
        )
    metrics.reset()
    assert engine._num_flops_since_last_log == 0


def test_dp_mean_and_cp_divisor_are_applied_once(monkeypatch):
    mesh = Mock()
    context = SimpleNamespace(
        dp_enabled=True,
        pp_enabled=False,
        get_mesh=Mock(return_value=mesh),
        non_data_parallel_size=2,
    )
    monitor = Mock(device_name="NVIDIA A100")
    monitor.get_peak_stats.return_value = DeviceMemStats(1, 1, 2, 2, 0, 0)
    metrics = BatchFlopsMetricsProcessor.Config().build(
        parallelism_context=context, device_memory_monitor=monitor
    )
    metrics.num_flops_per_token = 9999
    metrics.ntokens_since_last_log = 16
    metrics.flops_engine = SimpleNamespace(device="cpu", _num_flops_since_last_log=100)
    reduction = Mock(return_value=torch.tensor([300 / 1e12, 2.0]))
    monkeypatch.setattr(dist_utils, "dist_sum_tensor", reduction)
    metrics.logger = Mock()
    metrics.step_last_log = 0
    metrics.data_loading_times = [0.0]
    metrics.log(1, 0.0, 0.0, 0.0)
    logged = metrics.logger.log.call_args.args[0]
    elapsed = logged["time_metrics/end_to_end(s)"]
    assert logged["tflops"] == pytest.approx(150 / (elapsed * 2e12), rel=1e-7, abs=0)
    assert metrics.num_flops_per_token == 9999
    torch.testing.assert_close(
        reduction.call_args.args[0], torch.tensor([100 / 1e12, 1.0])
    )
    assert reduction.call_args.args[1] is mesh
    context.get_mesh.assert_called_once_with("dp")


def test_fake_dp_keeps_the_observed_rank_flops():
    from torch.testing._internal.distributed import fake_pg  # noqa: F401

    dist.init_process_group("fake", store=dist.HashStore(), rank=0, world_size=2)
    try:
        mesh = init_device_mesh("cpu", (2,), mesh_dim_names=("dp",))
        context = SimpleNamespace(
            dp_enabled=True,
            pp_enabled=False,
            get_mesh=lambda _: mesh,
            non_data_parallel_size=1,
        )
        monitor = Mock(device_name="NVIDIA A100")
        monitor.get_peak_stats.return_value = DeviceMemStats(1, 1, 2, 2, 0, 0)
        metrics = BatchFlopsMetricsProcessor.Config().build(
            parallelism_context=context, device_memory_monitor=monitor
        )
        metrics.flops_engine = SimpleNamespace(
            device="cpu", _num_flops_since_last_log=4e12
        )
        metrics.num_flops_per_token = 9999
        metrics.ntokens_since_last_log = 16
        metrics.logger = Mock()
        metrics.step_last_log = 0
        metrics.data_loading_times = [0.0]
        metrics.log(1, 0.0, 0.0, 0.0)
        logged = metrics.logger.log.call_args.args[0]
        assert logged["tflops"] * logged["time_metrics/end_to_end(s)"] == pytest.approx(
            4
        )
    finally:
        dist.destroy_process_group()


def test_other_models_keep_upstream_behavior():
    result = object()
    original = Mock(return_value=result)
    engine = SimpleNamespace(model_config=object())
    wrapped = batch_flops.forward_backward.__wrapped__(original)
    groups = [[object()]]
    assert wrapped(engine, microbatch_groups=groups, marker=1) is result
    original.assert_called_once_with(engine, microbatch_groups=groups, marker=1)


def test_kimi_forward_backward_preserves_original_result():
    result = ForwardBackwardResult(torch.tensor(2.0), [])
    original = Mock(return_value=result)
    engine = SimpleNamespace(
        _batch_flops_estimator=lambda inputs: 5, _num_flops_since_last_log=0
    )
    microbatch = Mock()
    wrapped = batch_flops.forward_backward.__wrapped__(original)
    assert wrapped(engine, microbatch_groups=[[microbatch]]) is result
    loss, metrics = result
    assert loss.item() == 2 and metrics == []
    assert engine._num_flops_since_last_log == 5


def test_initialization_scope_is_cleared_on_error():
    def fail(self):
        raise ValueError("initialization failed")

    engine = SimpleNamespace(
        model_config=kimi_k3_debugmodel().model,
        config=SimpleNamespace(metrics=BatchFlopsMetricsProcessor.Config()),
    )
    initialize = batch_flops.initialize_model.__wrapped__(fail)
    with pytest.raises(ValueError, match="initialization failed"):
        initialize(engine)
    assert batch_flops._initializing_engine.get() is None


@pytest.mark.parametrize(
    ("seq_len", "mm_core"),
    [(1, 25975296), (128, 3699376128), (257, 8191498752), (4096, 492847497216)],
)
def test_k3_core_matches_mindspeed_reference(seq_len, mm_core):
    # Golden values from MM blob 329835eb: 5 MLA + 12 KDA, H=4, K=V=128.
    # MM projections are removed; TorchTitan keeps its own parameter-based 6P.
    from torchtitan.models.common.flops import get_nparams_and_active_nparams

    config = kimi_k3_debugmodel().model
    with patch("torchtitan.models.common.attention.kda.require_attn_gym"), torch.device(
        "meta"
    ):
        model = config.build()
    _, active = get_nparams_and_active_nparams(
        model, modules_excluded_from_active_params=(model.vision_encoder,)
    )
    inputs = {"input": torch.zeros(seq_len, dtype=torch.long)}
    estimate = build_kimi_flops_estimator(config, model, seq_len=seq_len)
    assert estimate(inputs) - 6 * active * seq_len == mm_core


def test_vision_counts_one_qk_replay_at_actual_qkv_width(kimi):
    config, model = kimi
    encoder = model.vision_encoder
    estimate = build_vision_flops_estimator(config.vision_encoder, encoder)
    # Four independent patch inputs have the same 6P/projector work as one
    # four-times-larger image; the difference isolates attention pair work.
    small = estimate(_vision_inputs([[1, 4, 4]] * 4))
    large = estimate(_vision_inputs([[1, 8, 8]]))
    expected = (
        14 * config.vision_encoder.block.attn.dim * config.vision_encoder.num_layers
    )
    assert large - small == expected * (64**2 - 4 * 16**2)
