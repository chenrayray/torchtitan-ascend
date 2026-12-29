# SPDX-License-Identifier: BSD-3-Clause
"""Qwen4 synchronous GRPO contracts without accelerator execution."""

import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from torchtitan_ascend.experiments.rl.qwen4.consistent import _Route, tp4_sum
from torchtitan_ascend.experiments.rl.qwen4.consistent_qsa import ordered_groups


@pytest.mark.parametrize(
    "mode,allow_hf32,expected",
    [
        (None, False, "KEEP_DTYPE"),
        ("USE_FP32_ADD", False, "USE_FP32_ADD"),
        (None, True, None),
    ],
)
def test_qwen4_worker_matches_rollout_matmul_default(
    monkeypatch, mode, allow_hf32, expected
):
    from torchtitan_ascend.experiments.rl.actors import bootstrap

    matmul = SimpleNamespace(cube_math_type=mode, allow_hf32=allow_hf32)
    levels = []
    npu = SimpleNamespace(
        matmul=matmul,
        CubeMathType=SimpleNamespace(KEEP_DTYPE="KEEP_DTYPE"),
        set_deterministic_level=levels.append,
    )
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu=npu))
    monkeypatch.setattr(bootstrap, "setup_npu", lambda: None)
    monkeypatch.setattr(torch, "use_deterministic_algorithms", lambda enabled: None)
    monkeypatch.setattr(torch.utils, "deterministic", SimpleNamespace())
    bootstrap.setup_qwen4_worker()
    assert levels == [3]
    assert matmul.cube_math_type == expected
    assert matmul.allow_hf32 == allow_hf32


def test_exact_scores_and_gradient(monkeypatch):
    from torchtitan.rl.trainer.losses import dapo, GRPOLoss

    from torchtitan_ascend.experiments.rl.trainer.losses import grpo

    npu = SimpleNamespace(_get_deterministic_level=lambda: 3)
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu=npu))
    original = dapo.compute_logprobs

    def score(x, ids):
        assert dapo.compute_logprobs is original
        return x.log_softmax(-1).gather(1, ids)

    monkeypatch.setattr(grpo, "_token_logprobs", score)
    fn = grpo.AscendExactGRPO.Config(global_vocab_size=2).build()
    reference = GRPOLoss.Config(global_vocab_size=2).build()
    logits = torch.tensor(
        [[1.0, 0.0], [2.0, 1.0], [0.0, 1.0], [0.0, 0.0]], requires_grad=True
    )
    labels = torch.tensor([0, 1, 0, -100])
    temperature = torch.tensor([0.5, 1.0, 2.0, 1.0])
    target = score(
        logits.detach() / temperature[:, None], labels.clamp_min(0)[:, None]
    ).flatten()
    target[-1] = torch.nan
    inputs = dict(
        temperature=temperature,
        loss_mask=torch.tensor([True, True, True, False]),
        advantages=torch.tensor([1.0, 0.0, -0.5, 0.0]),
    )
    counts = torch.tensor([6.0])

    def evaluate(scores):
        return fn(logits, labels, counts, generator_logprobs=scores, **inputs)

    expected, expected_metrics = reference(
        logits, labels, counts, generator_logprobs=target, **inputs
    )
    loss, metrics = evaluate(target)
    torch.testing.assert_close(loss, expected, rtol=0, atol=0)
    assert metrics.pop("bit_wise/checked_tokens/frac") == 0.5
    torch.testing.assert_close(metrics, expected_metrics, rtol=0, atol=0)
    torch.testing.assert_close(
        torch.autograd.grad(loss, logits), torch.autograd.grad(expected, logits)
    )
    # Zero advantage must not exclude a token from the exact check.
    for mismatch in (
        torch.nextafter(target[1], torch.tensor(0.0)),
        torch.nan,
        -torch.inf,
    ):
        bad = target.clone()
        bad[1] = mismatch
        with pytest.raises(RuntimeError, match="Exact policy check failed"):
            evaluate(bad)


def test_signed_zero_is_a_mismatch():
    from torchtitan_ascend.experiments.rl.trainer.losses.grpo import (
        check_exact_logprobs,
    )

    with pytest.raises(RuntimeError, match="Exact policy check failed"):
        check_exact_logprobs(
            torch.zeros(1),
            -torch.zeros(1),
            torch.ones(1, dtype=torch.bool),
            torch.zeros(1),
        )


def test_router_preserves_fp32_weight_gradient():
    x = torch.ones(1, 2, dtype=torch.bfloat16)
    w = torch.eye(2, dtype=torch.bfloat16)
    ids = torch.tensor([[0, 1]])
    p = torch.tensor([[0.5, 0.5]])
    ctx = SimpleNamespace(saved_tensors=(x, w, ids, p))
    grad = torch.tensor([[1.0, 0.0]], dtype=torch.bfloat16)
    # The auxiliary contribution is lost if the weight gradient rounds to BF16.
    aux_grad = torch.tensor([[2**-12, 0.0]])
    dx, dw, _ = _Route.backward(ctx, grad, None, aux_grad)
    expected = torch.tensor([[0.25 + 2**-12, -0.25]])
    torch.testing.assert_close(dw, expected.T @ x.float(), rtol=0, atol=0)
    torch.testing.assert_close(dx, expected.bfloat16(), rtol=0, atol=0)


def test_partial_projection_rounding():
    parts = torch.tensor([256, 1, -256, 1], dtype=torch.bfloat16)
    assert tp4_sum(parts).item() == 2
    assert ((parts[0] + parts[1]) + (parts[2] + parts[3])).item() != 2


def test_recurrent_prefill_slots():
    from torchtitan_ascend.experiments.rl.generator.vllm.qwen4_kernels import (
        _RecurrentPrefill,
    )

    def recurrent(q, k, v, states, **kwargs):
        assert kwargs["actual_seq_lengths"].tolist() == [0, 2, 3]
        assert kwargs["ssm_state_indices"].tolist() == [1, 1, 2, 2, 2]
        assert states.tolist() == [0, 7, 8]
        states.add_(1)
        return q

    operator = _RecurrentPrefill
    q = torch.arange(5).view(1, 5, 1)
    gates, beta = operator.fused_gdn_gating(None, q[0], q[0], torch.zeros(1))
    with patch.dict(
        "sys.modules",
        {"fla_npu.ops.ascendc": SimpleNamespace(recurrent_gated_delta_rule=recurrent)},
    ):
        out, states = operator.fla_gdn_prefill(
            q=q,
            k=q,
            v=q,
            g=gates,
            beta=beta,
            initial_state=torch.tensor([7, 8]),
            scale=1.0,
            prebuilt_meta=SimpleNamespace(cu_seqlens_host=(0, 2, 5)),
            fused_fwd=None,
        )
    torch.testing.assert_close(out, q)
    assert states.tolist() == [8, 9]


def test_temporal_order_preserves_tail_and_invalid_groups():
    groups = torch.arange(511, -1, -1, dtype=torch.int32).repeat(2, 1)
    groups[1, :510] = -1
    tail = torch.tensor([[2048, 2049, 2050], [8, -1, -1]], dtype=torch.int32)
    ordered = ordered_groups(torch.cat((groups, tail), dim=1))
    torch.testing.assert_close(ordered[:, -3:], tail)
    torch.testing.assert_close(ordered[:, :-3], groups.flip(1))


def test_actor_fixed_qsa_covers_dense_sparse_and_padding(monkeypatch):
    from torchtitan_ascend.experiments.rl.qwen4.consistent_qsa import _FixedQSA

    def capture(q, k, v, groups, table, requests, positions, lengths, active, out):
        assert active.tolist() == list(range(2054))
        assert groups[0, :512].eq(-1).all()
        assert groups[0, 512:].tolist() == [0, -1, -1]
        assert groups[2046, 512:].tolist() == [2044, 2045, 2046]
        assert groups[2047, :512].tolist() == list(range(512))
        assert groups[2047, 512:].tolist() == [-1, -1, -1]
        assert groups[2053, :512].tolist() == list(range(1, 513))
        assert groups[2053, 512:].tolist() == [2052, 2053, -1]
        # Two adjacent TP shards share each KV head.
        return out.fill_(k[0, 0, 0, 0].item())

    monkeypatch.setitem(
        sys.modules,
        "torchtitan_ascend.experiments.rl.qwen4.sparse",
        SimpleNamespace(fixed_sparse_rows=capture),
    )
    pos = torch.arange(2176)
    cols = torch.arange(512)
    ids = torch.where(cols < (pos[:, None] + 1) // 4, cols, -1)
    ids[2051:] = cols.flip(0) + 1
    q = torch.zeros(2176, 16, 1)
    k = torch.tensor([1.0, 2.0]).view(1, 2, 1).expand(2176, 2, 256)
    result = _FixedQSA.apply(q, k, k, ids, pos >= 2054)
    assert result[:2054, :8].eq(1).all()
    assert result[:2054, 8:].eq(2).all()
    assert result[2054:].eq(0).all()


def test_setup_keeps_rl_patches_private():
    # Test a fresh interpreter regardless of which tests ran first.
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
import torchtitan_ascend
from torchtitan_ascend.experiments.rl.actors.bootstrap import setup_qwen4_worker
assert "torchtitan.rl.actors.monarch.system" not in sys.modules
torchtitan_ascend.setup()
from torchtitan_ascend_recipes.models.qwen3_8_flash_next import qwen38_flash_next_debugmodel_npu
from torchtitan_ascend_recipes.models.qwen4 import qwen4_35b_a3b
from torchtitan_ascend.models.qwen3_8_flash_next.model import Qwen38FlashNextBlock
from torchtitan.models.qwen3_8_flash_next.model import Qwen38FlashNextBlock as UpstreamBlock
for recipe, block in ((qwen38_flash_next_debugmodel_npu, UpstreamBlock), (qwen4_35b_a3b, Qwen38FlashNextBlock)):
    layers = recipe().model.layers
    assert any(layer.ple is not None for layer in layers)
    assert all(type(layer) is block.Config for layer in layers)
assert "torchtitan_ascend.experiments.rl.trainer.losses.grpo" not in sys.modules
assert "torchtitan_ascend.experiments.rl.qwen4" not in sys.modules
assert "torchtitan_ascend.patches.rl._qwen4" not in sys.modules
from torchtitan_ascend.patches import registry
from torchtitan_ascend.patches.rl import _qwen4
assert not any(target.startswith("vllm_ascend.") for target in registry._REGISTRY)
""",
        ],
        check=True,
    )


def test_dispatcher_proxy_workaround_is_temporary():
    from torchtitan_ascend._setup import qwen4_dispatcher_context

    dispatcher = SimpleNamespace()
    with pytest.raises(RuntimeError, match="init failed"), qwen4_dispatcher_context(
        dispatcher
    ):
        assert dispatcher.vars(SimpleNamespace(value=1)) == {"value": 1}
        raise RuntimeError("init failed")
    assert not hasattr(dispatcher, "vars")


def test_rollout_installs_kernels_once_per_worker(monkeypatch):
    from torchtitan_ascend.experiments.rl.generator.vllm import qwen4_kernels
    from torchtitan_ascend.patches import registry

    gdn = SimpleNamespace(
        DeviceOperator=object,
        _supports_fused_recurrent_gdn=lambda: False,
        _get_fla_gdn_prefill_op=object,
    )

    def mix(layer, x):
        assert len(x) <= 128
        return x, x + 1, None

    residual = SimpleNamespace(mix=mix)
    builder = SimpleNamespace(build=object)
    attention = SimpleNamespace(_project_qkv_gate=object)
    qsa = SimpleNamespace(
        AscendQSAMetadataBuilder=builder,
        AscendQwen4ExpQSAAttention=attention,
        qsa_gbsa_attention=object,
    )
    sparse = SimpleNamespace(qsa_gbsa_attention=lambda: None)
    modules = {
        "vllm_ascend.attention": SimpleNamespace(gdn=gdn),
        "vllm_ascend.attention.gdn": gdn,
        "vllm_ascend.models.qwen4_exp.qsa": qsa,
        "vllm_ascend.models.qwen4_exp.hc_fused": SimpleNamespace(
            AscendTextGatedResidual=residual
        ),
        "torchtitan_ascend.experiments.rl.qwen4.sparse": sparse,
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)

    def kernels():
        return (
            gdn.DeviceOperator,
            residual.mix,
            builder.build,
            attention._project_qkv_gate,
            qsa.qsa_gbsa_attention,
        )

    monkeypatch.setattr(registry, "_REGISTRY", registry._REGISTRY.copy())
    registered = set(registry._REGISTRY)
    original = kernels()
    with pytest.raises(RuntimeError, match="fused recurrent GDN"):
        qwen4_kernels.apply_rollout_kernels()
    assert kernels() == original
    assert set(registry._REGISTRY) == registered
    gdn._supports_fused_recurrent_gdn = lambda: True
    qwen4_kernels.apply_rollout_kernels()
    installed = kernels()
    assert all(a is not b for a, b in zip(original, installed, strict=True))
    assert gdn.DeviceOperator is qwen4_kernels._RecurrentPrefill
    assert attention._project_qkv_gate is qwen4_kernels._project_qkv_gate
    assert qsa.qsa_gbsa_attention is sparse.qsa_gbsa_attention
    qwen4_kernels.apply_rollout_kernels()
    assert kernels() == installed
    x = torch.arange(129)
    _, mixed, gate = residual.mix(SimpleNamespace(use_combine=False), x)
    torch.testing.assert_close(mixed, x + 1)
    assert gate is None


def test_fused_ple_preserves_rounded_residual(monkeypatch):
    from torchtitan_ascend.experiments.rl.qwen4.consistent_ple import AscendSamplerBlock
    from torchtitan_ascend.models.qwen3_8_flash_next import model

    monkeypatch.setattr(model, "maybe_gather_tp_input", lambda layer, x: x)
    monkeypatch.setattr(model, "replicate_to_residual", lambda x: x)
    hidden = torch.tensor([[512.0]], dtype=torch.bfloat16)
    result = torch.tensor([[1.0]], dtype=torch.bfloat16)

    def ple(x, *, input_ids_T):
        assert x is hidden
        return result

    ids = torch.zeros(1, dtype=torch.long)
    ordinary = model.Qwen38FlashNextBlock._apply_ple(ple, hidden, input_ids_T=ids)
    assert torch.equal(ordinary, hidden + result)
    assert AscendSamplerBlock._apply_ple(ple, hidden, input_ids_T=ids) is result
