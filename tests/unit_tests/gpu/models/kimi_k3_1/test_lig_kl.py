# SPDX-License-Identifier: Apache-2.0
"""Verify fused Kimi indexer KL on one Ascend NPU and with two TP ranks."""

from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.common.attention import VarlenAttentionMetadata

pytest.importorskip("torch_npu")
from torch.testing._internal.distributed._tensor.common_dtensor import (
    DTensorTestBase,
    with_comms,
)

pytestmark = pytest.mark.npu


def _debug_lig_config(num_heads: int):
    from torchtitan_ascend.models.kimi_k3_1 import build_model_config

    model = build_model_config(
        "debugmodel", seq_len=1152, parallelism=ParallelismConfig(), multimodal=True
    )
    attention = model.layers[3].attention.inner_attention
    # SFA/LIG require a 512-wide latent; retain the debug model's 64-wide RoPE tail.
    return replace(
        attention,
        n_heads=num_heads,
        kv_lora_rank=512,
        wkv_b=replace(
            attention.wkv_b,
            in_features=512,
            out_features=num_heads
            * (attention.qk_nope_head_dim + attention.v_head_dim),
        ),
        aux_loss=replace(attention.aux_loss, num_heads=num_heads),
    )


def _packed_indexer_inputs(tokens, empty):
    top_k, index_heads = 1024, 8
    qi = (torch.randn(tokens, index_heads, 128) * 0.1).bfloat16().requires_grad_()
    ki = (torch.randn(tokens, 128) * 0.1).bfloat16().requires_grad_()
    weights = (torch.randn(tokens, index_heads) * 0.1).requires_grad_()
    positions = torch.arange(tokens)
    documents = torch.ge(positions, 32)
    valid = torch.le(positions[None, :], positions[:, None]) & torch.eq(
        documents[None, :], documents[:, None]
    )
    padding = torch.ge(positions, tokens - 16 if empty == "partial" else tokens)
    if empty == "all":
        padding.fill_(True)
    valid &= ~padding[:, None] & ~padding[None, :]
    index_logits = torch.einsum(
        "thd,sd->ths",  # codespell:ignore ths
        qi.float(),
        ki.float(),
    )
    scores = (index_logits.relu() * weights[:, :, None]).sum(1)
    selected, indices = (
        scores.detach().masked_fill(~valid, -torch.inf).topk(min(top_k, tokens), dim=-1)
    )
    indices = indices.masked_fill(~selected.isfinite(), -1)
    indices = F.pad(indices, (0, top_k - indices.size(1)), value=-1)
    return (qi, ki, weights), scores, indices, padding


def _dense_indexer_kl(q, k, scores, indices, scale):
    selected_valid = torch.ge(indices, 0)
    logits = (
        torch.einsum("thd,sd->ths", q.float(), k.float())  # codespell:ignore ths
        * scale
    )  # codespell:ignore ths
    logits = logits.gather(2, indices.clamp_min(0)[:, None].expand(-1, q.size(1), -1))
    logits = logits.masked_fill(~selected_valid[:, None], -torch.inf)
    lse = logits.logsumexp(-1)
    safe_lse = lse.masked_fill(~lse.isfinite(), 0)
    teacher = (logits - safe_lse[:, :, None]).exp().mean(1)
    teacher = teacher / teacher.sum(-1, keepdim=True).clamp_min(
        torch.finfo(torch.float32).tiny
    )
    student = scores.gather(1, indices.clamp_min(0)).masked_fill(
        ~selected_valid, -torch.inf
    )
    student = student.masked_fill(~selected_valid.any(-1)[:, None], 0).log_softmax(-1)
    student = student.masked_fill(~selected_valid, 0)
    raw_loss = (torch.special.xlogy(teacher, teacher) - teacher * student).sum()
    return raw_loss, lse


def _npu_leaf(value):
    return value.detach().npu().requires_grad_()


@pytest.mark.parametrize(
    "heads,tokens,empty",
    [(65, 128, "none"), (96, 128, "partial"), (96, 128, "all"), (4, 1152, "partial")],
)
def test_lig_kl_loss_gradients_scaling_and_teacher_detach(heads, tokens, empty):
    from torchtitan_ascend.models.kimi_k3_1.dsa import IndexerFeatures
    from torchtitan_ascend.overrides.kimi_k3_1.lig_kl import npu_lig_kl

    if not torch.npu.is_available():
        pytest.skip("requires one visible Ascend NPU")
    torch.manual_seed(42)
    config = _debug_lig_config(heads)
    fused = npu_lig_kl(config).build().to("npu")
    q = torch.randn(tokens, heads, 576).bfloat16()
    k = torch.randn(tokens, 576).bfloat16()
    features, scores, indices, padding = _packed_indexer_inputs(tokens, empty)
    raw_loss, lse = _dense_indexer_kl(q, k, scores, indices, config.softmax_scale)
    denominator = tokens * 3
    reference = torch.autograd.grad(raw_loss * 0.01 / denominator, features)

    actual_features = IndexerFeatures(*(_npu_leaf(value) for value in features))
    teacher_q, teacher_k, teacher_lse = (_npu_leaf(value) for value in (q, k, lse))
    carrier = torch.randn(tokens, 1, device="npu", requires_grad=True)
    offsets = torch.tensor([0, 32, tokens], dtype=torch.int32, device="npu")
    actual = fused._apply_aux_loss(
        teacher_q,
        teacher_k,
        indices.int().npu(),
        None,
        teacher_lse,
        carrier=carrier,
        denominator=torch.tensor(denominator, device="npu"),
        padding_mask_T=padding.npu(),
        attention_metadata=VarlenAttentionMetadata(
            offsets, offsets, tokens - 32, tokens - 32
        ),
        indexer_features=actual_features,
    )
    torch.testing.assert_close(actual, carrier, rtol=0, atol=0)
    torch.testing.assert_close(
        fused.aux_loss.instance_acc.cpu(),
        raw_loss.detach() / denominator,
        rtol=1e-4,
        atol=1e-6,
    )
    actual.sum().backward()
    assert all(value.grad is None for value in (teacher_q, teacher_k, teacher_lse))
    torch.testing.assert_close(carrier.grad, torch.ones_like(carrier))
    for value, expected in zip(actual_features, reference):
        actual_gradient = value.grad.cpu().float()
        expected = expected.float()
        assert actual_gradient.isfinite().all()
        if empty == "all":
            assert actual_gradient.count_nonzero() == 0
        else:
            assert (actual_gradient - expected).norm() <= 0.01 * expected.norm()
            assert (
                actual_gradient - expected
            ).abs().max() <= 0.01 * expected.abs().max() + 1e-10


@pytest.mark.skipif(
    torch.npu.device_count() < 2, reason="requires two visible Ascend NPUs"
)
class TestTensorParallelLIGKL(DTensorTestBase):
    @property
    def world_size(self):
        return 2

    @with_comms(backend="hccl")
    def test_tp2_lig_kl_uses_all_teacher_heads(self):
        from torch.distributed.device_mesh import init_device_mesh
        from torchtitan.distributed.spmd_types import set_current_spmd_mesh

        from torchtitan_ascend import setup

        # Spawned ranks do not execute the parent pytest session's conftest.
        setup()
        from torchtitan_ascend.models.kimi_k3_1.dsa import IndexerFeatures
        from torchtitan_ascend.overrides.kimi_k3_1.lig_kl import npu_lig_kl

        torch.use_deterministic_algorithms(True, warn_only=False)
        torch.manual_seed(42)
        mesh = init_device_mesh("npu", (self.world_size,), mesh_dim_names=("tp",))
        tokens, heads = 128, 96
        config = _debug_lig_config(heads)
        fused = npu_lig_kl(config).build().to("npu")
        q = torch.randn(tokens, heads, 576).bfloat16()
        k = torch.randn(tokens, 576).bfloat16()
        features, scores, indices, padding = _packed_indexer_inputs(tokens, "partial")
        raw_loss, lse = _dense_indexer_kl(q, k, scores, indices, config.softmax_scale)
        denominator = tokens * 3
        reference = torch.autograd.grad(raw_loss * 0.01 / denominator, features)

        teacher_q = _npu_leaf(q.chunk(self.world_size, dim=1)[self.rank])
        teacher_lse = _npu_leaf(lse.chunk(self.world_size, dim=1)[self.rank])
        teacher_k = _npu_leaf(k)
        actual_features = IndexerFeatures(*(_npu_leaf(value) for value in features))
        carrier = torch.randn(tokens, 1, device="npu", requires_grad=True)
        offsets = torch.tensor([0, 32, tokens], dtype=torch.int32, device="npu")
        with set_current_spmd_mesh(mesh):
            actual = fused._apply_aux_loss(
                teacher_q,
                teacher_k,
                indices.int().npu(),
                None,
                teacher_lse,
                carrier=carrier,
                denominator=torch.tensor(denominator, device="npu"),
                padding_mask_T=padding.npu(),
                attention_metadata=VarlenAttentionMetadata(
                    offsets, offsets, tokens - 32, tokens - 32
                ),
                indexer_features=actual_features,
            )
        torch.testing.assert_close(actual, carrier, rtol=0, atol=0)
        torch.testing.assert_close(
            fused.aux_loss.instance_acc.cpu(),
            raw_loss.detach() / denominator,
            rtol=1e-4,
            atol=1e-6,
        )
        actual.sum().backward()
        assert all(value.grad is None for value in (teacher_q, teacher_k, teacher_lse))
        torch.testing.assert_close(carrier.grad, torch.ones_like(carrier))
        for value, expected in zip(actual_features, reference):
            grad = value.grad.float()
            torch.distributed.all_reduce(grad, group=mesh.get_group())
            grad, expected = grad.cpu(), expected.float()
            assert grad.isfinite().all()
            assert (grad - expected).norm() <= 0.01 * expected.norm()
            assert (grad - expected).abs().max() <= 0.01 * expected.abs().max() + 1e-10
