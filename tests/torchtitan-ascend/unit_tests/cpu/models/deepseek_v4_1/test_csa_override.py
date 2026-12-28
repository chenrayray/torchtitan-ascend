# SPDX-License-Identifier: BSD-3-Clause
"""CPU checks for the V4.1 SparseFlashMla CSA2 override with fake CANN ops.

Kernel numerics run on NPU in ``tests/torchtitan-ascend/unit_tests/gpu/models/deepseek_v4_1/test_csa.py``;
the ``_gather_attn`` checks behind its device guard are NPU-only.
"""

from dataclasses import replace

import pytest
import torch

from torchtitan.config import derive
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.deepseek_v4.compressor import SparseIndexerLoss

from torchtitan_ascend.models.deepseek_v4_1 import build_model_config
from torchtitan_ascend.overrides.deepseek_v4_1 import csa
from torchtitan_ascend.overrides.deepseek_v4_1.indexer_loss import (
    AscendSparseIndexerLoss,
)
from torchtitan_ascend.overrides.deepseek_v4_1.ops import _sparse_flash_mla_ops as sfmla

TOKENS, HEADS, TOPK = 5, 2, 64


class _FakeOps:
    """Records the SparseFlashMla call ABI and returns shape-compatible outputs."""

    def __init__(self):
        self.calls = []
        self.forward_metadata = object()
        self.backward_metadata = object()

    def sparse_flash_mla_metadata(self, **kwargs):
        self.calls.append(("metadata", kwargs))
        return self.forward_metadata

    def sparse_flash_mla_grad_metadata(self, **kwargs):
        self.calls.append(("grad_metadata", kwargs))
        return self.backward_metadata

    def sparse_flash_mla(self, query, **kwargs):
        self.calls.append(("forward", kwargs))
        return torch.zeros_like(query), torch.zeros(1, query.size(0), query.size(1))

    def sparse_flash_mla_grad(self, query, *args, **kwargs):
        self.calls.append(("backward", kwargs))
        return (
            torch.ones_like(query),
            torch.full_like(kwargs["ori_kv"], 2.0),
            None
            if kwargs["cmp_kv"] is None
            else torch.full_like(kwargs["cmp_kv"], 3.0),
            torch.full_like(kwargs["sinks"], 4.0),
        )


@pytest.fixture
def fake_ops(monkeypatch):
    ops = _FakeOps()
    monkeypatch.setattr(sfmla, "_get_cann_ops", lambda: ops)
    return ops


def _inputs(topk=TOPK):
    query = torch.randn(TOKENS, HEADS, 512, requires_grad=True)
    kv = torch.randn(TOKENS, 512, requires_grad=True)
    cmp_kv = torch.randn(3, 512, requires_grad=True)
    indices = torch.arange(TOKENS * topk, dtype=torch.int32).reshape(TOKENS, topk) % 3
    sink = torch.randn(HEADS, requires_grad=True)
    cu, cu_cmp = torch.tensor([0, TOKENS], dtype=torch.int32), torch.tensor(
        [0, 3], dtype=torch.int32
    )
    return query, kv, cmp_kv, indices, sink, cu, cu_cmp


def _layer(compress_ratio):
    model = build_model_config(
        "deepseek_v4_1_stripped", seq_len=16, parallelism=ParallelismConfig()
    )
    return model.layers[0 if compress_ratio == 2 else 1].attention.inner_attention


class TestSparseFlashMla:
    def test_wrapper_pads_topk_and_shapes_kernel_inputs(self, fake_ops):
        query, kv, cmp_kv, indices, sink, cu, cu_cmp = _inputs()

        out, lse = sfmla._sparse_flash_mla(
            query, kv, cmp_kv, indices, sink, 0.1, 4, 64, cu, cu_cmp, False
        )

        assert out.shape == (TOKENS, HEADS, 512) and lse.shape == (TOKENS, HEADS)
        assert out.requires_grad and not lse.requires_grad
        kind, metadata = fake_ops.calls[0]
        assert kind == "metadata"
        assert (metadata["cmp_topk"], metadata["cmp_ratio"]) == (512, 4)
        assert (metadata["ori_win_left"], metadata["max_seqlen_cmp_kv"]) == (63, 3)
        assert (metadata["ori_topk"], metadata["max_seqlen_q"]) == (0, TOKENS)
        assert torch.equal(metadata["cmp_residual_kv"], torch.tensor([1]))
        _, forward = fake_ops.calls[1]
        assert forward["metadata"] is fake_ops.forward_metadata
        padded = forward["cmp_sparse_indices"]
        assert padded.shape == (TOKENS, 1, 512)
        assert torch.equal(padded[:, :, :TOPK], indices[:, None])
        assert (padded[:, :, TOPK:] == -1).all()
        assert forward["ori_kv"].shape == (TOKENS, 1, 512)
        assert forward["cmp_kv"].shape == (3, 1, 512)
        assert forward["sinks"].dtype == torch.float32
        assert forward["softmax_scale"] == 0.1 and forward["return_softmax_lse"]

    @pytest.mark.parametrize(
        "topk, pool, message",
        [
            (0, 3, "non-empty compressed pool"),
            (TOPK, 0, "non-empty compressed pool"),
            (1025, 3, "at most 1024"),
        ],
    )
    def test_wrapper_rejects_invalid_topk(self, fake_ops, topk, pool, message):
        query, kv, _, indices, sink, cu, cu_cmp = _inputs(topk)

        with pytest.raises(ValueError, match=message):
            sfmla._sparse_flash_mla(
                query,
                kv,
                torch.zeros(pool, 512),
                indices,
                sink,
                0.1,
                4,
                64,
                cu,
                cu_cmp,
                False,
            )
        assert fake_ops.calls == []

    @pytest.mark.parametrize(
        "ratio, flag, forward_residual, backward_residual",
        [(4, False, [1], [1]), (1, False, None, None), (1, True, None, [0])],
    )
    def test_backward_maps_gradients_and_residual(
        self, fake_ops, ratio, flag, forward_residual, backward_residual
    ):
        query, kv, cmp_kv, indices, sink, cu, cu_cmp = _inputs()

        out, _ = sfmla._sparse_flash_mla(
            query, kv, cmp_kv, indices, sink, 0.1, ratio, 64, cu, cu_cmp, flag
        )
        out.sum().backward()

        for tensor, value in zip((query, kv, cmp_kv, sink), (1.0, 2.0, 3.0, 4.0)):
            torch.testing.assert_close(tensor.grad, torch.full_like(tensor, value))
        assert [kind for kind, _ in fake_ops.calls] == [
            "metadata",
            "forward",
            "grad_metadata",
            "backward",
        ]
        metadata, forward, grad_metadata, backward = (
            kwargs for _, kwargs in fake_ops.calls
        )
        assert forward["metadata"] is fake_ops.forward_metadata
        assert backward["metadata"] is fake_ops.backward_metadata
        # Ratio one carries the residual flag on the backward call only.
        for kwargs, residual in (
            (metadata, forward_residual),
            (forward, forward_residual),
            (grad_metadata, forward_residual),
            (backward, backward_residual),
        ):
            native = kwargs["cmp_residual_kv"]
            if residual is None:
                assert native is None
            else:
                assert torch.equal(native, torch.tensor(residual, dtype=torch.int32))

    def test_tnd_wrapper_without_compressed_bank_backward(self, fake_ops):
        seq, heads, dim = 12, 32, 512
        query = torch.zeros(seq, heads, dim, dtype=torch.bfloat16, requires_grad=True)
        raw = torch.zeros(24, dim, dtype=torch.bfloat16, requires_grad=True)
        sink = torch.zeros(heads, dtype=torch.float32, requires_grad=True)
        cu_q = torch.tensor([0, 4, 12], dtype=torch.int32)
        cu_kv = torch.tensor([0, 8, 24], dtype=torch.int32)

        out, _ = sfmla.npu_sparse_flash_mla(
            query,
            raw,
            None,
            None,
            sink,
            cu_q,
            cu_kv,
            None,
            scale=0.1,
            ratio=1,
            window=4,
        )
        out.sum().backward()

        for tensor, value in zip((query, raw, sink), (1.0, 2.0, 4.0)):
            torch.testing.assert_close(tensor.grad, torch.full_like(tensor, value))
        forward = [kwargs for kind, kwargs in fake_ops.calls if kind == "forward"][0]
        assert forward["cmp_kv"] is None
        assert forward["cmp_sparse_indices"] is None
        assert forward["cmp_mask_mode"] == 0

    def test_tnd_wrapper_decouples_kv_and_passes_lengths(self, fake_ops):
        seq, heads, dim, topk = 12, 32, 512, 4
        query = torch.zeros(seq, heads, dim, dtype=torch.bfloat16, requires_grad=True)
        raw = torch.zeros(24, dim, dtype=torch.bfloat16, requires_grad=True)
        bank = torch.zeros(12, dim, dtype=torch.bfloat16, requires_grad=True)
        indices = torch.zeros(seq, topk, dtype=torch.int32)
        indices[0, 1:] = -1
        sink = torch.zeros(heads, dtype=torch.float32, requires_grad=True)
        cu_q = torch.tensor([0, 4, 12], dtype=torch.int32)
        cu_kv = torch.tensor([0, 8, 24], dtype=torch.int32)
        cu_cmp = torch.tensor([0, 4, 12], dtype=torch.int32)

        out, _ = sfmla.npu_sparse_flash_mla(
            query,
            raw,
            bank,
            indices,
            sink,
            cu_q,
            cu_kv,
            cu_cmp,
            scale=0.1,
            ratio=2,
            window=4,
            max_seqlen=11,
            max_seqlen_ori=17,
            max_seqlen_cmp=9,
        )
        out.sum().backward()

        assert out.shape == (seq, heads, dim)
        metadata = [kwargs for kind, kwargs in fake_ops.calls if kind == "metadata"][0]
        grad_metadata = [
            kwargs for kind, kwargs in fake_ops.calls if kind == "grad_metadata"
        ][0]
        for kwargs in (metadata, grad_metadata):
            assert kwargs["max_seqlen_q"] == 11
            assert kwargs["max_seqlen_ori_kv"] == 17
            assert kwargs["max_seqlen_cmp_kv"] == 9
        assert torch.equal(metadata["cu_seqlens_ori_kv"], cu_kv)
        expected_lengths = torch.full((seq, 1), topk, dtype=torch.int32)
        expected_lengths[0] = 1
        assert torch.equal(metadata["cmp_topk_length"], expected_lengths)
        for tensor, value in zip((query, raw, bank, sink), (1.0, 2.0, 3.0, 4.0)):
            torch.testing.assert_close(tensor.grad, torch.full_like(tensor, value))
        for kind in ("forward", "backward"):
            kwargs = [kw for k, kw in fake_ops.calls if k == kind][0]
            assert torch.equal(kwargs["cu_seqlens_ori_kv"], cu_kv)
            assert kwargs["cmp_mask_mode"] == 3


class TestAscendCSA2:
    @pytest.mark.parametrize(
        "name, ratio, expected",
        [
            ("Ascend-910B2", 1, True),
            ("Ascend-950DT", 1, False),
            ("Ascend-910B2", 2, False),
        ],
    )
    def test_backward_residual_flag_follows_device_and_ratio(
        self, monkeypatch, name, ratio, expected
    ):
        monkeypatch.setattr(csa, "get_device_name", lambda: name)

        layer = derive(
            _layer(ratio), csa.AscendCompressedSparseAttention2.Config
        ).build()

        assert layer.compress_ratio == ratio
        assert layer._backward_ratio_one_residual is expected

    def test_gather_attn_rejects_unpacked_and_cpu_inputs(self):
        layer = derive(_layer(2), csa.AscendCompressedSparseAttention2.Config).build()
        query = torch.zeros(TOKENS, HEADS, 512, dtype=torch.bfloat16)
        kv = torch.zeros(TOKENS, 512, dtype=torch.bfloat16)
        indices = torch.zeros(TOKENS, TOPK, dtype=torch.int32)
        cu = torch.tensor([0, TOKENS], dtype=torch.int32)

        with pytest.raises(ValueError, match="packed varlen metadata"):
            layer._gather_attn(query, kv, kv, indices, None, None, cu_seqlens_k=cu)
        with pytest.raises(ValueError, match="BF16 or FP16 NPU"):
            layer._gather_attn(query, kv, kv, indices, None, cu, cu_seqlens_k=cu)


class TestCSAOverride:
    def test_derives_csa_and_aux_loss_together(self):
        layer = replace(
            _layer(2),
            aux_loss=SparseIndexerLoss.Config(
                coeff=0.01,
                reduce_mesh="loss",
                softmax_scale=512**-0.5,
                num_heads=2,
                compress_ratio=2,
            ),
        )

        derived = csa.npu_csa_with_indexer_kl(layer)

        assert type(derived) is csa.AscendCompressedSparseAttention2.Config
        assert type(derived.aux_loss) is AscendSparseIndexerLoss.Config
        assert derived.sharding_config is layer.sharding_config
        # Without an aux loss only the attention config is derived.
        bare = replace(_layer(2), aux_loss=None)
        derived_bare = csa.npu_csa_with_indexer_kl(bare)
        assert type(derived_bare) is csa.AscendCompressedSparseAttention2.Config
        assert derived_bare.aux_loss is None
        assert derived_bare.sharding_config is bare.sharding_config
