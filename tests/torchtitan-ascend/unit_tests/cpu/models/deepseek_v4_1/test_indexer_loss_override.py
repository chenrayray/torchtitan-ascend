# SPDX-License-Identifier: BSD-3-Clause
"""CPU checks for the V4.1 SLIG indexer loss override with fake CANN ops.

Numerics against the eager reference run on NPU in
``tests/torchtitan-ascend/unit_tests/gpu/models/deepseek_v4_1/test_indexer_overrides.py``.
"""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from torchtitan.models.deepseek_v4.compressor import SparseIndexerLoss

from torchtitan_ascend.models.deepseek_v4_1.indexer import IndexerFeatures
from torchtitan_ascend.overrides.deepseek_v4_1 import indexer_loss
from torchtitan_ascend.overrides.deepseek_v4_1.indexer_loss import (
    _native_gradient,
    AscendSparseIndexerLoss,
    derive_indexer_loss,
)

TOKENS, HEADS, WIDTH, TOPK = 6, 32, 128, 8


def _config(**overrides):
    fields = dict(
        coeff=0.01,
        reduce_mesh="loss",
        softmax_scale=512**-0.5,
        num_heads=HEADS,
        compress_ratio=2,
    )
    return AscendSparseIndexerLoss.Config(**{**fields, **overrides})


@pytest.fixture
def cann(monkeypatch):
    """A ``cann_ops_transformer`` stand-in recording the SLIG call ABI."""
    recorder = SimpleNamespace(calls=[], shapes=None)

    def grad_metadata(heads, kv_heads, dim, **kwargs):
        recorder.calls.append(
            ("metadata", dict(heads=heads, kv_heads=kv_heads, dim=dim, **kwargs))
        )
        return "metadata"

    def kl_loss_grad(query, key, weights, indices, target, **kwargs):
        recorder.calls.append(("grad", kwargs))
        recorder.shapes = tuple(t.shape for t in (query, key, weights, indices, target))
        return (
            torch.ones_like(query),
            torch.full_like(key, 2.0),
            torch.full_like(weights, 3.0),
            None,
        )

    module = ModuleType("cann_ops_transformer")
    module.ops = ModuleType("cann_ops_transformer.ops")
    module.ops.sparse_lightning_indexer_kl_loss_grad_metadata = grad_metadata
    module.ops.sparse_lightning_indexer_kl_loss_grad = kl_loss_grad
    monkeypatch.setitem(sys.modules, "cann_ops_transformer", module)
    recorder.ops = module.ops
    return recorder


class TestTeacher:
    def test_teacher_fuses_the_target_and_masks_padding(self, cann, monkeypatch):
        def l1_metadata(heads, kv_heads, dim, **kwargs):
            cann.calls.append(
                ("l1_metadata", dict(heads=heads, kv_heads=kv_heads, dim=dim, **kwargs))
            )
            return "l1_metadata"

        def l1_norm(query, key, lse, **kwargs):
            cann.calls.append(("l1_norm", kwargs))
            cann.shapes = tuple(t.shape for t in (query, key, lse))
            return torch.arange(1, TOKENS * TOPK + 1, dtype=torch.float32).reshape(
                TOKENS, 1, TOPK
            )

        monkeypatch.setattr(
            cann.ops,
            "sparse_flash_mla_softmax_l1_norm_metadata",
            l1_metadata,
            raising=False,
        )
        monkeypatch.setattr(
            cann.ops, "sparse_flash_mla_softmax_l1_norm", l1_norm, raising=False
        )
        module = _config().build()
        query = torch.randn(TOKENS, HEADS, WIDTH)
        compressed = torch.randn(3, WIDTH)
        lse = torch.randn(TOKENS, HEADS)
        indices = torch.arange(TOKENS * TOPK).reshape(TOKENS, TOPK)
        cu = torch.tensor([0, 4, TOKENS])
        padding = torch.zeros(TOKENS, dtype=torch.bool)
        padding[1] = True

        p_TK = module._local_teacher(query, compressed, indices, lse, cu)

        assert p_TK.shape == (TOKENS, TOPK) and p_TK.dtype == torch.float32
        assert p_TK[0, 0] == 1.0 and p_TK[1].any()
        (_, metadata), (_, norm) = cann.calls
        q, k, lse_shape = cann.shapes
        assert (q, k, lse_shape) == (
            (TOKENS, HEADS, WIDTH),
            (3, 1, WIDTH),
            (1, TOKENS, HEADS),
        )
        assert norm["sparse_indices"].dtype == torch.int32
        assert norm["sparse_indices"].shape == (TOKENS, 1, TOPK)
        assert (
            norm["softmax_scale"] == 512**-0.5 and norm["metadata"] == "l1_metadata"
        )
        assert (metadata["topk"], metadata["cmp_ratio"], metadata["mask_mode"]) == (
            TOPK,
            2,
            3,
        )
        assert (metadata["layout_q"], metadata["max_seqlen_k"]) == ("TND", 2)
        assert torch.equal(metadata["cmp_residual_k"], torch.tensor([0, 0]))
        with pytest.raises(ValueError, match="num_heads"):
            module._local_teacher(
                torch.randn(TOKENS, 2 * HEADS, WIDTH), compressed, indices, lse, cu
            )


class TestIndexerGradient:
    def test_native_gradient_carries_scaled_kernel_gradients(self, cann):
        idx_q = torch.randn(TOKENS, HEADS, WIDTH, requires_grad=True)
        idx_k = torch.randn(3, WIDTH, requires_grad=True)
        idx_w = torch.randn(TOKENS, HEADS, requires_grad=True)

        loss = _native_gradient(
            idx_q,
            idx_k,
            idx_w,
            torch.zeros(TOKENS, TOPK, dtype=torch.int32),
            torch.randn(TOKENS, TOPK),
            2,
        )
        loss.backward(torch.tensor(2.0))

        assert loss.shape == () and loss.dtype == torch.float32 and loss.item() == 0.0
        for tensor, value in zip((idx_q, idx_k, idx_w), (2.0, 4.0, 6.0)):
            torch.testing.assert_close(tensor.grad, torch.full_like(tensor, value))
        assert cann.shapes == (
            (1, TOKENS, HEADS, WIDTH),
            (1, 3, 1, WIDTH),
            (1, TOKENS, HEADS),
            (1, TOKENS, 1, TOPK),
            (1, TOKENS, 1, TOPK),
        )
        (_, metadata), (_, grads) = cann.calls
        assert grads["metadata"] == "metadata"
        assert (metadata["heads"], metadata["topk"], metadata["cmp_ratio"]) == (
            HEADS,
            TOPK,
            2,
        )
        assert (metadata["layout_q"], metadata["mask_mode"]) == ("BSND", 3)
        assert torch.equal(metadata["cmp_residual_k"], torch.tensor([0]))


def _features(heads=HEADS, topk=TOPK):
    """Build Top-K indices and explicit ``IndexerFeatures``."""
    idx_q = torch.randn(TOKENS, heads, WIDTH)
    idx_k = torch.randn(3, WIDTH)
    idx_w = torch.randn(TOKENS, heads)
    indices = torch.arange(TOKENS * topk, dtype=torch.int32).reshape(TOKENS, topk)
    return indices, IndexerFeatures(idx_q, idx_k, idx_w)


@pytest.fixture
def loss(monkeypatch):
    """The loss with its teacher, KL metric and injection replaced by recorders."""
    module = _config().build()
    state = {"teacher": torch.rand(TOKENS, TOPK)}

    def logged_kl(teacher, target, logits, valid):
        state.update(kl=(teacher, target, logits, valid))
        return torch.tensor(1.0)

    def inject(raw_sum, *, carrier, denominator):
        state.update(injected=(raw_sum, denominator))
        return carrier + raw_sum

    monkeypatch.setattr(module, "_local_teacher", lambda *args: state["teacher"])
    monkeypatch.setattr(module, "_logged_kl", logged_kl)
    monkeypatch.setattr(module, "inject", inject)
    return module, state


class TestAscendSparseIndexerLoss:
    def test_config_defaults_and_rejects_mass_weighting(self):
        config = SparseIndexerLoss.Config(
            coeff=0.01, reduce_mesh="loss", softmax_scale=1.0, num_heads=HEADS
        )
        derived = derive_indexer_loss(config)
        assert type(derived) is AscendSparseIndexerLoss.Config
        with pytest.raises(ValueError, match="unweighted"):
            _config(mass_weighted=True)

    def test_forward_validation(self, loss):
        module, _ = loss
        carrier = torch.zeros(1)
        empty = torch.zeros(TOKENS, 0)
        forward = lambda indices, scores, cu, features=None: module(  # noqa: E731
            None,
            None,
            indices,
            scores,
            None,
            cu,
            carrier=carrier,
            denominator=carrier,
            indexer_features=features,
        )
        assert forward(empty, empty, None) is carrier
        valid_indices, valid_features = _features()
        with pytest.raises(ValueError, match="packed document boundaries"):
            forward(valid_indices, torch.ones(TOKENS, TOPK), None, valid_features)
        with pytest.raises(ValueError, match="IndexerFeatures"):
            forward(
                torch.zeros(TOKENS, TOPK, dtype=torch.int32),
                torch.ones(TOKENS, TOPK),
                torch.tensor([0, TOKENS]),
                None,
            )
        for indices, features in (_features(heads=64), _features(topk=1025)):
            with pytest.raises(ValueError, match="32x128"):
                forward(
                    indices,
                    torch.ones(TOKENS, indices.size(-1)),
                    torch.tensor([0, TOKENS]),
                    features,
                )

    @pytest.mark.parametrize("cu, num_docs", [([0, 4, 6], 2), ([0, 5, 6], 1)])
    def test_forward_combines_kl_metric_with_per_document_gradients(
        self, monkeypatch, loss, cu, num_docs
    ):
        module, state = loss
        indices, features = _features()
        idx_q, idx_k, idx_w = features
        scores = torch.randn(TOKENS, TOPK)
        scores[1, 0] = float("nan")
        padding = torch.zeros(TOKENS, dtype=torch.bool)
        padding[5] = True
        gradients = []

        def gradient(query, key, weights, native, target, ratio):
            gradients.append((query, key, weights, native, target, ratio))
            return torch.tensor(2.0)

        tp_calls = []

        def fake_tp_reduce(tensor):
            tp_calls.append(tensor)
            return tensor

        monkeypatch.setattr(indexer_loss, "_tp_sum_reduce", fake_tp_reduce)
        monkeypatch.setattr(indexer_loss, "_native_gradient", gradient)
        carrier = torch.zeros(TOKENS, 2)
        denominator = torch.tensor(4.0)

        out = module(
            idx_q,
            idx_k,
            indices,
            scores,
            torch.zeros(HEADS, TOKENS),
            torch.tensor(cu),
            carrier=carrier,
            denominator=denominator,
            padding_mask_T=padding,
            indexer_features=features,
        )

        # cu=[0, 5, 6] leaves the second document without compressed entries.
        torch.testing.assert_close(out, carrier + 1.0 + 2.0 * num_docs)
        assert len(gradients) == num_docs
        query, key, weights, native, target, ratio = gradients[0]
        assert torch.equal(query, idx_q[: cu[1]]) and torch.equal(
            weights, idx_w[: cu[1]]
        )
        assert torch.equal(key, idx_k[:2]) and ratio == 2
        assert native.dtype == torch.int32
        teacher, sent_target, sent_scores, valid = state["kl"]
        assert len(tp_calls) == 1
        assert not tp_calls[0][5].any()
        assert not teacher[5].any()
        expected_target = teacher / torch.clamp_min(
            teacher.sum(-1, keepdim=True), torch.finfo(torch.float32).tiny
        )
        torch.testing.assert_close(target, expected_target[: cu[1]])
        torch.testing.assert_close(sent_target, expected_target)
        torch.testing.assert_close(sent_scores, scores, equal_nan=True)
        assert not valid[1, 0] and not valid[5].any()
        if num_docs == 2:
            # Padding rows keep valid selector slots; their zero target gives
            # no gradient and avoids the native kernel empty-row path.
            assert torch.equal(gradients[1][3], indices[4:6])
        raw_sum, sent_denominator = state["injected"]
        assert sent_denominator is denominator and raw_sum.grad_fn is None
        torch.testing.assert_close(raw_sum, torch.tensor(1.0 + 2.0 * num_docs))
