# SPDX-License-Identifier: BSD-3-Clause
"""CPU checks for cross-document QLI/QSLI selection and SLIG loss paths."""

import torch

from torchtitan_ascend.models.deepseek_v4_1.cp_plan import (
    DeepSeekV41CPMetadata,
    DocumentSegment,
)
from torchtitan_ascend.models.deepseek_v4_1.indexer import (
    FULL,
    IndexerFeatures,
    REINDEX,
    Selector,
)
from torchtitan_ascend.overrides.deepseek_v4_1 import (
    indexer as indexer_override,
    indexer_loss,
)

T_LEN, H, D, K = 12, 32, 128, 4


def _meta_mid_doc() -> DeepSeekV41CPMetadata:
    """Rank 1 of 2: doc 0 rows 12..15 (q_lo > 0) and doc 1 rows 0..7."""
    return DeepSeekV41CPMetadata(
        cu_seq_q=torch.tensor([0, 16, 24], dtype=torch.int32),
        boundaries=(0, 16, 24),
        cut_points=(0, 12, 24),
        rank=1,
        size=2,
        segments=(DocumentSegment(0, 12, 16), DocumentSegment(1, 0, 8)),
    )


def test_cp_candidate_round_trip(monkeypatch):
    calls = []

    def select(q, k, w, **kwargs):
        assert "query_start" not in kwargs
        lengths = kwargs["lengths"]
        calls.append(
            (
                len(q),
                len(k),
                lengths.cu_q.tolist(),
                kwargs["candidate_mask"],
                lengths,
            )
        )
        indices = torch.zeros(len(q), kwargs["topk"], dtype=torch.int32)
        block = torch.full((len(q), 1, 1), len(k) // 8 - 1, dtype=torch.int32)
        return indices, block, torch.ones(len(q), 1, dtype=torch.int32)

    monkeypatch.setattr(indexer_override, "_quant_select", select)
    q, w = torch.randn(12, H, D), torch.randn(12, H)
    banks = {0: torch.randn(16, D), 1: torch.randn(8, D)}
    meta = _meta_mid_doc()
    pool = None
    for mode in (FULL, REINDEX):
        cfg = Selector.Config(
            mode=mode,
            compress_ratio=1,
            num_index_heads=H,
            index_head_dim=D,
            index_topk=512,
            candidate_topk_blocks=2048,
            candidate_block_size=8,
        )
        selector = indexer_override.npu_quant_lightning_indexer(cfg).build()
        indices, _, pool = selector(q, banks, w, meta, candidates=pool)
        assert not hasattr(indices, "_ascend_deepseek_v41_indexer_features")

    assert [c[:3] for c in calls] == [
        (4, 16, [0, 4]),
        (8, 8, [0, 8]),
    ] * 2
    assert calls[0][3] is None and calls[1][3] is None
    assert calls[2][3].shape == (4, 16)
    assert not calls[2][3][:, :8].any() and calls[2][3][:, 8:].all()
    assert calls[3][3].shape == (8, 8) and calls[3][3].all()
    assert calls[0][4] is calls[2][4] and calls[1][4] is calls[3][4]
    assert calls[0][4].cu_k.tolist() == [0, 16]
    assert calls[1][4].cu_k.tolist() == [0, 8]


def _build_loss(compress_ratio=1):
    return indexer_loss.AscendCPSparseIndexerLoss.Config(
        coeff=0.01,
        softmax_scale=0.1,
        num_heads=2,
        compress_ratio=compress_ratio,
    ).build()


def _loss_inputs():
    torch.manual_seed(0)
    idx_q = torch.randn(T_LEN, H, D, requires_grad=True)
    idx_w = torch.randn(T_LEN, H, requires_grad=True)
    banks = {
        0: torch.randn(16, D, requires_grad=True),
        1: torch.randn(8, D, requires_grad=True),
    }
    indices = torch.zeros(T_LEN, K, dtype=torch.int32)
    indices[:, 2:] = -1
    scores = torch.zeros(T_LEN, K)
    scores[:, 2:] = -torch.inf
    features = IndexerFeatures(query=idx_q, key=banks, weights=idx_w)
    return idx_q, idx_w, banks, indices, scores, features


class TestFusedLoss:
    def test_forward_and_backward_keep_local_segments(self, monkeypatch):
        monkeypatch.setattr(indexer_loss, "spmd_mesh_size", lambda axis: 1)
        seen = []

        def fake_kernel(
            query, key, weights, indices, target, ratio, row_valid, residual
        ):
            seen.append(
                (query, key, weights, indices, target, ratio, row_valid, residual)
            )
            return (
                torch.ones_like(query),
                torch.ones_like(key),
                torch.ones_like(weights),
            )

        monkeypatch.setattr(indexer_loss, "_indexer_gradient_kernel", fake_kernel)
        loss = _build_loss()
        monkeypatch.setattr(
            loss, "_local_teacher", lambda *a, **k: torch.zeros(T_LEN, K)
        )
        monkeypatch.setattr(
            loss, "_logged_kl", lambda p, t, logits, valid: torch.zeros_like(logits)
        )
        captured = {}
        monkeypatch.setattr(
            loss,
            "inject",
            lambda raw, *, carrier, denominator: (
                captured.update(raw=raw) or carrier + raw
            ),
        )
        idx_q, idx_w, banks, indices, scores, features = _loss_inputs()
        out = loss(
            torch.zeros(T_LEN, H, D),
            {},
            indices,
            scores,
            torch.zeros(T_LEN, 2),
            _meta_mid_doc(),
            carrier=torch.zeros(()),
            denominator=torch.tensor(1.0),
            indexer_features=features,
        )
        out.backward()

        assert len(seen) == 2
        second, first = seen
        assert first[0].shape == (1, 4, H, D)
        assert torch.equal(first[0], idx_q[:4].unsqueeze(0).bfloat16())
        assert first[1].shape == (1, 16, 1, D) and first[2].shape == (1, 4, H)
        assert torch.equal(first[3], indices[:4].reshape(1, 4, 1, K).int())
        assert torch.equal(first[4], torch.zeros(1, 4, 1, K))
        assert first[5] == 1 and first[6].shape == (1, 4)
        assert second[0].shape == (1, 8, H, D) and second[1].shape == (1, 8, 1, D)
        assert torch.equal(second[3], indices[4:].reshape(1, 8, 1, K).int())
        assert torch.all(idx_q.grad == 1) and torch.all(idx_w.grad == 1)
        for bank in banks.values():
            assert torch.all(bank.grad == 1)
        assert captured["raw"].shape == ()

    def test_residual_helper_uses_q_hi_residual(self, monkeypatch):
        # Helper-level constructed input; production CP cuts are aligned so residual is 0.
        seen = []

        def fake_kernel(
            query, key, weights, indices, target, ratio, row_valid, residual
        ):
            seen.append(residual)
            return (
                torch.ones_like(query),
                torch.ones_like(key),
                torch.ones_like(weights),
            )

        monkeypatch.setattr(indexer_loss, "_indexer_gradient_kernel", fake_kernel)
        q = torch.randn(4, H, D, requires_grad=True)
        bank = torch.randn(8, D, requires_grad=True)
        w = torch.randn(4, H, requires_grad=True)
        indices = torch.tensor([[3, 2, 1, 0]] * 4, dtype=torch.int32)
        target = torch.full((4, K), 0.25)
        out = indexer_loss._cross_doc_native_gradient(
            q, bank, w, indices, target, 2, 17
        )
        out.backward()

        assert len(seen) == 1 and seen[0].item() == 1

    def test_forward_runs_actual_cp_teacher_without_grad(self, monkeypatch):
        monkeypatch.setattr(indexer_loss, "spmd_mesh_size", lambda axis: 1)
        loss = _build_loss(compress_ratio=2)
        l1_calls = []
        target_requires_grad = []

        def fake_l1_norm(
            q, k, lse, indices, *, seg_len, rows, lengths, ratio, softmax_scale
        ):
            assert not torch.is_grad_enabled()
            l1_calls.append((q.size(0), rows, lengths, ratio))
            return k.sum() * torch.ones(q.size(0), indices.size(1))

        def spy_native(query, key, weights, indices, target, ratio, q_hi):
            target_requires_grad.append(target.requires_grad)
            return torch.zeros((), requires_grad=False)

        logged_requires_grad = []
        monkeypatch.setattr(indexer_loss, "_native_softmax_l1_norm_cp", fake_l1_norm)
        monkeypatch.setattr(indexer_loss, "_cross_doc_native_gradient", spy_native)
        monkeypatch.setattr(
            loss,
            "_logged_kl",
            lambda p, t, logits, valid: (
                logged_requires_grad.append((p.requires_grad, t.requires_grad))
                or torch.zeros_like(logits)
            ),
        )
        monkeypatch.setattr(
            loss,
            "inject",
            lambda raw, *, carrier, denominator: carrier + raw,
        )
        _, _, _, indices, scores, features = _loss_inputs()
        teacher_banks = {
            i: torch.randn(n, D, requires_grad=True) for i, n in enumerate((8, 4))
        }
        meta = _meta_mid_doc()
        padding = torch.zeros(T_LEN, dtype=torch.bool)
        padding[4] = True
        loss(
            torch.zeros(T_LEN, 2, 8, requires_grad=True),
            teacher_banks,
            indices,
            scores,
            torch.zeros(T_LEN, 2),
            meta,
            carrier=torch.zeros(()),
            denominator=torch.tensor(1.0),
            padding_mask_T=padding,
            indexer_features=features,
        )

        assert [call[:2] for call in l1_calls] == [(4, 8), (8, 4)]
        assert [call[3] for call in l1_calls] == [2, 2]
        assert l1_calls[0][2] is meta.segment_lengths(
            meta.segments[0], 2, torch.device("cpu")
        )
        assert l1_calls[1][2] is meta.segment_lengths(
            meta.segments[1], 2, torch.device("cpu")
        )
        assert meta.segments[0].q_lo > 0
        residual = meta.segment_lengths(
            DocumentSegment(0, 12, 17), 2, torch.device("cpu")
        )
        assert residual.used_k.tolist() == [8] and residual.residual.tolist() == [1]
        assert logged_requires_grad == [(False, False)]
        assert target_requires_grad == [False, False]
        assert all(bank.grad is None for bank in teacher_banks.values())

    def test_forward_normalizes_target_and_scales_native_by_tp(self, monkeypatch):
        monkeypatch.setattr(indexer_loss, "spmd_mesh_size", lambda axis: 2)
        loss = _build_loss()
        seen = []
        tp_calls = []

        def fake_tp_reduce(tensor):
            tp_calls.append(tensor)
            return tensor * 2

        monkeypatch.setattr(indexer_loss, "_tp_sum_reduce", fake_tp_reduce)
        monkeypatch.setattr(
            indexer_loss,
            "_cross_doc_native_gradient",
            lambda *args: (seen.append(args), torch.tensor(4.0))[1],
        )
        teacher = torch.arange(1, T_LEN * K + 1, dtype=torch.float32).reshape(T_LEN, K)
        monkeypatch.setattr(loss, "_local_teacher", lambda *a, **k: teacher)
        captured = {}

        def logged_kl(p, t, logits, valid):
            captured.update(p=p, t=t, valid=valid)
            return torch.ones_like(logits)

        monkeypatch.setattr(loss, "_logged_kl", logged_kl)
        monkeypatch.setattr(
            loss,
            "inject",
            lambda raw, *, carrier, denominator: (
                captured.update(raw=raw, denom=denominator) or carrier + raw
            ),
        )
        idx_q, idx_w, banks, indices, scores, features = _loss_inputs()
        padding = torch.zeros(T_LEN, dtype=torch.bool)
        padding[4] = True
        carrier = torch.zeros(())
        denominator = torch.tensor(7.0)
        out = loss(
            torch.zeros(T_LEN, H, D),
            {},
            indices,
            scores,
            torch.zeros(T_LEN, 2),
            _meta_mid_doc(),
            carrier=carrier,
            denominator=denominator,
            padding_mask_T=padding,
            indexer_features=features,
        )

        assert len(tp_calls) == 1
        assert not tp_calls[0][4].any()
        assert len(seen) == 2
        assert all(len(args) == 7 and args[5] == 1 for args in seen)
        assert [args[6] for args in seen] == [16, 8]
        expected_target_sum = torch.ones(T_LEN)
        expected_target_sum[4] = 0.0
        torch.testing.assert_close(captured["t"].sum(-1), expected_target_sum)
        assert not captured["p"][4].any()
        assert not captured["valid"][4].any()
        expected = T_LEN * K + 2 * 4.0 / 2
        torch.testing.assert_close(out, carrier + expected)
        torch.testing.assert_close(captured["raw"], torch.tensor(expected))
        assert captured["denom"] is denominator
