# SPDX-License-Identifier: BSD-3-Clause
"""CPU checks for the V4.1 quantized lightning indexer override with fake kernels.

QLI/QSLI numerics run on NPU in
``tests/torchtitan-ascend/unit_tests/gpu/models/deepseek_v4_1/test_indexer_overrides.py``.
"""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from torchtitan.models.common.linear import Linear
from torchtitan.models.common.nn_modules import RMSNorm
from torchtitan.models.common.rope import ComplexRoPE
from torchtitan.models.deepseek_v4.compressor import InnerIndexer

from torchtitan_ascend.models.deepseek_v4_1.cp_plan import make_segment_lengths

from torchtitan_ascend.models.deepseek_v4_1.indexer import (
    FULL,
    HierarchicalIndexer,
    IndexerFeatures,
    REINDEX,
    REUSE,
    Selector,
)
from torchtitan_ascend.overrides.deepseek_v4_1 import indexer

HEADS, WIDTH, TOPK, RATIO = 32, 128, 512, 4


def _config(mode=FULL, **overrides):
    fields = dict(
        mode=mode,
        compress_ratio=RATIO,
        num_index_heads=HEADS,
        index_head_dim=WIDTH,
        index_topk=TOPK,
        candidate_topk_blocks=0,
        candidate_block_size=8,
    )
    return Selector.Config(**{**fields, **overrides})


def _wide(length):
    """The kernel returns ``index_topk`` slots per row; the caller truncates them."""
    return (torch.arange(length * TOPK).reshape(length, TOPK) % 7).int()


class TestPackedKeys:
    @pytest.fixture(autouse=True)
    def fake_pack(self, monkeypatch):
        # npu_dynamic_mx_quant yields 64 data bytes and 2x2 scale bytes per 128-wide row.
        def pack(value):
            rows = value.shape[:-1]
            return torch.zeros(*rows, 64, dtype=torch.uint8), torch.zeros(
                *rows, 2, 2, dtype=torch.uint8
            )

        monkeypatch.setattr(indexer, "_pack_mxfp4", pack)

    def test_make_paged_key_pads_pages_and_builds_block_table(self):
        packed, scale, block_table = indexer._make_paged_key(
            torch.randn(100, WIDTH), 64
        )

        assert packed.shape == (2, 64, 1, 64) and scale.shape == (2, 64, 1, 2, 2)
        assert block_table.dtype == torch.int32
        assert torch.equal(block_table, torch.tensor([[0, 1]], dtype=torch.int32))
        sparse = indexer._pack_sparse_key(packed, scale)
        assert sparse.shape == (2, 8, 544) and sparse.is_contiguous()

    @pytest.mark.parametrize("page_size", [0, 8, 2048])
    def test_make_paged_key_validates_page_size(self, page_size):
        with pytest.raises(ValueError, match="multiple of 16"):
            indexer._make_paged_key(torch.randn(16, WIDTH), page_size)


class TestCandidateBlocks:
    def test_candidate_ids_round_trip(self):
        blocks = torch.tensor([[True, False, True], [False, False, False]])
        mask = blocks.repeat_interleave(4, dim=-1)

        ids, lengths = indexer._candidate_ids_from_mask(mask, 4)

        assert ids.shape == (2, 1, 2048) and lengths.shape == (2, 1)
        assert ids.dtype == lengths.dtype == torch.int32
        assert ids[0, 0, :3].tolist() == [0, 2, -1] and (ids[0, 0, 3:] == -1).all()
        assert (ids[1] == -1).all() and lengths.flatten().tolist() == [2, 0]
        restored = indexer._mask_from_candidate_ids(
            ids, lengths, num_queries=2, key_length=mask.size(1), block_size=4
        )
        assert torch.equal(restored, mask)

    def test_candidate_ids_allow_large_pools_with_bounded_selection(self):
        mask = torch.zeros(1, 8196, dtype=torch.bool)
        mask[0, [8, 12, 20]] = True

        ids, lengths = indexer._candidate_ids_from_mask(mask, 4)

        assert ids.shape == (1, 1, 2048)
        assert ids[0, 0, :3].tolist() == [2, 3, 5]
        assert (ids[0, 0, 3:] == -1).all()
        assert lengths.tolist() == [[3]]

    def test_candidate_ids_reject_too_many_selected_blocks(self):
        with pytest.raises(ValueError, match="at most 2048 selected"):
            indexer._candidate_ids_from_mask(torch.ones(1, 8196, dtype=torch.bool), 4)


class TestQuantSelect:
    def test_rejects_geometry_and_topk_before_packing(self):
        kwargs = dict(
            compress_ratio=RATIO,
            page_size=128,
            candidate_topk_blocks=-1,
            candidate_block_size=8,
            candidate_mask=None,
            lengths=make_segment_lengths(4, 8, None, torch.device("cpu")),
        )
        with pytest.raises(ValueError, match="32x128"):
            indexer._quant_select(
                torch.randn(4, 64, WIDTH),
                torch.randn(8, WIDTH),
                torch.randn(4, 64),
                topk=TOPK,
                **kwargs,
            )
        with pytest.raises(ValueError, match="Top-K"):
            indexer._quant_select(
                torch.randn(4, HEADS, WIDTH),
                torch.randn(8, WIDTH),
                torch.randn(4, HEADS),
                topk=0,
                **kwargs,
            )


class TestAscendSelector:
    def test_derivation_sets_page_size_and_preserves_fields(self):
        config = _config(candidate_topk_blocks=4)

        derived = indexer.npu_quant_lightning_indexer(config)

        assert type(derived) is indexer.AscendSelector.Config
        assert derived.page_size == 128 and not hasattr(derived, "use_quant")
        assert derived.index_topk == TOPK
        assert derived.sharding_config is config.sharding_config

    @pytest.mark.parametrize(
        "overrides, message",
        [
            (dict(num_index_heads=64), "32x128"),
            (dict(index_topk=256), "index_topk=512"),
            (
                dict(candidate_topk_blocks=16, candidate_block_size=16),
                "candidate_block_size=8",
            ),
        ],
    )
    def test_init_validation(self, overrides, message):
        with pytest.raises(ValueError, match=message):
            indexer.npu_quant_lightning_indexer(_config(**overrides)).build()

    def test_forward_requires_metadata_without_hidden_tensor_attrs(self, monkeypatch):
        selector = indexer.npu_quant_lightning_indexer(_config()).build()
        idx_q, idx_k = torch.randn(8, HEADS, WIDTH), torch.randn(4, WIDTH)
        weights = torch.randn(8, HEADS)
        indices = torch.zeros(8, 2, dtype=torch.int32)
        monkeypatch.setattr(
            selector, "_quant_forward", lambda *args: (indices, indices.float(), None)
        )

        with pytest.raises(ValueError, match="packed varlen"):
            selector(idx_q, idx_k, weights, None)
        out_indices, scores, _ = selector(idx_q, idx_k, weights, SimpleNamespace())

        assert out_indices is indices and torch.equal(scores, indices.float())
        assert not hasattr(out_indices, "_ascend_deepseek_v41_indexer_features")

    def test_hierarchical_indexer_emits_and_reuses_explicit_features(self):
        dim, lora_rank, rope_dim = 64, 32, 16
        full_cfg = HierarchicalIndexer.Config(
            mode=FULL,
            compress_ratio=2,
            num_index_heads=4,
            index_head_dim=32,
            rope_head_dim=rope_dim,
            index_topk=4,
            inner_indexer=InnerIndexer.Config(ratio=2, topk=4),
            selector=Selector.Config(
                mode=FULL,
                compress_ratio=2,
                num_index_heads=4,
                index_head_dim=32,
                index_topk=4,
            ),
            rope=ComplexRoPE.Config(dim=rope_dim, max_context_length=16),
            wq_b=Linear.Config(in_features=lora_rank, out_features=4 * 32),
            weights_proj=Linear.Config(in_features=dim, out_features=4),
            wk=Linear.Config(in_features=dim, out_features=32),
            k_norm=RMSNorm.Config(normalized_shape=32),
        )
        reindex_cfg = HierarchicalIndexer.Config(
            mode=REINDEX,
            compress_ratio=2,
            num_index_heads=4,
            index_head_dim=32,
            rope_head_dim=rope_dim,
            index_topk=4,
            inner_indexer=InnerIndexer.Config(ratio=2, topk=4),
            selector=Selector.Config(
                mode=REINDEX,
                compress_ratio=2,
                num_index_heads=4,
                index_head_dim=32,
                index_topk=4,
            ),
            rope=ComplexRoPE.Config(dim=rope_dim, max_context_length=16),
            wq_b=Linear.Config(in_features=lora_rank, out_features=4 * 32),
            weights_proj=Linear.Config(in_features=dim, out_features=4),
        )
        reuse_cfg = replace(
            reindex_cfg,
            mode=REUSE,
            selector=replace(reindex_cfg.selector, mode=REUSE),
        )
        full_indexer = full_cfg.build()
        reindex_indexer = reindex_cfg.build()
        reuse_indexer = reuse_cfg.build()

        x = torch.randn(8, dim)
        qr = torch.randn(8, lora_rank)
        latent = torch.randn(4, dim)
        positions = torch.arange(8, dtype=torch.int32)
        idx_k, topk_indices, topk_scores, candidates, features = full_indexer(
            x, qr, positions, None, latent=latent
        )
        assert isinstance(features, IndexerFeatures)
        assert features.query.shape == (8, 4, 32)
        assert features.key is idx_k and features.weights.shape == (8, 4)

        re_k, re_indices, re_scores, re_candidates, re_features = reindex_indexer(
            x,
            qr,
            positions,
            None,
            idx_k=idx_k,
            topk_indices=topk_indices,
            topk_scores=topk_scores,
            candidates=candidates,
            indexer_features=features,
        )
        assert re_k is idx_k
        assert isinstance(re_features, IndexerFeatures)
        assert re_features.key is idx_k
        assert re_features.query is not features.query
        assert re_features.weights is not features.weights

        reused = reuse_indexer(
            x,
            qr,
            positions,
            None,
            idx_k=re_k,
            topk_indices=re_indices,
            topk_scores=re_scores,
            candidates=re_candidates,
            indexer_features=re_features,
        )
        assert reused[0] is idx_k and reused[1] is re_indices
        assert reused[-1] is re_features

    @pytest.mark.parametrize("mode, pool", [(FULL, 0), (FULL, 16), (REINDEX, 16)])
    def test_quant_forward_slices_documents_and_restores_topk(
        self, monkeypatch, mode, pool
    ):
        selector = indexer.npu_quant_lightning_indexer(
            _config(mode, candidate_topk_blocks=pool)
        ).build()
        idx_q, idx_k = torch.randn(12, HEADS, WIDTH), torch.randn(3, WIDTH)
        weights = torch.randn(12, HEADS)
        # Two documents of 8 and 4 tokens compress to 2 and 1 entries; the
        # duplicate trailing offset is an empty fixed-max-documents slot.
        cu = torch.tensor([0, 8, 12, 12], dtype=torch.int32)
        produce = mode is FULL and pool > 0
        given = None
        if mode is REINDEX:
            given = torch.tensor([True, False, True]).expand(12, 3).clone()
        calls = []

        def select(query, key, weights, **kwargs):
            length = query.size(0)
            calls.append((query, key, kwargs))
            blocks = torch.tensor([[0, -1]]).repeat(length, 1)
            return _wide(length), blocks, torch.ones(length, 1, dtype=torch.int32)

        student_calls = []

        def student_logits(q, k, w, t, cu_seqlens, ratio):
            student_calls.append((q, k, w, t, cu_seqlens, ratio))
            return t.float()

        monkeypatch.setattr(indexer, "_quant_select", select)
        monkeypatch.setattr(indexer, "_student_logits", student_logits)

        indices, scores, produced = selector._quant_forward(
            idx_q, idx_k, weights, SimpleNamespace(cu_seq_q=cu, max_k=12), given
        )

        # max_k // ratio caps the kernel's 512-wide output at 3 sorted slots.
        wide = torch.cat([_wide(8), _wide(4)])
        torch.testing.assert_close(
            indices, wide.sort(-1, descending=True).values[:, :3]
        )
        assert torch.equal(scores, indices.float())
        assert len(student_calls) == 1
        assert student_calls[0][3] is indices
        assert torch.equal(student_calls[0][4], cu)
        assert [(c[0].shape[0], c[1].shape[0]) for c in calls] == [(8, 2), (4, 1)]
        assert torch.equal(calls[0][0], idx_q[:8]) and torch.equal(
            calls[1][1], idx_k[2:3]
        )
        for _, _, kwargs in calls:
            assert (kwargs["topk"], kwargs["compress_ratio"], kwargs["page_size"]) == (
                TOPK,
                RATIO,
                128,
            )
            assert (
                kwargs["candidate_topk_blocks"],
                kwargs["candidate_block_size"],
            ) == (
                pool if produce else -1,
                8 if pool else -1,
            )
        if mode is REINDEX:
            assert torch.equal(calls[0][2]["candidate_mask"], given[:8, :2])
            assert torch.equal(calls[1][2]["candidate_mask"], given[8:, 2:3])
            assert produced is given
        elif produce:
            # Block 0 of each document's pool covers all of its compressed entries.
            expected_mask = torch.zeros(12, 3, dtype=torch.bool)
            expected_mask[:8, :2] = expected_mask[8:, 2] = True
            assert torch.equal(produced, expected_mask)
        else:
            assert calls[0][2]["candidate_mask"] is None and produced is None
