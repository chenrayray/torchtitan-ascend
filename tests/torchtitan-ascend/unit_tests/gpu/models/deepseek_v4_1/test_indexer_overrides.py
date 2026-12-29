# SPDX-License-Identifier: BSD-3-Clause
"""DeepSeek V4.1 fused indexer numerics on NPU.

The candidate block conversion, override derivation and validation are checked
on CPU in ``tests/torchtitan-ascend/unit_tests/cpu/models/deepseek_v4_1/test_indexer_override.py`` and
``test_indexer_loss_override.py``.
"""


import pytest
import torch

from torchtitan.models.deepseek_v4.compressor import (
    compressed_cu_seqlens,
    SparseIndexerLoss,
)

from torchtitan_ascend.models.deepseek_v4_1.indexer import (
    _index_metadata,
    _selection_mask,
    _student_logits,
    FULL,
    IndexerFeatures,
    REINDEX,
    Selector,
)
from torchtitan_ascend.overrides.deepseek_v4_1 import indexer, indexer_loss


def _selection(lengths, ratio):
    width = max(lengths) // ratio
    rows = []
    for length in lengths:
        for position in range(length):
            visible = (position + 1) // ratio
            row = list(range(min(visible, width)))
            rows.append(row + [-1] * (width - len(row)))
    return torch.tensor(rows, dtype=torch.int32)


@pytest.mark.npu
@pytest.mark.parametrize("ratio", [1, 2])
def test_slig_matches_reference_feature_gradients_and_metric(ratio):
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("requires one visible Ascend NPU and SLIG")
    from torchtitan_ascend.device import get_device_name

    if not get_device_name().startswith("Ascend950"):
        pytest.skip("requires the Ascend950 SparseFlashMla L1Norm operator")
    torch.manual_seed(31)
    lengths = (5, 3)
    tokens = sum(lengths)
    compressed_length = sum(length // ratio for length in lengths)
    cu = torch.tensor([0, 5, 8], dtype=torch.int32).npu()
    indices = _selection(lengths, ratio)
    config = SparseIndexerLoss.Config(
        coeff=0.01,
        reduce_mesh="loss",
        softmax_scale=512**-0.5,
        num_heads=2,
        compress_ratio=ratio,
    )
    modules = (
        config.build().npu(),
        indexer_loss.derive_indexer_loss(config).build().npu(),
    )
    query = torch.randn(tokens, 2, 512).bfloat16().npu()
    compressed = torch.randn(compressed_length, 512).bfloat16().npu()
    lse = torch.randn(tokens, 2).npu() + 4
    denominator = torch.tensor(float(tokens)).npu()
    padding = torch.zeros(tokens, dtype=torch.bool).npu()
    base_features = (
        torch.randn(tokens, 32, 128).bfloat16(),
        torch.randn(compressed_length, 128).bfloat16(),
        torch.randn(tokens, 32).float(),
    )
    base_carrier = torch.randn(tokens, 1)
    deterministic = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        gradients = []
        metrics = []
        for module_index, module in enumerate(modules):
            features = tuple(
                value.detach().npu().requires_grad_() for value in base_features
            )
            idx_q_f, idx_k_f, idx_w_f = features
            indices_npu = indices.npu()
            scores = _student_logits(idx_q_f, idx_k_f, idx_w_f, indices_npu, cu, ratio)
            carrier = base_carrier.detach().npu().requires_grad_()
            extra_kwargs = (
                {"indexer_features": IndexerFeatures(*features)}
                if module_index == 1
                else {}
            )
            output = module(
                query,
                compressed,
                indices_npu,
                scores,
                lse,
                _index_metadata(cu, max(lengths), ratio) if module_index == 0 else cu,
                carrier=carrier,
                denominator=denominator,
                padding_mask_T=padding,
                **extra_kwargs,
            )
            output.sum().backward()
            gradients.append(
                (
                    [value.grad.cpu() for value in features],
                    carrier.grad.cpu(),
                )
            )
            metrics.append(module.instance_acc.cpu())
    finally:
        torch.use_deterministic_algorithms(deterministic)

    torch.testing.assert_close(metrics[1], metrics[0], atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(gradients[1][1], gradients[0][1])
    for actual, expected in zip(gradients[1][0], gradients[0][0], strict=True):
        tolerance = 2e-5 if actual.dtype == torch.float32 else 2e-4
        torch.testing.assert_close(
            actual.float(), expected.float(), atol=tolerance, rtol=0.05
        )


def _selector_config(mode):
    return Selector.Config(
        mode=mode,
        compress_ratio=2,
        num_index_heads=32,
        index_head_dim=128,
        index_topk=512,
        candidate_topk_blocks=2048,
        candidate_block_size=8,
    )


@pytest.mark.npu
def test_quant_selector_matches_reference_selection_and_pool_round_trip():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("requires one visible Ascend NPU and the QLI/QSLI arena")
    from torchtitan_ascend.device import get_device_name

    if not get_device_name().startswith("Ascend950"):
        pytest.skip("requires the Ascend950 DynamicMxQuant operator")
    pytest.importorskip("ops", reason="requires cannbot-dsl-ops 0.3.0 for QLI/QSLI")
    from torchtitan.models.common.attention import VarlenAttentionMetadata

    torch.manual_seed(7)
    lengths = (128, 72)
    ratio = 2
    tokens = sum(lengths)
    compressed = sum(length // ratio for length in lengths)
    boundaries = [0]
    for length in lengths:
        boundaries.append(boundaries[-1] + length)
    cu = torch.tensor(boundaries, dtype=torch.int32).npu()
    metadata = VarlenAttentionMetadata(
        cu_seq_q=cu, cu_seq_k=cu, max_q=max(lengths), max_k=max(lengths)
    )
    idx_q = torch.randn(tokens, 32, 128).bfloat16().npu()
    idx_k = torch.randn(compressed, 128).bfloat16().npu()
    weights = torch.randn(tokens, 32).float().npu()

    full_config = _selector_config(FULL)
    reference_full = full_config.build()
    quant_full = indexer.npu_quant_lightning_indexer(full_config).build().npu()
    ref_indices, ref_scores, ref_candidates = reference_full(
        idx_q, idx_k, weights, metadata
    )
    indices, scores, candidates = quant_full(idx_q, idx_k, weights, metadata)
    assert not hasattr(indices, "_ascend_deepseek_v41_indexer_features")
    assert not hasattr(scores, "_ascend_deepseek_v41_indexer_features")

    topk = min(full_config.index_topk, max(lengths) // ratio, compressed)
    assert indices.shape == (tokens, topk)
    assert candidates is not None and candidates.shape == (tokens, compressed)
    assert torch.equal(candidates, ref_candidates)
    assert torch.equal(indices, ref_indices)
    torch.testing.assert_close(scores, ref_scores, atol=0, rtol=0)

    reindex_config = _selector_config(REINDEX)
    reference_re = reindex_config.build()
    quant_re = indexer.npu_quant_lightning_indexer(reindex_config).build().npu()
    ref_re_indices, _, _ = reference_re(
        idx_q, idx_k, weights, metadata, candidates=ref_candidates
    )
    re_indices, _, _ = quant_re(
        idx_q, idx_k, weights, metadata, candidates=ref_candidates
    )
    assert torch.equal(re_indices, ref_re_indices)

    # Document-local indices map back into the global candidate pool.
    cu_k = compressed_cu_seqlens(cu, ratio)
    _, _, _, pool_start = _selection_mask(
        cu, cu_k, num_tokens=tokens, num_cmp=compressed, compress_ratio=ratio
    )
    own_indices, _, _ = quant_re(idx_q, idx_k, weights, metadata, candidates=candidates)
    for row in range(tokens):
        local = own_indices[row][own_indices[row] >= 0]
        if local.numel():
            global_slots = local + int(pool_start[row])
            assert (global_slots >= 0).all() and (global_slots < compressed).all()
            assert candidates[row][global_slots].all()


@pytest.mark.npu
def test_quant_selector_keeps_causal_visibility_when_topk_binds():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("requires one visible Ascend NPU and the QLI/QSLI arena")
    from torchtitan_ascend.device import get_device_name

    if not get_device_name().startswith("Ascend950"):
        pytest.skip("requires the Ascend950 DynamicMxQuant operator")
    pytest.importorskip("ops", reason="requires cannbot-dsl-ops 0.3.0 for QLI/QSLI")
    from torchtitan.models.common.attention import VarlenAttentionMetadata

    torch.manual_seed(19)
    lengths = (2048, 720)
    ratio = 2
    topk = 512
    tokens = sum(lengths)
    compressed = sum(length // ratio for length in lengths)
    boundaries = [0]
    for length in lengths:
        boundaries.append(boundaries[-1] + length)
    cu = torch.tensor(boundaries, dtype=torch.int32).npu()
    metadata = VarlenAttentionMetadata(
        cu_seq_q=cu, cu_seq_k=cu, max_q=max(lengths), max_k=max(lengths)
    )
    idx_q = torch.randn(tokens, 32, 128).bfloat16().npu()
    idx_k = torch.randn(compressed, 128).bfloat16().npu()
    weights = torch.randn(tokens, 32).float().npu()

    config = _selector_config(FULL)
    selector = indexer.npu_quant_lightning_indexer(config).build().npu()
    indices, scores, _ = selector(idx_q, idx_k, weights, metadata)

    assert indices.shape == (tokens, topk)
    assert torch.equal(indices, indices.sort(dim=-1, descending=True).values)
    start = 0
    for length in lengths:
        doc_compressed = length // ratio
        for local in range(length):
            row = start + local
            visible = min(doc_compressed, (local + 1) // ratio)
            valid = indices[row][indices[row] >= 0]
            expected = min(visible, topk)
            assert valid.numel() == expected, (row, valid.numel(), expected)
            if expected:
                assert valid.unique().numel() == expected
                assert (valid >= 0).all() and (valid < doc_compressed).all()
            assert torch.isfinite(scores[row][indices[row] >= 0]).all()
            assert torch.isneginf(scores[row][indices[row] < 0]).all()
        start += length


@pytest.mark.npu
def test_cross_doc_qli_padding_free_matches_padded_long_document():
    """Padding-free CP selection must match the padded document call."""
    pytest.importorskip("torch_npu")
    pytest.importorskip("ops")
    if not torch.npu.is_available():
        pytest.skip("requires one visible Ascend NPU and the QLI/QSLI arena")
    from torchtitan_ascend.device import get_device_name

    if not get_device_name().startswith("Ascend950"):
        pytest.skip("requires the Ascend950 DynamicMxQuant operator")
    from types import SimpleNamespace

    from torchtitan_ascend.models.deepseek_v4_1.cp_plan import (
        DeepSeekV41CPMetadata,
        DocumentSegment,
    )

    torch.manual_seed(23)
    ratio, heads, dim = 2, 32, 128
    q_hi, q_lo = 4096, 2048
    seg_len = q_hi - q_lo
    rows = q_hi // ratio
    idx_q = torch.randn(seg_len, heads, dim).bfloat16().npu()
    bank = torch.randn(rows, dim).bfloat16().npu()
    weights = torch.randn(seg_len, heads).float().npu()
    meta = DeepSeekV41CPMetadata(
        cu_seq_q=torch.tensor([0, q_hi], dtype=torch.int32),
        boundaries=(0, q_hi),
        cut_points=(0, q_lo, q_hi),
        rank=1,
        size=2,
        segments=(DocumentSegment(0, q_lo, q_hi),),
    )
    ref_meta = SimpleNamespace(
        cu_seq_q=torch.tensor([0, q_hi], dtype=torch.int32, device=idx_q.device),
        max_k=q_hi,
    )
    q_pad = idx_q.new_zeros((q_hi, heads, dim))
    q_pad[q_lo:q_hi] = idx_q
    w_pad = weights.new_zeros((q_hi, heads))
    w_pad[q_lo:q_hi] = weights

    full = indexer.npu_quant_lightning_indexer(_selector_config(FULL)).build().npu()
    banks = {0: bank}
    indices, scores, candidates = full(idx_q, banks, weights, meta)
    assert not hasattr(indices, "_ascend_deepseek_v41_indexer_features")
    ref_indices, ref_scores, ref_candidates = full._quant_forward(
        q_pad, bank, w_pad, ref_meta, None
    )
    assert torch.equal(indices, ref_indices[q_lo:q_hi])
    torch.testing.assert_close(scores, ref_scores[q_lo:q_hi], atol=1e-5, rtol=1e-5)
    assert torch.equal(candidates, ref_candidates[q_lo:q_hi, :rows])

    # Disable a short run of complete early blocks before REINDEX so the
    # selected slots must come from the pruned candidate pool.
    candidates[:, :256] = False
    reindex = (
        indexer.npu_quant_lightning_indexer(_selector_config(REINDEX)).build().npu()
    )
    re_indices, re_scores, re_candidates = reindex(
        idx_q, banks, weights, meta, candidates=candidates
    )
    assert not hasattr(re_indices, "_ascend_deepseek_v41_indexer_features")
    cand_pad = candidates.new_zeros((q_hi, rows))
    cand_pad[q_lo:q_hi] = candidates
    ref_re_indices, ref_re_scores, ref_re_candidates = reindex._quant_forward(
        q_pad, bank, w_pad, ref_meta, cand_pad
    )
    assert torch.equal(re_indices, ref_re_indices[q_lo:q_hi])
    torch.testing.assert_close(
        re_scores, ref_re_scores[q_lo:q_hi], atol=1e-5, rtol=1e-5
    )
    assert torch.equal(re_candidates, ref_re_candidates[q_lo:q_hi, :rows])
    visible = torch.arange(q_lo + 1, q_hi + 1, device=idx_q.device)[:, None] // ratio
    for ids in (indices, re_indices):
        valid = ids >= 0
        assert ((ids == -1) | (valid & (ids < visible))).all()
        assert (valid[:, :-1] | ~valid[:, 1:]).all()
        assert valid.sum(-1).eq(512).all()
    assert (
        (re_indices < 0) | candidates.gather(1, re_indices.clamp_min(0).long())
    ).all()
