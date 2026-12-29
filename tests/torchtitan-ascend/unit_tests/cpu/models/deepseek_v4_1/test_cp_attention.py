# SPDX-License-Identifier: BSD-3-Clause
"""CPU checks for DeepSeek V4.1 cross-document CP attention and Engram."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
from torch.distributed.device_mesh import init_device_mesh
from torch.testing._internal.distributed._tensor.common_dtensor import (
    DTensorTestBase,
    with_comms,
)
from torchtitan.distributed.spmd_types import set_current_spmd_mesh
from torchtitan.models.common.attention import VarlenAttentionMetadata


@pytest.fixture(autouse=True)
def _stub_torch_npu(monkeypatch):
    """Keep config-only CPU tests importable on hosts without torch_npu."""
    if "torch_npu" in sys.modules:
        return
    stub = ModuleType("torch_npu")

    def _unavailable_npu_rotary_mul(*args, **kwargs):
        raise RuntimeError("npu_rotary_mul is unavailable in CPU tests")

    stub.npu_rotary_mul = _unavailable_npu_rotary_mul
    monkeypatch.setitem(sys.modules, "torch_npu", stub)


@pytest.fixture
def cp_recipe(monkeypatch):
    import torchtitan_ascend_recipes.models.deepseek_v4_1 as recipe
    from torchtitan_ascend.config.override_utils import add_override
    from torchtitan_ascend.overrides.common.norm import npu_rmsnorm
    from torchtitan_ascend.overrides.deepseek_v4_1.partial_rotary import (
        npu_partial_rotary_rope,
    )

    def fake_npu_changes(config):
        add_override(config, npu_rmsnorm)
        add_override(config, npu_partial_rotary_rope)

    monkeypatch.setattr(recipe, "npu_changes", fake_npu_changes)

    def make(kind="stripped", *, tp=1, ep=1):
        if kind == "head512":
            config = recipe.deepseek_v4_1_debugmodel_head512_npu()
        else:
            config = recipe.deepseek_v4_1_stripped_npu(tp=tp, ep=ep, muon=False)
        config.parallelism.context_parallel_degree = 2
        config.parallelism.context_parallel_load_balancer = None
        return config

    return make


@pytest.mark.parametrize(
    "kind, fused_compressor",
    [
        ("stripped", None),
        ("stripped", False),
        ("head512", None),
    ],
    ids=["stripped-auto", "stripped-no-compressor", "head512-auto"],
)
def test_apply_cp_transform_fused_final_config(cp_recipe, kind, fused_compressor):
    from torchtitan.config import apply_overrides

    import torchtitan_ascend_recipes.models.deepseek_v4_1 as recipe
    from torchtitan_ascend.config.override_utils import has_override
    from torchtitan_ascend.models.deepseek_v4_1.cp_attention import (
        CPAttention,
        CPHierarchicalIndexer,
    )
    from torchtitan_ascend.overrides.common.norm import npu_rmsnorm
    from torchtitan_ascend.overrides.deepseek_v4_1.compressor import (
        npu_compressor,
        npu_compressor_model_rmsnorm,
        npu_compressor_model_rope,
    )
    from torchtitan_ascend.overrides.deepseek_v4_1.csa import (
        AscendCPCompressedSparseAttention2,
        npu_csa_with_indexer_kl,
    )
    from torchtitan_ascend.overrides.deepseek_v4_1.indexer import (
        AscendSelector,
        npu_quant_lightning_indexer,
    )
    from torchtitan_ascend.overrides.deepseek_v4_1.indexer_loss import (
        AscendCPSparseIndexerLoss,
    )
    from torchtitan_ascend.overrides.deepseek_v4_1.partial_rotary import (
        npu_partial_rotary_rope,
    )
    from torchtitan_ascend.overrides.deepseek_v4_1.swa import (
        AscendCPSlidingWindowAttention,
        npu_sliding_window_attention,
    )

    source = cp_recipe(kind)
    original_imports = list(source.override.imports)
    original_processor = source.dataloader.dataset.dataset.processor
    transformed = recipe.apply_cp_transform(source, fused_compressor=fused_compressor)
    assert source.override.imports == original_imports
    assert source.dataloader.dataset.dataset.processor is original_processor
    assert not isinstance(source.model.layers[0].attention, CPAttention.Config)
    assert isinstance(
        transformed.dataloader.dataset.dataset.processor,
        recipe._AlignedTextProcessor.Config,
    )
    assert transformed.dataloader.dataset.dataset.processor is not original_processor
    for override_fn in (
        npu_quant_lightning_indexer,
        npu_csa_with_indexer_kl,
        npu_sliding_window_attention,
    ):
        assert has_override(transformed, override_fn)
    if kind == "stripped" and fused_compressor is not False:
        assert has_override(transformed, npu_compressor)
        assert has_override(transformed, npu_compressor_model_rmsnorm)
        assert has_override(transformed, npu_compressor_model_rope)
    else:
        assert not has_override(transformed, npu_compressor)
        assert has_override(transformed, npu_rmsnorm)
        assert has_override(transformed, npu_partial_rotary_rope)

    apply_overrides(transformed.override, transformed)
    ratios = set()
    for layer in transformed.model.layers:
        attention = layer.attention
        assert isinstance(attention, CPAttention.Config)
        assert isinstance(attention.indexer, CPHierarchicalIndexer.Config)
        inner = attention.inner_attention
        ratios.add(inner.compress_ratio)
        if inner.compress_ratio == 0:
            assert type(inner) is AscendCPSlidingWindowAttention.Config
            assert npu_sliding_window_attention(inner) is inner
        else:
            assert type(inner) is AscendCPCompressedSparseAttention2.Config
            assert npu_csa_with_indexer_kl(inner) is inner
            if inner.aux_loss is not None:
                assert isinstance(inner.aux_loss, AscendCPSparseIndexerLoss.Config)
        assert type(attention.indexer.selector) is AscendSelector.Config
    assert ratios == ({0, 1, 2} if kind == "head512" else {1, 2})


def _build_cp_model(monkeypatch, config):
    import torchtitan.distributed.spmd_types as spmd_types
    from torchtitan.models.common import decoder as decoder_module

    config.model.engram_hash = None
    for layer in config.model.layers:
        layer.engram = None

    def fake_spmd_mesh_size(axis):
        return 2 if axis == "cp" else 1

    def fake_decoder_init(self, model_config):
        torch.nn.Module.__init__(self)
        self.config = model_config

    monkeypatch.setattr(spmd_types, "spmd_mesh_size", fake_spmd_mesh_size)
    monkeypatch.setattr(decoder_module.Decoder, "__init__", fake_decoder_init)
    return config.model.build()


def test_cp_fused_build_accepts_ordinary_selector(cp_recipe, monkeypatch):
    from torchtitan.config import apply_overrides

    import torchtitan_ascend_recipes.models.deepseek_v4_1 as recipe
    from torchtitan_ascend.models.deepseek_v4_1.indexer import Selector
    from torchtitan_ascend.overrides.deepseek_v4_1.csa import (
        AscendCPCompressedSparseAttention2,
    )
    from torchtitan_ascend.overrides.deepseek_v4_1.indexer import (
        npu_quant_lightning_indexer,
    )
    from torchtitan_ascend.overrides.deepseek_v4_1.indexer_loss import (
        AscendCPSparseIndexerLoss,
    )

    config = recipe.apply_cp_transform(cp_recipe("stripped"))
    recipe._remove_override(config, npu_quant_lightning_indexer)
    apply_overrides(config.override, config)
    model = _build_cp_model(monkeypatch, config)
    assert type(model).__name__ == "DeepSeekV41Model"
    for layer in config.model.layers:
        inner = layer.attention.inner_attention
        assert type(inner) is AscendCPCompressedSparseAttention2.Config
        assert isinstance(inner.aux_loss, AscendCPSparseIndexerLoss.Config)
        assert type(layer.attention.indexer.selector) is Selector.Config


def test_vision_cp_build_rejected(cp_recipe, monkeypatch):
    config = cp_recipe("stripped")
    config.model.vision = object()
    with pytest.raises(NotImplementedError, match="vision requires CP=1"):
        _build_cp_model(monkeypatch, config)


def test_npu_csa_swa_apply_overrides_plain_and_derived(cp_recipe):
    from torchtitan.config import apply_overrides

    from torchtitan_ascend.config.override_utils import add_override
    from torchtitan_ascend.overrides.deepseek_v4_1.csa import (
        AscendCompressedSparseAttention2,
        npu_csa_with_indexer_kl,
    )
    from torchtitan_ascend.overrides.deepseek_v4_1.indexer_loss import (
        AscendSparseIndexerLoss,
    )
    from torchtitan_ascend.overrides.deepseek_v4_1.swa import (
        AscendSlidingWindowAttention,
        npu_sliding_window_attention,
    )

    plain = cp_recipe("head512")
    plain.parallelism.context_parallel_degree = 1
    add_override(plain, npu_csa_with_indexer_kl)
    add_override(plain, npu_sliding_window_attention)
    apply_overrides(plain.override, plain)
    plain_ratios = set()
    for layer in plain.model.layers:
        inner = layer.attention.inner_attention
        plain_ratios.add(inner.compress_ratio)
        if inner.compress_ratio == 0:
            assert type(inner) is AscendSlidingWindowAttention.Config
            assert npu_sliding_window_attention(inner) is inner
        else:
            assert type(inner) is AscendCompressedSparseAttention2.Config
            assert inner.aux_loss is None or isinstance(
                inner.aux_loss, AscendSparseIndexerLoss.Config
            )
            assert npu_csa_with_indexer_kl(inner) is inner
    assert plain_ratios == {0, 1, 2}


def test_cp_transform_alignment_and_compressor_constraints(cp_recipe):
    from dataclasses import replace

    from torchtitan.components.loss import CrossEntropyLoss

    import torchtitan_ascend_recipes.models.deepseek_v4_1 as recipe

    def make_config(*, tokens=128, tp=1, ep=1):
        config = cp_recipe("stripped", tp=tp, ep=ep)
        config.training.num_tokens_per_microbatch_per_dp_rank = tokens
        return config

    uneven = make_config(tokens=1002)
    uneven.loss = CrossEntropyLoss.Config(
        global_vocab_size=uneven.loss.loss_fn.global_vocab_size
    )
    recipe.apply_cp_transform(uneven)

    with pytest.raises(ValueError, match="cut granularity=8"):
        recipe.apply_cp_transform(make_config(tokens=1002))
    chunked = make_config(tokens=1002)
    chunked.loss = replace(chunked.loss, num_chunks=2)
    recipe.apply_cp_transform(chunked)

    # tp=1 still requires the per-rank token count to be divisible by cp.
    cp4 = make_config(tokens=1002)
    cp4.loss = CrossEntropyLoss.Config(
        global_vocab_size=cp4.loss.loss_fn.global_vocab_size
    )
    cp4.parallelism.context_parallel_degree = 4
    with pytest.raises(ValueError, match="cp=4"):
        recipe.apply_cp_transform(cp4)

    with pytest.raises(ValueError, match="at least one cut-granularity unit"):
        recipe.apply_cp_transform(make_config(tokens=8))

    aligned = make_config(tokens=136)
    transformed = recipe.apply_cp_transform(aligned)
    assert transformed.model.cp_cut_granularity == 8
    assert aligned.dataloader.max_num_documents is None
    assert transformed.dataloader.max_num_documents is None
    explicit = make_config(tokens=128)
    explicit.dataloader = replace(explicit.dataloader, max_num_documents=7)
    transformed_explicit = recipe.apply_cp_transform(explicit)
    assert transformed_explicit.dataloader.max_num_documents == 7

    with pytest.raises(ValueError, match="divisible by 16"):
        recipe.apply_cp_transform(make_config(tokens=1002, tp=2, ep=2))

    bad_context = make_config()
    bad_context.model.max_context_length = 4095
    with pytest.raises(ValueError, match="model.max_context_length"):
        recipe.apply_cp_transform(bad_context)

    head512 = cp_recipe("head512")
    with pytest.raises(ValueError, match="head_dim=512, hidden=512"):
        recipe.apply_cp_transform(head512, fused_compressor=True)


def _meta_mid_doc():
    from torchtitan_ascend.models.deepseek_v4_1.cp_plan import (
        DeepSeekV41CPMetadata,
        DocumentSegment,
    )

    return DeepSeekV41CPMetadata(
        cu_seq_q=torch.tensor([0, 16, 24], dtype=torch.int32),
        boundaries=(0, 16, 24),
        cut_points=(0, 12, 24),
        rank=1,
        size=2,
        segments=(DocumentSegment(0, 12, 16), DocumentSegment(1, 0, 8)),
    )


def test_cp_metadata_validate_ratio_and_exchange_plan():
    from torchtitan_ascend.models.deepseek_v4_1.cp_plan import (
        DeepSeekV41CPMetadata,
        DocumentSegment,
    )

    bad = DeepSeekV41CPMetadata(
        cu_seq_q=torch.tensor([0, 12], dtype=torch.int32),
        boundaries=(0, 12),
        cut_points=(0, 4, 7, 12),
        rank=0,
        size=3,
        segments=(DocumentSegment(0, 0, 4),),
    )
    with pytest.raises(ValueError, match="cut points"):
        bad.validate_ratio(2)

    meta = _meta_mid_doc()
    plan = meta.plan(2, 4)
    assert plan.per_doc[0] == ((0, 0, 12), (1, 12, 16))
    assert plan.per_doc[1] == ((1, 0, 8),)
    assert plan.send_tokens(1, 0) is None
    assert plan.send_tokens(0, 0) == (9, 12)
    assert plan.send_rows(0, 0) == (0, 6)
    assert plan.buffer_start(0) == 9
    assert plan.receive_tokens(0) == (9, 16)
    assert plan.receive_rows(0) == (0, 8)
    assert plan.receive_rows(1) == (0, 4)
    cu_q, cu_kv, cu_cmp = plan.cu_seqlens(torch.device("cpu"))
    assert cu_q.tolist() == [0, 4, 12]
    assert cu_kv.tolist() == [0, 7, 15]
    assert cu_cmp.tolist() == [0, 8, 12]
    assert plan is meta.plan(2, 4)
    assert plan.max_seqlens(has_cmp_kv=True) == (8, 8, 8)
    assert plan.max_seqlens(has_cmp_kv=False) == (8, 8, 0)
    assert meta.plan(1, 4).max_seqlens(has_cmp_kv=True) == (8, 8, 16)

    other = DeepSeekV41CPMetadata(
        cu_seq_q=torch.tensor([0, 6], dtype=torch.int32),
        boundaries=(0, 6),
        cut_points=(0, 6),
        rank=0,
        size=1,
        segments=(DocumentSegment(0, 0, 6),),
    )
    assert other.plan(2, 4) is not plan
    assert other.plan(2, 4).max_seqlens(has_cmp_kv=True) == (6, 6, 3)


def _attention_stub(cls, T, monkeypatch):
    """Keep the real attention state threading, stub only the projections."""
    attn = object.__new__(cls)
    torch.nn.Module.__init__(attn)
    attn.rope = lambda x, positions=None, inverse=False: x
    attn.rope_head_dim = 4
    attn.head_dim = 8
    attn.n_heads = 4
    attn.n_groups = 2
    attn.o_lora_rank = 8
    attn.window_size = 4
    attn.softmax_scale = 0.5
    attn.attn_sink = SimpleNamespace(weight=torch.ones(1, 1))
    attn.wo_a = SimpleNamespace(weight=torch.zeros(1, 8, 16))
    attn.wo_b = lambda o: o
    attn._prepare_qkv = lambda x, positions: (
        torch.zeros(T, 4),
        torch.zeros(T, 2, 4),
        torch.zeros(T, 2, 4),
        torch.zeros(T, 4),
        torch.zeros(T, 4),
    )
    attn._apply_qkv_rope = lambda q_nope, q_rope, kv_nope, kv_rope, positions: (
        torch.zeros(T, 2, 8),
        torch.zeros(T, 8),
    )
    monkeypatch.setattr(
        "torchtitan_ascend.models.deepseek_v4_1.attention.maybe_gather_tp_input",
        lambda self, x: x,
    )
    return attn


def test_packed_swa_forwards_only_metadata(monkeypatch):
    from torchtitan_ascend.models.deepseek_v4_1.attention import Attention
    from torchtitan_ascend.models.deepseek_v4_1.indexer import IndexerFeatures

    metadata = SimpleNamespace(cu_seq_q=torch.tensor([0, 4], dtype=torch.int32))
    calls = []

    def swa(q, kv, sink, **kwargs):
        calls.append(kwargs)
        return q

    attn = _attention_stub(Attention, 4, monkeypatch)
    attn.indexer = attn.compressor = None
    attn.compress_ratio = 0
    attn.inner_attention = swa
    features = IndexerFeatures(
        torch.randn(4, 32, 128), torch.randn(2, 128), torch.randn(4, 32)
    )
    state = dict(
        cmp_k=torch.randn(2, 128),
        idx_k=features.key,
        topk_indices=torch.zeros(4, 2, dtype=torch.int32),
        topk_scores=torch.zeros(4, 2),
        candidates=torch.zeros(4, 2, dtype=torch.bool),
        indexer_features=features,
    )
    out, *returned = attn(torch.randn(4, 2, 8), metadata, torch.arange(4), **state)
    assert out.shape == (4, 8) and torch.isfinite(out).all()
    assert all(x is y for x, y in zip(returned, state.values(), strict=True))
    assert len(calls) == 1 and set(calls[0]) == {"attention_metadata"}
    assert calls[0]["attention_metadata"] is metadata


def test_cp_attention_threads_explicit_features_through_csa_to_loss(
    cp_recipe, monkeypatch
):
    from torchtitan_ascend.models.deepseek_v4_1.cp_attention import CPAttention
    from torchtitan_ascend.models.deepseek_v4_1.indexer import IndexerFeatures
    from torchtitan_ascend.overrides.deepseek_v4_1 import csa, indexer_loss
    from torchtitan_ascend_recipes.models.deepseek_v4_1 import apply_cp_transform

    config = apply_cp_transform(cp_recipe("stripped"))
    inner_cfg = next(
        layer.attention.inner_attention
        for layer in config.model.layers
        if getattr(layer.attention.inner_attention, "compress_ratio", 0) == 2
    )
    layer = csa.npu_csa_with_indexer_kl(inner_cfg).build()
    loss = layer.aux_loss
    T, K = 12, 4
    meta = _meta_mid_doc()

    def banks():
        return {
            i: torch.randn(n, 128, requires_grad=True) for i, n in enumerate((8, 4))
        }

    def features():
        return IndexerFeatures(
            torch.randn(T, 32, 128, requires_grad=True),
            banks(),
            torch.randn(T, 32, requires_grad=True),
        )

    old_features, new_features = features(), features()
    teacher_banks = banks()
    indices = torch.tensor([[0, -1, -1, -1]] * T, dtype=torch.int32)
    scores = torch.zeros(T, K)
    scores[:, 1:] = -torch.inf
    teacher_calls = []

    def fake_teacher(q_THD, cmp_k_SD, *args, **kwargs):
        teacher_calls.append(cmp_k_SD)
        return cmp_k_SD[0].sum() * torch.ones(T, K)

    monkeypatch.setattr(loss, "_local_teacher", fake_teacher)
    monkeypatch.setattr(
        loss, "_logged_kl", lambda p, t, logits, valid: torch.zeros_like(logits)
    )
    monkeypatch.setattr(
        indexer_loss,
        "_indexer_gradient_kernel",
        lambda query, key, weights, *args: (
            torch.ones_like(query),
            torch.ones_like(key),
            torch.ones_like(weights),
        ),
    )
    monkeypatch.setattr(
        layer,
        "_run_local_sparse_attention",
        lambda query, local_key, banks, indices, sink, meta, **kwargs: (
            query,
            torch.zeros(T, 2),
        ),
    )
    attn = _attention_stub(CPAttention, T, monkeypatch)
    attn.inner_attention = layer
    attn.compress_ratio = 2
    attn._run_compressor = lambda x, positions, metadata, cmp_k: (
        teacher_banks,
        None,
    )
    indexer_calls = []

    def fake_indexer(*args, indexer_features, **kwargs):
        indexer_calls.append(indexer_features)
        return new_features.key, indices, scores, None, new_features

    attn.indexer = fake_indexer

    def run():
        return attn(
            torch.randn(T, 2, 8),
            meta,
            torch.arange(T),
            torch.tensor(1.0),
            indexer_features=old_features,
        )

    (
        out,
        out_cmp_k,
        out_idx_k,
        out_indices,
        out_scores,
        out_candidates,
        out_features,
    ) = run()
    assert torch.isfinite(out).all()
    assert indexer_calls == [old_features]
    assert out_cmp_k is teacher_banks
    assert out_idx_k is new_features.key
    assert out_indices is indices and out_scores is scores
    assert out_candidates is None
    assert out_features is new_features and out_features is not old_features
    out.sum().backward()
    assert len(teacher_calls) == 1 and teacher_calls[0] is teacher_banks

    def tensors(f):
        return (f.query, f.weights, *f.key.values())

    assert all(
        x.grad is None for x in (*tensors(old_features), *teacher_banks.values())
    )
    for x in tensors(new_features):
        assert x.grad is not None and x.grad.abs().sum() > 0

    for training, aux in ((False, loss), (True, None)):
        layer.train(training)
        layer.aux_loss = aux
        result = run()
        assert torch.isfinite(result[0]).all() and result[-1] is new_features
        assert len(teacher_calls) == 1


def _engram_hash_state(max_ngram_size):
    from torchtitan_ascend.models.deepseek_v4_1.engram import (
        compute_hash_multipliers,
        NgramHashState,
    )

    config = NgramHashState.Config(
        engram_layer_ids=(1, 14),
        engram_num_embeddings=(),
        engram_max_ngram_size=max_ngram_size,
        engram_vocab_size=1000,
        engram_n_heads=2,
        engram_head_dim=4,
        derive_num_embeddings=True,
    )
    state = config.build()
    state.register_buffer(
        "multipliers", compute_hash_multipliers((1, 14), max_ngram_size, 64)
    )
    state.register_buffer("token_map", torch.arange(64, dtype=torch.int64))
    state.pad_id = 63
    return state


class TestCPMetadataSplit(DTensorTestBase):
    device_type = "cpu"

    @property
    def world_size(self):
        return 2

    @with_comms(backend="gloo")
    def test_metadata_contract(self):
        from torchtitan_ascend.models.deepseek_v4_1.cp_attention import (
            prepare_cp_metadata,
        )
        from torchtitan_ascend.models.deepseek_v4_1.cp_plan import DocumentSegment

        torch.set_num_threads(1)
        mesh = init_device_mesh(
            "cpu", (1, self.world_size, 1), mesh_dim_names=("dp", "cp", "tp")
        )
        with set_current_spmd_mesh(mesh):
            offsets = torch.tensor([0, 3, 8], dtype=torch.int32)
            metadata = VarlenAttentionMetadata(
                cu_seq_q=offsets, cu_seq_k=offsets, max_q=5, max_k=5
            )
            meta = prepare_cp_metadata(metadata, permutation=None)
            expected = {
                0: (DocumentSegment(0, 0, 3), DocumentSegment(1, 0, 1)),
                1: (DocumentSegment(1, 1, 5),),
            }[self.rank]
            assert meta.segments == expected
            assert meta.query_length == 4

            offsets = torch.tensor([0, 3, 7], dtype=torch.int32)
            metadata = VarlenAttentionMetadata(
                cu_seq_q=offsets, cu_seq_k=offsets, max_q=4, max_k=4
            )
            with pytest.raises(ValueError, match="compression LCM"):
                prepare_cp_metadata(metadata, permutation=None, lcm=2)

            from torchtitan.models.common.decoder_sharding import decoder_input_sharding

            from torchtitan_ascend.models.deepseek_v4_1.cp_attention import (
                CPCompressedSparseAttention2,
            )
            from torchtitan_ascend.models.deepseek_v4_1.model import DeepSeekV41Model

            model = object.__new__(DeepSeekV41Model)
            torch.nn.Module.__init__(model)
            model.engram_hash = None
            model.compress_ratios = (2,)
            model.cp_cut_granularity = 8

            def shard(offsets):
                metadata = VarlenAttentionMetadata(
                    cu_seq_q=offsets, cu_seq_k=offsets, max_q=68, max_k=68
                )
                return DeepSeekV41Model._cp_shard(
                    model,
                    {
                        "input": torch.arange(136),
                        "positions": torch.arange(136),
                        "padding_mask": torch.zeros(136, dtype=torch.bool),
                        "attention_metadata": {CPCompressedSparseAttention2: metadata},
                    },
                    input_shardings=decoder_input_sharding(),
                    parallelism_context=None,
                    parallelism=SimpleNamespace(context_parallel_load_balancer=None),
                )

            offsets = torch.tensor([0, 68, 136, 136], dtype=torch.int32)
            sharded = shard(offsets)
            sharded_meta = sharded["attention_metadata"][CPCompressedSparseAttention2]
            assert sharded_meta.cuts() == [0, 64, 136]
            assert sharded["input"].numel() == (64 if self.rank == 0 else 72)
            bad_offsets = torch.tensor([0, 64, 128, 128], dtype=torch.int32)
            with pytest.raises(ValueError, match="input token dimension length"):
                shard(bad_offsets)

    @with_comms(backend="gloo")
    def test_engram_cross_rank_hashes(self):
        from torchtitan.models.common.decoder_sharding import decoder_input_sharding

        from torchtitan_ascend.models.deepseek_v4_1.cp_attention import (
            CPCompressedSparseAttention2,
        )
        from torchtitan_ascend.models.deepseek_v4_1.model import DeepSeekV41Model

        torch.set_num_threads(1)
        mesh = init_device_mesh(
            "cpu", (1, self.world_size, 1), mesh_dim_names=("dp", "cp", "tp")
        )
        model = object.__new__(DeepSeekV41Model)
        torch.nn.Module.__init__(model)
        model.config = SimpleNamespace(vision=None)
        model.compress_ratios = (2,)

        def shard_and_hash(state, tokens, positions, padding, cu):
            model.engram_hash = state
            full, full_mask = model._engram_hashes(tokens, positions, padding)
            max_len = int(cu.diff().max())
            metadata = VarlenAttentionMetadata(
                cu_seq_q=cu, cu_seq_k=cu, max_q=max_len, max_k=max_len
            )
            input_dict = {
                "input": tokens.clone(),
                "positions": positions.clone(),
                "attention_metadata": {CPCompressedSparseAttention2: metadata},
            }
            if padding is not None:
                input_dict["padding_mask"] = padding.clone()
            sharded = DeepSeekV41Model._cp_shard(
                model,
                input_dict,
                input_shardings=decoder_input_sharding(),
                parallelism_context=None,
                parallelism=SimpleNamespace(context_parallel_load_balancer=None),
            )
            meta = sharded["attention_metadata"][CPCompressedSparseAttention2]
            assert meta.cuts() == ([0, 4, 8] if tokens.numel() == 8 else [0, 4, 10])
            meta.plan(2, 4)
            start, stop = meta.cut_points[self.rank], meta.cut_points[self.rank + 1]
            hashes, mask = model._engram_hashes(
                sharded["input"],
                sharded.get("positions"),
                sharded.get("padding_mask"),
                prefix_tokens=sharded.get("engram_prefix_tokens"),
                prefix_positions=sharded.get("engram_prefix_positions"),
                prefix_padding_mask=sharded.get("engram_prefix_padding_mask"),
            )
            assert torch.equal(hashes, full[start:stop])
            if full_mask is not None:
                assert torch.equal(mask, full_mask[start:stop])
            return hashes

        with set_current_spmd_mesh(mesh):
            # Single document, cut inside it, max history 4 catches missing left history.
            state = _engram_hash_state(5)
            tokens = torch.arange(1, 9)
            positions = torch.arange(8)
            shard_and_hash(
                state,
                tokens,
                positions,
                None,
                torch.tensor([0, 8], dtype=torch.int32),
            )

            # Two documents 2+8, cut at 4; rank1 prefix crosses the document boundary.
            state = _engram_hash_state(4)
            tokens = torch.arange(1, 11)
            positions = torch.tensor([0, 1, 0, 1, 2, 3, 4, 5, 6, 7])
            padding = torch.zeros(10, dtype=torch.bool)
            padding[8] = True
            cu = torch.tensor([0, 2, 10], dtype=torch.int32)
            original = shard_and_hash(state, tokens, positions, padding, cu)
            perturbed = tokens.clone()
            perturbed[1] = 50
            changed = shard_and_hash(state, perturbed, positions, padding, cu)
            if self.rank == 1:
                assert torch.equal(original, changed)
            else:
                assert not torch.equal(original, changed)


class TestCPAllGatherKeepAlive(DTensorTestBase):
    device_type = "cpu"

    @property
    def world_size(self):
        return 3

    @with_comms(backend="gloo")
    def test_idle_rank_gather_document_rows_keepalive(self):
        from torchtitan_ascend.models.deepseek_v4_1.cp_attention import (
            gather_document_rows,
        )
        from torchtitan_ascend.models.deepseek_v4_1.cp_plan import (
            DeepSeekV41CPMetadata,
            DocumentSegment,
        )

        torch.set_num_threads(1)
        mesh = init_device_mesh(
            "cpu", (1, self.world_size, 1), mesh_dim_names=("dp", "cp", "tp")
        )
        segments = {
            0: (DocumentSegment(0, 0, 128),),
            1: (DocumentSegment(1, 0, 128),),
            2: (DocumentSegment(1, 128, 256),),
        }[self.rank]
        meta = DeepSeekV41CPMetadata(
            cu_seq_q=torch.tensor([0, 128, 384], dtype=torch.int32),
            boundaries=(0, 128, 384),
            cut_points=(0, 128, 256, 384),
            rank=self.rank,
            size=3,
            segments=segments,
        )
        plan = meta.plan(1, 128)
        doc_id = 0 if self.rank == 0 else 1
        value = {0: 2.0, 1: 1.0, 2: 3.0}[self.rank]
        local = torch.full((128, 512), value, dtype=torch.float16).requires_grad_()
        with set_current_spmd_mesh(mesh):
            out = gather_document_rows({doc_id: local}, plan, compressed=True)[doc_id]
            assert out.shape[0] == (128 if self.rank < 2 else 256)
            assert torch.isfinite(out).all()
            if self.rank == 2:
                assert out[0, 0].item() == 1.0 and out[-1, 0].item() == 3.0
            loss = out[0, 0] if self.rank == 2 else out[0, 0] * 0.0
            loss.backward()
        assert local.grad is not None
        expected = 1.0 if self.rank == 1 else 0.0
        assert local.grad.abs().sum().item() == expected
        if self.rank == 1:
            assert local.grad[0, 0].item() == 1.0
