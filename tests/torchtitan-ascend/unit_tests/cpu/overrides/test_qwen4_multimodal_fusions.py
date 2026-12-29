# SPDX-License-Identifier: BSD-3-Clause
"""CPU checks for the fixed-layout Qwen4 multimodal training adapters."""
import sys
from contextlib import contextmanager
from copy import copy
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
from torchtitan.config import Function
from torchtitan.config.override import _REGISTRY, apply_overrides
from torchtitan.models.common.attention.gdn import GDN
from torchtitan.models.common.attn_gym import lightning_indexer

from torchtitan_ascend.config.override_utils import add_override
from torchtitan_ascend.models.qwen3_8_flash_next.attention import (
    QSAAttention,
    QSAIndexer,
)
from torchtitan_ascend.models.qwen3_8_flash_next.embedding import (
    ple_convolution,
    PLELayer,
)
from torchtitan_ascend.models.qwen3_8_flash_next.residual import add_residuals
from torchtitan_ascend.overrides.common.attention import gdn
from torchtitan_ascend.overrides.common.gmm import weight_grad
from torchtitan_ascend.overrides.common.linear.grouped_linear import (
    AscendGroupedLinear,
    npu_grouped_linear,
)
from torchtitan_ascend.overrides.qwen4 import fusion, host_ple, layers, qsa
from torchtitan_ascend_recipes.models.qwen4 import (
    apply_multimodal_fusions,
    qwen4_35b_a3b,
    qwen4_35b_a3b_mm,
)


requires_qwen4_multimodal = pytest.mark.skip(
    reason="TorchTitan 0.5: Qwen4 requires the separate multimodal model config"
)


@contextmanager
def _npu_imports():
    # Isolate both the NPU imports and the factories they register on import.
    backend = SimpleNamespace(npu_swiglu=None)
    with patch.dict(sys.modules, torch_npu=backend), patch.dict(_REGISTRY):
        yield


@pytest.mark.parametrize("use_default, seq_len", [(True, 4096), (False, 8192)])
@requires_qwen4_multimodal
def test_fusion_preserves_shared_config_and_overrides(use_default, seq_len):
    base = qwen4_35b_a3b_mm(seq_len=seq_len)
    options = {}
    if not use_default:
        add_override(base, npu_grouped_linear, kwargs={"direct_weight_grad": False})
        options = dict(
            gdn="turbo", qsa_indexer="triton", qhc="triton", residual_injection="mlp"
        )
    original = list(base.override.imports)
    cfg = copy(base)
    with _npu_imports():
        apply_multimodal_fusions(cfg, **options)
        assert not list(cfg.model.traverse(gdn.AscendFusedQKVGDN.Config))
        assert all(
            c.index_kernel is None for _, c, *_ in cfg.model.traverse(QSAIndexer.Config)
        )
        apply_overrides(cfg.override, cfg)
    assert base.override.imports == original
    assert not isinstance(base.model, fusion.AscendQwen4Model.Config)
    assert all(
        c.index_kernel is None for _, c, *_ in base.model.traverse(QSAIndexer.Config)
    )
    linears = list(cfg.model.traverse(AscendGroupedLinear.Config))
    assert len(linears) == 80
    assert all(layer.direct_weight_grad == use_default for _, layer, *_ in linears)
    assert isinstance(cfg.loss.loss_fn, fusion.AscendChunkCrossEntropy.Config)
    gdns = list(cfg.model.traverse(gdn.AscendFusedQKVGDN.Config))
    kernel = gdn.AscendGDNKernel if use_default else gdn.AscendBSNDGDNKernel
    assert len(gdns) == 30
    assert all(type(c.inner_attention.kernel) is kernel.Config for _, c, *_ in gdns)
    assert all(c.seq_len == seq_len for _, c, *_ in gdns)
    attentions = list(cfg.model.traverse(QSAAttention.Config))
    assert len(attentions) == 10
    for _, attn, *_ in attentions:
        index = attn.indexer.index_kernel.fn
        assert index.keywords["seq_len"] == seq_len
        assert (index.keywords["select"] is qsa.lightning) == use_default
        assert isinstance(attn.inner_attention.attention_impl, Function.Config)
        assert attn.inner_attention.indexer_loss is not None
    assert cfg.model.hyper_connection_mixer.triton_mix != use_default
    for layer in cfg.model.layers:
        attn_update = layer.attn_hyper_connection.residual_update.fn
        assert (attn_update is not add_residuals) == use_default
        assert layer.mlp_hyper_connection.residual_update.fn is not add_residuals
    assert len(list(cfg.model.traverse(layers.AscendOffsetRMSNorm.Config))) == 40
    residuals = list(cfg.model.traverse(layers.AscendGatedResidual.Config))
    assert len(residuals) == 81
    assert all(c.seq_len == seq_len for _, c, *_ in residuals)
    ((_, ple, *_),) = cfg.model.traverse(PLELayer.Config)
    assert ple.convolution.fn.keywords["seq_len"] == seq_len
    assert len(list(cfg.model.traverse(host_ple.HostNGramTable.Config))) == 1
    assert len(list(cfg.model.traverse(layers.AscendGroupedOffsetRMSNorm.Config))) == 3


@requires_qwen4_multimodal
def test_reject_text_and_unsupported_training_config():
    with pytest.raises(ValueError, match="35B-A3B_mm"):
        apply_multimodal_fusions(qwen4_35b_a3b())
    cfg = qwen4_35b_a3b_mm()
    cfg.training.max_context_length //= 2
    with pytest.raises(ValueError, match="sequence lengths"):
        apply_multimodal_fusions(cfg)
    cfg.training.max_context_length = cfg.model.max_context_length
    cfg.parallelism.context_parallel_degree = 2
    with pytest.raises(ValueError, match="CP1"):
        apply_multimodal_fusions(cfg)
    assert not isinstance(cfg.model, fusion.AscendQwen4Model.Config)


@requires_qwen4_multimodal
def test_component_overrides_check_geometry():
    model = qwen4_35b_a3b_mm().model
    _, attention, *_ = next(model.traverse(GDN.Config))
    attention.in_proj_q.bias = True
    with pytest.raises(ValueError, match="bias-free QKV"):
        fusion.npu_qwen4_gdn(attention, seq_len=model.max_context_length)
    _, attention, *_ = next(model.traverse(QSAAttention.Config))
    with pytest.raises(ValueError, match="compress_ratio"):
        qsa.npu_qsa(attention, seq_len=model.max_context_length - 1)
    attention.indexer.token_budget //= 2
    fused = qsa.npu_qsa(attention, seq_len=attention.indexer.token_budget)
    assert (
        fused.inner_attention.attention_impl.fn.keywords["budget"]
        == attention.indexer.token_budget
    )


def test_gdn_rejects_cu_seqlens_in_bnsd(monkeypatch):
    monkeypatch.setitem(sys.modules, "fla_npu", SimpleNamespace())
    with patch.object(gdn, "require_device"):
        kernel = gdn.AscendGDNKernel.Config().build()
    x = torch.empty(1, 2, 8, 4)
    gate = torch.empty(1, 8, 2)
    offsets = torch.tensor([0, 3, 8], dtype=torch.int32)
    with pytest.raises(ValueError, match="cu_seqlens"):
        kernel(x, x, x, gate, gate, head_first=True, cu_seqlens=offsets)


@requires_qwen4_multimodal
def test_chunked_cross_entropy(monkeypatch):
    def cce(hidden, weight, labels, *, vt, ignore_index, store_logits):
        assert vt == 8 and not store_logits
        return F.cross_entropy(
            F.linear(hidden, weight).float(),
            labels,
            ignore_index=ignore_index,
            reduction="sum",
        )

    monkeypatch.setitem(
        sys.modules,
        "fsdp_turbo.memory.chunk_loss.chunkloss_cce_fused",
        SimpleNamespace(chunk_loss_cce_fused=cce),
    )
    cfg = qwen4_35b_a3b_mm()
    cfg.model.lm_head.in_features = 8
    cfg.model.lm_head.out_features = cfg.loss.loss_fn.global_vocab_size = 16
    cfg.model.lm_head.inplace_wgrad_accum = False
    cfg.loss.num_chunks = 2
    head, loss = fusion.chunked_cross_entropy(cfg.model, cfg.loss)
    assert (loss.loss_fn.vt, loss.loss_fn.store_logits) == (8192, True)
    loss.loss_fn.vt, loss.loss_fn.store_logits = 8, False
    native = cfg.model.lm_head.build().bfloat16()
    fused = head.build().bfloat16()
    fused.load_state_dict(native.state_dict())
    x = torch.randn(8, 8, dtype=torch.bfloat16)
    labels = torch.tensor([1, 0, 2, 3, -100, 4, 5, 6])

    def step(module, config):
        hidden = x.detach().requires_grad_()
        fn = config.build()
        fn.set_lm_head(module)
        value, _ = fn(hidden, labels, torch.tensor(7))
        value.backward()
        return value, hidden.grad, module.weight.grad

    torch.testing.assert_close(step(fused, loss), step(native, cfg.loss))


@requires_qwen4_multimodal
def test_text_and_multimodal_positions():
    cfg = qwen4_35b_a3b_mm(seq_len=16)
    with _npu_imports(), patch.dict(
        sys.modules, fla_npu=SimpleNamespace()
    ), patch.object(gdn, "require_device"), patch.object(fusion, "require_device"):
        apply_multimodal_fusions(cfg)
        apply_overrides(cfg.override, cfg)
        with torch.device("meta"):
            model = cfg.model.build()
    rope = model.layers[model._rope_layer].attention.rope
    rope.init_states(buffer_device=torch.device("cpu"))
    x = torch.empty(16, 4)
    pos = torch.arange(16)
    grid = pos[:, None].expand(-1, 3)
    with patch.object(fusion.Qwen38FlashNextModel, "_forward_streams") as forward:
        model._forward_streams(x, pos, None)
        assert forward.call_args.args[1] is pos
        model._forward_streams(x, grid, None)
        torch.testing.assert_close(
            forward.call_args.args[1], rope._compute_mrope_cache(grid)
        )
        with pytest.raises(ValueError, match="position IDs"):
            model._forward_streams(x, pos[:, None], None)


def test_reject_packing_and_non_suffix_padding():
    seq_len = 16
    pos = torch.arange(seq_len).repeat(2)
    pad = pos >= 8
    qsa.validate_documents(pos, seq_len=seq_len, padding_mask=pad)
    with pytest.raises(ValueError, match="flattened"):
        qsa.validate_documents(pos[:-1], seq_len=seq_len, padding_mask=None)
    pos[pad] = torch.arange(8).repeat(2)
    qsa.validate_documents(pos, seq_len=seq_len, padding_mask=pad)
    pad[10] = False
    with pytest.raises(RuntimeError, match="right padding"):
        qsa.validate_documents(pos, seq_len=seq_len, padding_mask=pad)
    pad[10] = True
    pos[3] = 0
    with pytest.raises(RuntimeError, match="one document"):
        qsa.validate_documents(pos, seq_len=seq_len, padding_mask=pad)


def test_lightning_when_all_blocks_fit():
    query = torch.empty(1, 8, 1, 128)
    key = torch.empty(1, 2, 128)
    blocks = qsa.lightning(query, key, topk=2, ratio=4)
    assert blocks[0].tolist() == [[-1, -1]] * 3 + [[0, -1]] * 4 + [[0, 1]]


@pytest.mark.parametrize("lengths", [(7, 15), (2, 7), (2, 3)])
@requires_qwen4_multimodal
def test_qsa_packed_indices_and_scores_match_native(lengths):
    def select(q, k, *, topk, ratio):
        # Reverse the selection to exercise the ordering of both IDs and scores.
        return lightning_indexer(
            q,
            k,
            q.new_ones(q.shape[:-1]),
            topk,
            compress_ratio=ratio,
            causal=True,
            impl="reference",
        ).flip(-1)

    torch.manual_seed(12)
    seq_len = 16
    model = qwen4_35b_a3b_mm(seq_len=seq_len).model
    _, attention, *_ = next(model.traverse(QSAAttention.Config))
    attention.indexer.token_budget = 8
    attention.indexer.chunk_size = 5
    attention.indexer.index_qk_proj.in_features = 8
    indexer = attention.indexer.build()
    indexer.init_states()
    positions = torch.arange(seq_len).repeat(2)
    pad = positions >= torch.tensor(lengths).repeat_interleave(seq_len)
    positions[pad] = 0
    x = torch.randn(positions.numel(), 8, requires_grad=True)
    kwargs = dict(
        positions=positions, document_positions_T=positions, padding_mask_T=pad
    )
    expected, scores = indexer(x, **kwargs)
    with patch.object(qsa, "lightning", select):
        fused = qsa.npu_qsa(attention, seq_len=seq_len)
    indexer.index_kernel = fused.indexer.index_kernel.build()
    actual, logits = indexer(x, **kwargs)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(logits, scores)
    torch.testing.assert_close(
        torch.autograd.grad(logits.sum(), x), torch.autograd.grad(scores.sum(), x)
    )
    blocks = qsa._mask_blocks(actual, seq_len=seq_len, budget=8, ratio=4)
    assert blocks.shape == (2, 5, 2)
    assert (blocks[0] == -1).all()
    if lengths[1] == 15:
        torch.testing.assert_close(
            blocks[1, 0] * 4 + seq_len, expected[seq_len + 11, :8:4]
        )
    else:
        assert (blocks[1] == -1).all()


def test_residual_injection_preserves_streams(monkeypatch):
    def post(residual, mix, update, write):
        assert mix is None and write.dtype == torch.float32
        return residual + update.unsqueeze(-2) * write.unsqueeze(-1)

    seq_len = 16
    x = torch.randn(2 * seq_len, 8)
    delta = torch.randn(2 * seq_len, 2)
    gates = torch.randn(2 * seq_len, 4, dtype=torch.bfloat16)
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu_mhc_post=post))
    out = layers.update_residuals(delta, x, gates, seq_len=seq_len)
    torch.testing.assert_close(out, add_residuals(delta, x, gates))


def test_dilated_ple_respects_document_boundaries():
    def causal(seq, weight, offsets, **kwargs):
        x = seq.view(-1, offsets[1], 2).transpose(1, 2)
        y = F.silu(F.conv1d(F.pad(x, (3, 0)), weight, groups=2))
        return y.transpose(1, 2).reshape_as(seq)

    seq_len = 16
    positions = torch.arange(seq_len).repeat(2)
    x = torch.randn(positions.numel(), 2, requires_grad=True)
    conv = torch.nn.Conv1d(2, 2, 4, groups=2, bias=False)
    with patch.object(layers, "causal_conv1d", causal):
        actual = layers.ple_convolution(
            x, conv.weight, positions, dilation=3, seq_len=seq_len
        )
    expected = ple_convolution(x, conv.weight, positions, dilation=3)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), (x, conv.weight)),
        torch.autograd.grad(expected.sum(), (x, conv.weight)),
        atol=5e-5,
        rtol=1e-4,
    )


@pytest.mark.parametrize("direct", [False, True])
def test_grouped_weight_gradient_layout(direct, monkeypatch):
    # Include an empty expert and unequal input and output widths.
    x_RI, dy_RO = torch.randn(5, 3), torch.randn(5, 7)
    ends = torch.tensor([2, 2, 5])
    spans = ((0, 2), (2, 2), (2, 5))

    def grouped_mm(left, right, *, group_list, **kwargs):
        assert torch.equal(group_list, ends)
        assert kwargs["group_type"] == 2 and kwargs["split_item"] == 3
        return [torch.stack([left[0][:, i:j] @ right[0][i:j] for i, j in spans])]

    ops = SimpleNamespace(npu_grouped_matmul=grouped_mm)
    monkeypatch.setitem(sys.modules, "torch_npu", ops)
    actual = weight_grad(dy_RO, x_RI, ends, direct=direct)
    ref = torch.stack([dy_RO[i:j].T @ x_RI[i:j] for i, j in spans])
    torch.testing.assert_close(actual, ref)
    if direct:
        assert actual.is_contiguous()
