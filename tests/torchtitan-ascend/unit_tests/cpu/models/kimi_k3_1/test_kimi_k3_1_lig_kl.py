# SPDX-License-Identifier: BSD-3-Clause
"""Check Kimi fused indexer KL configuration and activation retention on CPU."""

import sys
from dataclasses import replace
from types import ModuleType

import pytest
import torch
import torch_remat as remat
from torchtitan.config.parallelism import ParallelismConfig


def test_lig_kl_requires_unweighted_teacher():
    from torchtitan_ascend.models.kimi_k3_1 import build_model_config
    from torchtitan_ascend.overrides.kimi_k3_1.lig_kl import npu_lig_kl

    model = build_model_config(
        "debugmodel", seq_len=1152, parallelism=ParallelismConfig(), multimodal=True
    )
    attention = model.layers[3].attention.inner_attention
    with pytest.raises(ValueError, match="unweighted"):
        npu_lig_kl(
            replace(attention, aux_loss=replace(attention.aux_loss, mass_weighted=True))
        )
    fused = npu_lig_kl(attention)
    assert fused.aux_loss.coeff == attention.aux_loss.coeff == 0.01


@pytest.mark.parametrize("save_kl", [False, True])
def test_indexer_kl_retention_preserves_gradients_and_single_metric(
    monkeypatch, save_kl
):
    """Keep eager gradients and inject the metric once under SAVE or RECOMPUTE."""
    from torchtitan.models.base.module import Module
    from torchtitan.models.common.attention import VarlenAttentionMetadata
    from torchtitan.models.common.aux_loss import AuxLoss

    from torchtitan_ascend.models.kimi_k3_1.dsa import IndexerFeatures
    from torchtitan_ascend.overrides.kimi_k3_1.lig_kl import AscendLIGAttention

    monkeypatch.setattr(
        torch.utils.checkpoint.DefaultDeviceType, "_default_device_type", "cpu"
    )
    calls = []

    def kernel(q, k, qi, ki, weights, indices, maximum, total, scale, **kwargs):
        calls.append(None)
        return qi * 2, ki * 3, weights * 4, qi.square().sum().reshape(1)

    backend = ModuleType("torch_npu")
    monkeypatch.setitem(sys.modules, "torch_npu", backend)
    monkeypatch.setattr(
        backend, "npu_sparse_lightning_indexer_grad_kl_loss", kernel, raising=False
    )

    def build():
        # Exercise the actual methods without constructing device-only SFA.
        attention = AscendLIGAttention.__new__(AscendLIGAttention)
        Module.__init__(attention)
        attention.num_heads = 2
        attention.num_kernel_heads = 32
        attention.kv_lora_rank = 2
        attention.qk_rope_head_dim = 2
        attention.softmax_scale = 0.5
        attention.aux_loss = AuxLoss.Config(coeff=0.01).build()
        attention.configure_remat_regions(["indexer_kl"] if save_kl else [])
        return attention

    torch.manual_seed(42)
    data = [
        torch.randn(shape)
        for shape in [(4, 2, 4), (4, 4), (4, 2), (4, 2, 2), (4, 2), (4, 2), (4, 1)]
    ]
    indices = torch.tensor([[0, -1], [0, 1], [2, -1], [-1, -1]])
    padding = torch.tensor([False, False, False, True])
    offsets = torch.tensor([0, 2, 4], dtype=torch.int32)
    metadata = VarlenAttentionMetadata(
        cu_seq_q=offsets, cu_seq_k=offsets, max_q=2, max_k=2
    )
    results = []
    for checkpointed in [False, True]:
        module = build()
        values = [x.clone().requires_grad_() for x in data]

        def forward(q, k, lse, qi, ki, weights, carrier):
            out = module._apply_aux_loss(
                q,
                k,
                indices,
                None,
                lse,
                carrier=carrier,
                denominator=torch.tensor(12),
                padding_mask_T=padding,
                attention_metadata=metadata,
                indexer_features=IndexerFeatures(qi, ki, weights),
            )
            return out.square()

        calls.clear()
        run = (
            remat.checkpoint(region_name="attention")(forward)
            if checkpointed
            else forward
        )
        output = run(*values)
        metric_before = module.aux_loss.instance_acc.clone()
        output.sum().backward()
        torch.testing.assert_close(
            module.aux_loss.instance_acc, metric_before, rtol=0, atol=0
        )
        assert all(values[i].grad is None for i in range(3))
        assert len(calls) == (2 if checkpointed and not save_kl else 1)
        results.append((output, [v.grad for v in values[3:]], metric_before))
    torch.testing.assert_close(results[0][0], results[1][0], rtol=0, atol=0)
    torch.testing.assert_close(results[0][2], results[1][2], rtol=0, atol=0)
    for expected, actual in zip(results[0][1], results[1][1], strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
