# SPDX-License-Identifier: BSD-3-Clause
"""SparseFlashMla CSA2 numerics on NPU against the dense attention reference.

The kernel call ABI, validation and override derivation are checked on CPU in
``tests/torchtitan-ascend/unit_tests/cpu/models/deepseek_v4_1/test_csa_override.py``.
"""

from dataclasses import replace

import pytest
import torch

from torchtitan.config import derive
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.common.attention import VarlenAttentionMetadata

from torchtitan_ascend.models.deepseek_v4_1 import build_model_config
from torchtitan_ascend.overrides.deepseek_v4_1 import csa


def _selection(lengths, ratio):
    width = max(lengths) // ratio
    rows = []
    for length in lengths:
        for position in range(length):
            visible = (position + 1) // ratio
            row = list(range(min(visible, width)))
            rows.append(row + [-1] * (width - len(row)))
    return torch.tensor(rows, dtype=torch.int32)


def _dense_reference(
    query, original, compressed, indices, sink, lengths, ratio, window
):
    outputs = []
    lses = []
    query_start = compressed_start = 0
    scale = query.size(-1) ** -0.5
    for length in lengths:
        query_stop = query_start + length
        compressed_stop = compressed_start + length // ratio
        q = query[query_start:query_stop].float()
        kv = original[query_start:query_stop].float()
        cmp_kv = compressed[compressed_start:compressed_stop].float()
        selected = indices[query_start:query_stop]
        positions = torch.arange(length)
        raw_indices = positions[:, None] - window + 1 + torch.arange(window)
        raw_valid = raw_indices >= 0
        raw_values = kv[raw_indices.clamp_min(0)]
        cmp_valid = selected >= 0
        cmp_values = (
            cmp_kv[selected.clamp_min(0)]
            if cmp_kv.size(0)
            else cmp_kv.new_zeros(length, selected.size(1), query.size(-1))
        )
        values = torch.cat((raw_values, cmp_values), dim=1)
        logits = torch.einsum("thd,tkd->thk", q, values) * scale
        valid = torch.cat((raw_valid, cmp_valid), dim=1)
        logits = logits.masked_fill(~valid[:, None], -torch.inf)
        sink_logits = sink.float().view(1, -1, 1).expand(length, -1, -1)
        logits = torch.cat((logits, sink_logits), dim=-1)
        lses.append(logits.logsumexp(dim=-1))
        probabilities = logits.softmax(dim=-1)[..., :-1]
        outputs.append(torch.einsum("thk,tkd->thd", probabilities, values))
        query_start = query_stop
        compressed_start = compressed_stop
    return torch.cat(outputs), torch.cat(lses)


@pytest.mark.npu
@pytest.mark.parametrize(("ratio", "lengths"), [(1, (5, 3)), (2, (5, 3)), (2, (5, 1))])
def test_packed_attention_matches_dense_output_lse_and_gradients(ratio, lengths):
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("requires one visible Ascend NPU and SparseFlashMla")
    from torchtitan_ascend.device import get_device_name

    torch.manual_seed(17)
    tokens = sum(lengths)
    compressed_length = sum(length // ratio for length in lengths)
    indices = _selection(lengths, ratio)
    boundaries = [0]
    compressed_boundaries = [0]
    for length in lengths:
        boundaries.append(boundaries[-1] + length)
        compressed_boundaries.append(compressed_boundaries[-1] + length // ratio)
    cu = torch.tensor(boundaries, dtype=torch.int32)
    cu_cmp = torch.tensor(compressed_boundaries, dtype=torch.int32)
    cpu_inputs = [
        torch.randn(tokens, 2, 512).bfloat16(),
        torch.randn(tokens, 512).bfloat16(),
        torch.randn(compressed_length, 512).bfloat16(),
        torch.randn(2).float(),
    ]
    npu_inputs = [value.detach().npu().requires_grad_() for value in cpu_inputs]
    ref_inputs = [value.detach().cpu().float().requires_grad_() for value in cpu_inputs]
    name = get_device_name().upper().replace("-", "").replace(" ", "")
    if not name.startswith("ASCEND950"):
        pytest.skip("requires Ascend950 SparseFlashMla metadata")
    legacy_residual = ratio == 1 and any(
        model in name for model in ("ASCEND910B", "ASCEND910C", "ASCEND910_93")
    )

    output, lse = csa._sparse_flash_mla(
        *npu_inputs[:3],
        indices.npu(),
        npu_inputs[3],
        512**-0.5,
        ratio,
        3,
        cu.npu(),
        cu_cmp.npu(),
        legacy_residual,
    )
    ref_output, ref_lse = _dense_reference(
        *ref_inputs[:3],
        indices,
        ref_inputs[3],
        lengths,
        ratio,
        3,
    )
    torch.testing.assert_close(output.cpu().float(), ref_output, atol=0.03, rtol=0.03)
    torch.testing.assert_close(lse.cpu(), ref_lse, atol=5e-3, rtol=5e-3)

    grad_output = torch.randn(tokens, 2, 512).bfloat16()
    gradients = torch.autograd.grad(output, npu_inputs, grad_output.npu())
    ref_gradients = torch.autograd.grad(ref_output, ref_inputs, grad_output.float())
    for actual, expected in zip(gradients, ref_gradients, strict=True):
        tolerance = 5e-3 if actual.dtype == torch.float32 else 0.25
        torch.testing.assert_close(
            actual.cpu().float(), expected, atol=tolerance, rtol=0.02
        )


@pytest.mark.npu
@pytest.mark.parametrize("ratio", [1, 2])
def test_reference_and_fused_sparse_indexer_loss_gradients_match(ratio):
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("requires one visible Ascend NPU and SparseFlashMla")
    from torchtitan_ascend.device import get_device_name

    if not get_device_name().startswith("Ascend950"):
        pytest.skip("requires Ascend950 SparseFlashMla metadata")
    torch.manual_seed(23)
    lengths = (5, 3)
    model = build_model_config(
        "deepseek_v4_1_stripped",
        seq_len=16,
        parallelism=ParallelismConfig(),
    )
    layer = model.layers[0 if ratio == 2 else 1].attention.inner_attention
    layer = replace(layer, aux_loss=replace(layer.aux_loss, num_heads=2))
    reference = layer.build().npu()
    # Derive the Ascend CSA2 directly, retaining the reference aux loss.
    fused = derive(layer, csa.AscendCompressedSparseAttention2.Config).build().npu()
    reference.train()
    fused.train()
    tokens = sum(lengths)
    compressed_length = sum(length // ratio for length in lengths)
    indices = _selection(lengths, ratio)
    cpu_inputs = [
        torch.randn(tokens, 2, 512).bfloat16(),
        torch.randn(tokens, 512).bfloat16(),
        torch.randn(compressed_length, 512).bfloat16(),
        torch.randn(2).float(),
    ]
    scores = torch.randn(tokens, indices.size(1)).masked_fill(indices < 0, -torch.inf)
    metadata_args = (
        torch.tensor([0, 5, 8], dtype=torch.int32),
        torch.tensor([0, 5, 8], dtype=torch.int32),
        5,
        5,
    )
    metadata = VarlenAttentionMetadata(
        *(
            value.npu() if isinstance(value, torch.Tensor) else value
            for value in metadata_args
        )
    )
    padding = torch.zeros(tokens, dtype=torch.bool).npu()
    denominator = torch.tensor(float(tokens)).npu()
    outputs = []
    gradients = []
    for module in (reference, fused):
        inputs = [value.detach().npu().requires_grad_() for value in cpu_inputs]
        score = scores.detach().npu().requires_grad_()
        output = module(
            *inputs[:3],
            indices.npu(),
            score,
            inputs[3],
            attention_metadata=metadata,
            aux_loss_denominator=denominator,
            padding_mask_T=padding,
        )
        grad_output = torch.ones_like(output)
        grads = torch.autograd.grad(output, (*inputs, score), grad_output)
        outputs.append(output.cpu())
        gradients.append([value.cpu() for value in grads])
    torch.testing.assert_close(
        outputs[1].float(), outputs[0].float(), atol=0.03, rtol=0.03
    )
    for actual, expected in zip(gradients[1], gradients[0], strict=True):
        tolerance = 2e-5 if actual.dtype == torch.float32 and actual.ndim == 2 else 5e-3
        if actual.dtype == torch.bfloat16:
            tolerance = 0.25
        torch.testing.assert_close(
            actual.float(), expected.float(), atol=tolerance, rtol=0.02
        )
