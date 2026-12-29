# SPDX-License-Identifier: BSD-3-Clause
"""Packed DSA context parallelism on CPU with Gloo."""

import unittest

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.testing._internal.distributed._tensor.common_dtensor import (
    DTensorTestBase,
    with_comms,
)
from torchtitan.distributed.spmd_types import set_current_spmd_mesh
from torchtitan.models.common.attention import VarlenAttentionMetadata


def _attention_config(*, cp):
    from torchtitan.config.transform import convert_config_type
    from torchtitan.models.kimi_k3.flavors import _mla_config

    from torchtitan_ascend.models.kimi_k3_1.flavors import _make_dsa_config
    from torchtitan_ascend.overrides.kimi_k3_1.dsa_cp import (
        AllGatherDSAIndexer,
        AllToAllVDSALatentAttention,
    )

    mla = _mla_config(
        dim=12,
        num_heads=3,
        q_lora_rank=8,
        kv_lora_rank=6,
        qk_nope_head_dim=4,
        qk_rope_head_dim=2,
        v_head_dim=4,
        attn_backend="varlen",
        enable_sp=False,
    )
    attention = _make_dsa_config(mla, num_index_heads=2, index_head_dim=4, index_topk=8)
    attention.inner_attention.aux_loss.coeff = 0.03
    if cp:
        attention.inner_attention = convert_config_type(
            attention.inner_attention, AllToAllVDSALatentAttention
        )
        attention.indexer = convert_config_type(attention.indexer, AllGatherDSAIndexer)
    return attention


def test_stable_topk_across_compact_key_windows():
    from torchtitan_ascend.models.kimi_k3_1.dsa import select_topk

    eps = torch.finfo(torch.float32).eps
    keys = torch.tensor([9.0, 1.0, 1.0 + eps, 1.0, 1.0, 0.0, -0.0, 9.0])[:, None]
    queries = torch.ones(2, 1, 1)
    weights = torch.tensor([[1.0], [-1.0]])
    metadata = VarlenAttentionMetadata(
        cu_seq_q=torch.tensor([0, 0, 2, 2], dtype=torch.int32),
        cu_seq_k=torch.tensor([0, 1, 7, 8], dtype=torch.int32),
        max_q=2,
        max_k=6,
    )
    for start, stop, offsets in ((0, 8, metadata), (1, 7, None)):
        indices, scores = select_topk(
            queries,
            keys[start:stop],
            weights,
            top_k=3,
            attention_metadata=offsets,
            padding_mask_T=None,
            return_scores=True,
            query_offset=5 - start,
        )
        assert (indices + start).tolist() == [[2, 1, 3], [5, 6, 1]]
        torch.testing.assert_close(
            scores, torch.tensor([[1.0 + eps, 1, 1], [0, 0, -1]])
        )


class TestDSAContextParallel(DTensorTestBase):
    device_type = "cpu"

    @property
    def world_size(self):
        return 2

    @unittest.skip(
        "TorchTitan 0.5: sparse indexer loss requires compressed attention metadata"
    )
    @with_comms(backend="gloo")
    def test_context_shard_gradients(self):
        from torchtitan_ascend import setup

        setup()
        from torchtitan_ascend.overrides.kimi_k3_1.dsa_cp import (
            AllToAllVDSALatentAttention,
        )

        torch.set_num_threads(1)
        torch.manual_seed(42)
        device = torch.device("cpu")
        dtype = torch.float32
        boundaries, padding = [0, 3, 17, 24], 17
        reference = _attention_config(cp=False).build()
        config = _attention_config(cp=True)
        local = config.build()
        local.load_state_dict(reference.state_dict())
        tokens = boundaries[-1]
        x = torch.randn(tokens, 12).to(device=device, dtype=dtype).requires_grad_()
        gradient = torch.randn(tokens, 12).to(device=device, dtype=dtype)
        mask = torch.arange(tokens, device=device) >= padding
        positions = torch.cat(
            [torch.arange(b - a) for a, b in zip(boundaries, boundaries[1:])]
        )
        build_metadata = config.inner_attention.build_attention_metadata
        with self.assertRaisesRegex(RuntimeError, "document-aligned padding"):
            build_metadata(positions, padding_mask=torch.arange(tokens) >= tokens // 2)
        packed = build_metadata(positions, padding_mask=mask)
        offsets = torch.tensor(boundaries, dtype=torch.int32, device=device)
        maximum = max(b - a for a, b in zip(boundaries, boundaries[1:]))
        metadata = VarlenAttentionMetadata(offsets, offsets, maximum, maximum)
        denominator = torch.tensor(float(max(1, padding)), device=device)
        selected = {}

        def capture_indices(module, args, kwargs):
            selected[module] = kwargs["topk_indices_TK"].detach()

        for model in (reference, local):
            model.inner_attention.register_forward_pre_hook(
                capture_indices, with_kwargs=True
            )
        expected = reference(
            x, metadata, padding_mask_T=mask, aux_loss_denominator=denominator
        )
        (expected * gradient).sum().backward()
        size = tokens // self.world_size
        start, end = self.rank * size, (self.rank + 1) * size
        local_x = x.detach()[start:end].clone().requires_grad_()
        mesh = init_device_mesh(
            "cpu", (1, self.world_size, 1), mesh_dim_names=("dp", "cp", "tp")
        )
        with set_current_spmd_mesh(mesh):
            cp_metadata = AllToAllVDSALatentAttention.prepare_cp_metadata(
                packed, permutation=None
            )
            actual = local(
                local_x,
                cp_metadata,
                padding_mask_T=mask[start:end],
                aux_loss_denominator=denominator,
            )
            (actual * gradient[start:end]).sum().backward()
        rtol, atol = (3e-5, 3e-6)
        # Convert CP-local packed indices to the reference coordinate system.
        indices = selected[local.inner_attention]
        global_indices = torch.where(
            indices >= 0, indices + cp_metadata.key_start, indices
        )
        expected_indices = selected[reference.inner_attention][start:end]
        torch.testing.assert_close(
            global_indices.sort().values, expected_indices.sort().values
        )
        torch.testing.assert_close(actual, expected[start:end], rtol=rtol, atol=atol)
        torch.testing.assert_close(
            local_x.grad, x.grad[start:end], rtol=rtol, atol=atol
        )
        for (name, parameter), (ref_name, ref_parameter) in zip(
            local.named_parameters(), reference.named_parameters(), strict=True
        ):
            assert name == ref_name
            if ref_parameter.grad is None:
                assert parameter.grad is None
                continue
            assert parameter.grad is not None, name
            reduced = parameter.grad.float()
            dist.all_reduce(reduced)
            target = ref_parameter.grad.float()
            torch.testing.assert_close(reduced, target, rtol=rtol, atol=atol, msg=name)
        metric = local.inner_attention.aux_loss.instance_acc.clone()
        dist.all_reduce(metric)
        torch.testing.assert_close(
            metric,
            reference.inner_attention.aux_loss.instance_acc,
            rtol=rtol,
            atol=atol,
        )


def test_dsa_cp_transform_wires_fused_attention_and_indexer():
    from torchtitan.config import apply_overrides

    from torchtitan_ascend.models.kimi_k3_1.dsa import KimiDSAAttention
    from torchtitan_ascend.overrides.kimi_k3_1.dsa_cp import (
        AscendCPIndexer,
        AscendCPLIGAttention,
    )
    from torchtitan_ascend_recipes.models.kimi_k3_1 import (
        apply_cp_transform,
        kimi_k3_1_23B_npu,
    )

    config = kimi_k3_1_23B_npu(seq_len=128)
    config.parallelism.context_parallel_degree = 2
    apply_cp_transform(config)
    apply_overrides(config.override, config)
    sparse = [
        layer.attention
        for layer in config.model.layers
        if isinstance(layer.attention, KimiDSAAttention.Config)
    ]
    assert sparse
    for attention in sparse:
        assert isinstance(attention.inner_attention, AscendCPLIGAttention.Config)
        assert isinstance(attention.indexer, AscendCPIndexer.Config)


def test_sparse_indices_align_queries_to_the_end_of_each_key_segment():
    from torchtitan_ascend.overrides.kimi_k3_1.dsa import _local_sparse_indices

    # Four keys precede this shard in the first document. The second starts here.
    metadata = VarlenAttentionMetadata(
        cu_seq_q=torch.tensor([0, 2, 5]),
        cu_seq_k=torch.tensor([0, 6, 9]),
        max_q=3,
        max_k=6,
    )
    indices = torch.tensor([[-1], [5], [6], [7], [8]], dtype=torch.int32)
    local, empty, positions = _local_sparse_indices(
        indices, indices >= 0, metadata.cu_seq_q, metadata.cu_seq_k
    )
    assert local.flatten().tolist() == [-1, 5, 0, 1, 2]
    assert empty.tolist() == [True, False, False, False, False]
    assert positions.tolist() == [4, 5, 0, 1, 2]
