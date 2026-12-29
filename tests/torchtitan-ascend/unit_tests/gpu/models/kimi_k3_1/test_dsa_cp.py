# SPDX-License-Identifier: BSD-3-Clause
"""Compare fused DSA CP2 against CP1 on Ascend 950."""

import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torchtitan.distributed.spmd_types import set_current_spmd_mesh
from torchtitan.models.common.attention import VarlenAttentionMetadata

pytest.importorskip("torch_npu")
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    parametrize,
)
from torch.testing._internal.distributed._tensor.common_dtensor import (
    DTensorTestBase,
    with_comms,
)

pytestmark = [pytest.mark.npu, pytest.mark.multi_gpu]


def _fused_config(*, cp, heads, aux):
    from torchtitan.config.transform import convert_config_type
    from torchtitan.models.kimi_k3.flavors import mla_config

    from torchtitan_ascend.models.kimi_k3_1.flavors import _make_dsa_config
    from torchtitan_ascend.overrides.kimi_k3_1.dsa import npu_lightning_indexer, npu_sfa
    from torchtitan_ascend.overrides.kimi_k3_1.dsa_cp import (
        AllGatherDSAIndexer,
        AllToAllVDSALatentAttention,
        npu_cp_lig_kl,
        npu_cp_lightning_indexer,
        npu_cp_sfa,
    )
    from torchtitan_ascend.overrides.kimi_k3_1.lig_kl import npu_lig_kl

    mla = mla_config(
        dim=12,
        num_heads=heads,
        q_lora_rank=8,
        kv_lora_rank=512,
        qk_nope_head_dim=16,
        qk_rope_head_dim=64,
        v_head_dim=16,
        attn_backend="varlen",
        enable_sp=False,
    )
    attention = _make_dsa_config(
        mla, num_index_heads=32, index_head_dim=128, index_topk=2048
    )
    inner = attention.inner_attention
    inner.aux_loss.coeff = 0.03
    if not aux:
        inner.aux_loss = None
    if cp:
        inner = convert_config_type(inner, AllToAllVDSALatentAttention)
        indexer = convert_config_type(attention.indexer, AllGatherDSAIndexer)
        attention.inner_attention = npu_cp_lig_kl(inner) if aux else npu_cp_sfa(inner)
        attention.indexer = npu_cp_lightning_indexer(indexer)
    else:
        attention.inner_attention = npu_lig_kl(inner) if aux else npu_sfa(inner)
        attention.indexer = npu_lightning_indexer(attention.indexer)
    return attention


@pytest.mark.skipif(
    torch.npu.device_count() < 2
    or not all(torch.npu.get_device_name(i).startswith("Ascend950") for i in range(2)),
    reason="requires two Ascend 950 NPUs",
)
@instantiate_parametrized_tests
class TestFusedDSAContextParallel(DTensorTestBase):
    @property
    def world_size(self):
        return 2

    @parametrize("heads", [48, 96])
    @with_comms(backend="hccl")
    def test_fused_context_shard_gradients(self, heads):
        from torchtitan_ascend import setup

        setup()
        from torchtitan_ascend.overrides.kimi_k3_1.dsa_cp import (
            AllToAllVDSALatentAttention,
        )

        torch.set_num_threads(1)
        torch.manual_seed(42)
        torch.npu.set_device(self.rank)
        device = torch.device("npu", self.rank)
        dtype = torch.bfloat16
        boundaries, padding = [0, 333, 3072, 4096], 3072
        aux = heads == 96
        from torchtitan.tools.utils import set_default_dtype

        config = _fused_config(cp=True, heads=heads, aux=aux)
        with set_default_dtype(dtype):
            reference = _fused_config(cp=False, heads=heads, aux=aux).build().to(device)
            local = config.build().to(device)
        reference.init_states()
        local.load_state_dict(reference.state_dict())
        tokens = boundaries[-1]
        x = torch.randn(tokens, 12).to(device=device, dtype=dtype).requires_grad_()
        gradient = torch.randn(tokens, 12).to(device=device, dtype=dtype)
        mask = torch.arange(tokens, device=device) >= padding
        positions = torch.cat(
            [
                torch.arange(b - a, device=device)
                for a, b in zip(boundaries, boundaries[1:])
            ]
        )
        packed = config.inner_attention.build_attention_metadata(
            positions, padding_mask=mask
        )
        offsets = torch.tensor(boundaries, dtype=torch.int32, device=device)
        maximum = max(b - a for a, b in zip(boundaries, boundaries[1:]))
        metadata = VarlenAttentionMetadata(
            cu_seq_q=offsets, cu_seq_k=offsets, max_q=maximum, max_k=maximum
        )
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
            "npu", (1, self.world_size, 1), mesh_dim_names=("dp", "cp", "tp")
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
        rtol, atol = (0.03, 0.003)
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
            # Full and split BF16 weight GEMMs round at different points.
            # Bound both the global gradient and its largest component.
            error = reduced - target
            eps = torch.finfo(dtype).eps
            assert error.norm() <= eps * target.norm(), name
            assert error.abs().max() <= eps * target.abs().max(), name
        if aux:
            metric = local.inner_attention.aux_loss.instance_acc.clone()
            dist.all_reduce(metric)
            torch.testing.assert_close(
                metric,
                reference.inner_attention.aux_loss.instance_acc,
                rtol=rtol,
                atol=atol,
            )
