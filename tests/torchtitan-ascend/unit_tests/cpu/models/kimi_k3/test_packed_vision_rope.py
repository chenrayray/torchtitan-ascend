# SPDX-License-Identifier: BSD-3-Clause

import sys
from types import SimpleNamespace

import pytest
import spmd_types as spmd
import torch
from spmd_types.checker import typecheck
from torch import nn
from torch.testing import assert_close
from torchtitan.config import apply_overrides
from torchtitan.models.common import GatedRMSNorm, RMSNorm
from torchtitan.models.kimi_k2_7 import vision_encoder
from torchtitan.models.kimi_k2_7.vision_encoder import _tpool_patch_merger

from torchtitan_ascend.overrides import rotary_mul
from torchtitan_ascend.overrides.common.norm import AscendRMSNorm
from torchtitan_ascend.overrides.common.tile_rmsnorm import TileRMSNorm
from torchtitan_ascend.overrides.kimi_k3 import packed_vision_attention as packed
from torchtitan_ascend.overrides.tile_rotary_mul import TileVisionRoPE
from torchtitan_ascend_recipes.models import kimi_k3, kimi_k3_1


@pytest.mark.parametrize(
    "recipe, apply_fusion, norm",
    [
        (kimi_k3.kimi_k3_debugmodel_npu, kimi_k3.apply_npu_fusion, AscendRMSNorm),
        (kimi_k3.kimi_k3_7b_npu, kimi_k3.apply_npu_fusion, AscendRMSNorm),
        (kimi_k3_1.kimi_k3_1_23B_npu, kimi_k3_1.apply_npu_fusion, TileRMSNorm),
    ],
)
def test_fusion_recipe_selects_norms_and_vision_rope(recipe, apply_fusion, norm):
    from torchtitan_ascend.overrides.common.sigmoid_gated_rmsnorm import (
        TritonSigmoidGatedRMSNorm,
    )

    config = recipe()
    original_encoder = config.model.vision_encoder
    original_attention = original_encoder.block.attn.inner_attention
    apply_fusion(config)
    apply_overrides(config.override, config)
    norms = config.model.traverse(RMSNorm.Config)
    gates = config.model.traverse(GatedRMSNorm.Config)
    assert {type(node) for _, node, *_ in norms} == {norm.Config}
    assert {type(node) for _, node, *_ in gates} == {TritonSigmoidGatedRMSNorm.Config}
    encoder = config.model.vision_encoder
    attention = encoder.block.attn.inner_attention
    assert isinstance(attention, packed.AscendPackedVisionAttention.Config)
    assert encoder.use_ascend_rotary
    assert encoder.fused_rope_apply is TileVisionRoPE.apply_rotary_emb
    assert vision_encoder.ComplexRoPE is packed.ComplexRoPE
    assert original_encoder.block.attn.inner_attention is original_attention


@pytest.mark.parametrize("inverse", [False, True])
@pytest.mark.parametrize("with_key", [False, True])
def test_fused_vision_rope_backward(monkeypatch, inverse, with_key):
    def rotate(x, coeff, inverse):
        even, odd = x.float().unflatten(-1, (-1, 2)).unbind(-1)
        cos, sin = coeff.unbind(-1)
        if inverse:
            sin = -sin
        pairs = torch.stack((even * cos - odd * sin, odd * cos + even * sin), -1)
        return pairs.flatten(-2).to(x.dtype)

    monkeypatch.setitem(
        sys.modules,
        "torchtitan_ascend.overrides._vision_rope_triton",
        SimpleNamespace(rotate=rotate),
    )
    monkeypatch.setattr(rotary_mul, "_can_fuse", lambda *_: True)

    generator = torch.Generator().manual_seed(197)
    q = torch.randn(7, 4, 16, generator=generator).bfloat16()[..., ::2]
    k = torch.randn(7, 2, 8, generator=generator).bfloat16()
    inputs = (
        (q.requires_grad_(), k.requires_grad_()) if with_key else (q.requires_grad_(),)
    )
    coeff = torch.randn(7, 1, 4, 2, generator=generator)
    cache = torch.view_as_complex(coeff)
    reference_inputs = tuple(x.detach().requires_grad_() for x in inputs)
    expected = tuple(rotate(x, coeff, inverse) for x in reference_inputs)
    actual = rotary_mul.rotary_mul(
        q, k if with_key else None, cache, inverse=inverse, allow_fused=True
    )
    if not with_key:
        actual = (actual,)
    upstream = tuple(torch.randn_like(output) for output in expected)
    assert_close(actual, expected, atol=0, rtol=0)
    assert_close(
        torch.autograd.grad(actual, inputs, upstream),
        torch.autograd.grad(expected, reference_inputs, upstream),
        atol=0,
        rtol=0,
    )


@pytest.mark.parametrize("inverse", [False, True])
def test_ineligible_fusion_uses_the_fp32_rotation(monkeypatch, inverse):
    def fake_npu_rotate(x, cos, sin, *, rotary_mode):
        assert x.dtype == cos.dtype == sin.dtype == torch.float32
        assert rotary_mode == "interleave"
        even, odd = x.unflatten(-1, (-1, 2)).unbind(-1)
        rotated = torch.stack((-odd, even), dim=-1).flatten(-2)
        return x * cos + rotated * sin

    monkeypatch.setitem(
        sys.modules, "torch_npu", SimpleNamespace(npu_rotary_mul=fake_npu_rotate)
    )
    x = torch.arange(48, dtype=torch.bfloat16).view(3, 2, 8)
    angle = torch.arange(12, dtype=torch.float32).view(3, 1, 4)
    cache = torch.polar(torch.ones_like(angle), angle)
    prepared = rotary_mul.prepare_vision_rope(cache)
    expected = rotary_mul.apply_prepared_vision_rope(x, x, prepared, inverse=inverse)
    actual = rotary_mul.rotary_mul(x, x, cache, inverse=inverse, allow_fused=True)
    assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize(
    ("use_ascend_rotary", "device_name", "eligible", "cache_kind"),
    [
        (False, "Ascend950DT", True, "native"),
        (True, "Ascend910B", True, "prepared"),
        (True, "Ascend950DT", False, "prepared"),
        (True, "Ascend950DT", True, "fused"),
        (True, "Ascend950DT", True, "tile"),
    ],
)
def test_packed_encoder_passes_matching_rope_cache(
    monkeypatch, use_ascend_rotary, device_name, eligible, cache_kind
):
    monkeypatch.setattr(
        packed.KimiK3VisionEncoder,
        "__init__",
        lambda self, config: nn.Module.__init__(self),
    )
    monkeypatch.setattr(
        torch, "npu", SimpleNamespace(is_available=lambda: True), raising=False
    )
    monkeypatch.setattr(packed, "get_device_name", lambda: device_name)
    monkeypatch.setattr(packed, "_can_use_fused_vision_rope", lambda x: eligible)
    monkeypatch.setitem(sys.modules, "tile_kernels", SimpleNamespace())

    caches = []
    callbacks = []

    class RecordBlock(nn.Module):
        def forward(self, x, *, rope_cache, rope_apply, attention_mask):
            assert attention_mask == (4, 12)
            caches.append(rope_cache)
            callbacks.append(rope_apply)
            return x

    encoder = packed.AscendPackedKimiVisionEncoder(
        SimpleNamespace(
            use_ascend_rotary=use_ascend_rotary,
            fused_rope_apply=TileVisionRoPE.apply_rotary_emb
            if cache_kind == "tile"
            else None,
        )
    )
    encoder.merge_kernel_size = (2, 2)
    encoder.patch_embed = nn.Identity()
    encoder.layers = nn.ModuleDict({"0": RecordBlock(), "1": RecordBlock()})
    encoder.final_norm = nn.Identity()
    encoder.projector = nn.Identity()

    x = torch.ones(12, 8, dtype=torch.bfloat16)
    compact = torch.complex(torch.ones(12, 1, 4), torch.zeros(12, 1, 4))
    monkeypatch.setattr(
        encoder,
        "compute_position_embeddings",
        lambda grids: (torch.zeros_like(x), compact),
    )
    encoder(x, grid_thw=torch.tensor([[1, 2, 2], [1, 2, 4]]))

    assert len(caches) == 2 and caches[0] is caches[1]
    assert callbacks[0] is callbacks[1]
    if cache_kind == "prepared":
        assert tuple(caches[0].shape) == (2, 12, 1, 8)
        assert caches[0].dtype == torch.float32
        assert callbacks[0] is packed.apply_prepared_vision_rope
    elif cache_kind == "tile":
        assert caches[0] is compact
        assert callbacks[0] is TileVisionRoPE.apply_rotary_emb
    elif cache_kind == "fused":
        assert caches[0] is compact
        assert callbacks[0].func is rotary_mul.rotary_mul
        assert callbacks[0].keywords == {"allow_fused": True}
    else:
        assert caches[0] is compact
        assert callbacks[0] is packed.ComplexRoPE.apply_rotary_emb


@pytest.mark.parametrize(
    "grids",
    [
        [[1, 2, 4]],
        [[1, 2, 4], [1, 4, 2], [1, 2, 4]],
        [[1, 2, 4], [3, 4, 2], [1, 2, 4]],
    ],
    ids=["single", "packed-stills", "mixed-frames"],
)
def test_packed_merge_matches_reference(grids):
    tokens = sum(t * h * w for t, h, w in grids)
    generator = torch.Generator().manual_seed(178)
    x = torch.randn(tokens, 8, generator=generator).bfloat16().requires_grad_()
    ref_x = x.detach().requires_grad_()
    expected = _tpool_patch_merger(ref_x, grids, (2, 2))
    actual = packed.merge_packed_vision(x, grids, (2, 2))
    grad = torch.randn(expected.shape, generator=generator).bfloat16()
    assert_close(actual, expected, atol=0, rtol=0)
    assert_close(
        torch.autograd.grad(actual, x, grad),
        torch.autograd.grad(expected, ref_x, grad),
        atol=0,
        rtol=0,
    )


def test_mixed_frame_split_uses_local_dp_lengths():
    grids = [[1, 2, 4], [3, 4, 2], [1, 2, 4]]
    x = torch.arange(40 * 8, dtype=torch.float32).view(40, 8).requires_grad_()
    expected = _tpool_patch_merger(x, grids, (2, 2))
    grad = torch.arange(expected.numel(), dtype=x.dtype).view_as(expected)
    (expected_grad,) = torch.autograd.grad(expected, x, grad)

    mesh = {
        "dp": spmd.MeshAxis.of(2, 4),
        "cp": spmd.MeshAxis.of(2, 2),
        "tp": spmd.MeshAxis.of(2, 1),
    }
    layout = spmd.SpmdType(
        {"dp": spmd.V, "cp": spmd.I, "tp": spmd.I},
        partition_spec=spmd.PartitionSpec("dp", None),
    )
    with spmd.set_current_mesh(mesh), typecheck(local=False):
        spmd.assert_type(x, layout)
        spmd.assert_type(grad, layout)
        actual = packed.merge_packed_vision(x, grids, (2, 2))
        spmd.assert_type_like(actual, x)
        actual.backward(grad)

    assert_close(actual, expected, atol=0, rtol=0)
    assert_close(x.grad, expected_grad, atol=0, rtol=0)
