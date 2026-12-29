# SPDX-License-Identifier: BSD-3-Clause
"""Check deterministic NPU selection and its compiled MLA integration."""

from types import SimpleNamespace

import pytest
import torch


def test_deterministic_npu_selection_uses_pytorch_policy():
    from torch._inductor import config
    from torch._inductor.select_algorithm import AlgorithmSelectorCache
    from torch_npu._inductor import _load_triton_experimental_backend

    _load_triton_experimental_backend()
    cache = AlgorithmSelectorCache()
    choices = [SimpleNamespace(output_node=object) for _ in range(2)]
    expected = cache.pick_deterministic_choice(choices)
    with config.patch(deterministic=True):
        _, choice = cache(
            "flex_attention", choices, [], SimpleNamespace(device=torch.device("npu"))
        )
    assert choice is expected


@pytest.mark.npu
@pytest.mark.xfail(reason="triton-ascend fails to compile the strided MLA flex graph")
def test_deterministic_compiled_flex_preserves_strided_mla_gradients():
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        pytest.skip("requires one visible Ascend NPU")
    from torchtitan.models.common.attention import FlexInnerAttention

    torch.npu.set_device(0)
    torch.manual_seed(42)
    previous = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        with torch.autograd.set_multithreading_enabled(False):
            q = torch.randn(
                128, 1, 32, device="npu", dtype=torch.bfloat16, requires_grad=True
            )
            k = torch.randn_like(q).requires_grad_()
            # MLA splits packed KV; V keeps the parent's wider token stride.
            v = torch.randn_like(q)[..., :16].detach().requires_grad_()
            config = FlexInnerAttention.Config()
            metadata = config.build_attention_metadata(torch.arange(128, device="npu"))
            output = config.build()(q, k, v, attention_metadata=metadata)
            gradients = torch.autograd.grad(output.float().square().mean(), (q, k, v))
            reference_inputs = [
                x.detach().cpu().float().requires_grad_() for x in (q, k, v)
            ]
            reference = (
                torch.nn.functional.scaled_dot_product_attention(
                    *(x.transpose(0, 1).unsqueeze(0) for x in reference_inputs),
                    is_causal=True
                )
                .squeeze(0)
                .transpose(0, 1)
            )
            reference_gradients = torch.autograd.grad(
                reference.square().mean(), reference_inputs
            )
            for actual, expected in zip(
                (output, *gradients), (reference, *reference_gradients), strict=True
            ):
                relative_error = (
                    actual.detach().cpu().float() - expected
                ).norm() / expected.norm()
                assert relative_error < 0.01
            torch.npu.synchronize()
    finally:
        torch.use_deterministic_algorithms(previous, warn_only=warn_only)
