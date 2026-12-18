# SPDX-License-Identifier: BSD-3-Clause
"""Check the optional MegaMoE adapter's configuration and weight/gradient seam."""

import builtins
import copy
import sys
import unittest
from dataclasses import dataclass, replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
import torch.nn.functional as F
import torch_remat as remat
from torchtitan.config import derive
from torchtitan.config.override import apply_overrides
from torchtitan.models.common.activation import Sigmoid, SiTUGLU, SwiGLU
from torchtitan.models.common.linear import GroupedLinear
from torchtitan.models.common.moe import RoutedExperts
from torchtitan.models.common.moe.token_dispatcher import LocalTokenDispatcher

from torchtitan_ascend.config.override_utils import add_override
from torchtitan_ascend.models.deepseek_v4_1 import DeepSeekV41Model
from torchtitan_ascend.overrides.hyper_parallel.megamoe import (
    _ExecutionGroup,
    MegaMoeRoutedExperts,
    npu_megamoe,
)
from torchtitan_ascend_recipes.models.deepseek_v4_1 import deepseek_v4_1_debugmodel_npu


class ReferenceExecutor(torch.nn.Module):
    """Differentiable external-parameter executor; no native/NPU claim."""

    def forward(self, x, topk_ids, topk_weights, *, expert_weights):
        gate_up, down = expert_weights
        projected = torch.einsum("td,tkfd->tkf", x, gate_up[topk_ids])
        gate, up = projected.chunk(2, dim=-1)
        hidden = F.silu(gate) * up
        routed = torch.einsum("tkf,tkdf->tkd", hidden, down[topk_ids])
        return (routed.float() * topk_weights.unsqueeze(-1)).sum(1).to(x.dtype)

    def close(self):
        self.closed = True


class TransformedLinear(GroupedLinear):
    """Represent a projection whose forward math cannot be bypassed."""

    @dataclass(kw_only=True, slots=True)
    class Config(GroupedLinear.Config):
        pass


def source_config():
    return RoutedExperts.Config(
        w13=GroupedLinear.Config(
            group_size=4, in_features=8, out_features=16, num_linears=2
        ),
        w2=GroupedLinear.Config(group_size=4, in_features=16, out_features=8),
        token_dispatcher=LocalTokenDispatcher.Config(num_experts=4, top_k=2),
    )


def build_megamoe(config):
    previous_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with patch("torchtitan_ascend.overrides.hyper_parallel.megamoe.require_device"):
            return npu_megamoe(config).build()
    finally:
        torch.set_default_dtype(previous_dtype)


class TestMegaMoeOverride(unittest.TestCase):
    def test_bf16_contract(self):
        previous_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.float32)
        try:
            with patch(
                "torchtitan_ascend.overrides.hyper_parallel.megamoe.require_device"
            ):
                with self.assertRaisesRegex(ValueError, "BF16 expert weights"):
                    npu_megamoe(source_config()).build()
        finally:
            torch.set_default_dtype(previous_dtype)

        module = build_megamoe(source_config())
        module._executor = ReferenceExecutor()
        with self.assertRaisesRegex(ValueError, "BF16 activations"):
            module(
                torch.randn(5, 8),
                torch.rand(5, 2),
                torch.tensor([[0, 1], [1, 2], [2, 3], [3, 0], [0, 2]]),
                torch.bincount(
                    torch.tensor([0, 1, 1, 2, 2, 3, 3, 0, 0, 2]), minlength=4
                ),
            )

    def test_situglu_parameters_are_preserved_without_model_specific_code(self):
        config = replace(
            source_config(), activation_fn=SiTUGLU.Config(beta=4.0, linear_beta=25.0)
        )
        result = npu_megamoe(config)
        self.assertEqual(result.situ_beta, 4.0)
        self.assertEqual(result.situ_linear_beta, 25.0)
        self.assertIs(result.w13, config.w13)
        self.assertIs(result.w2, config.w2)
        plain = npu_megamoe(source_config())
        self.assertIsNone(plain.situ_beta)
        self.assertIsNone(plain.situ_linear_beta)

    def test_known_equivalent_ascend_children_compose_without_model_adapters(self):
        from torchtitan_ascend.overrides.common.activation.situglu import npu_situ_glu

        from torchtitan_ascend.overrides.common.activation.swiglu import (
            npu_fused_swiglu,
        )
        from torchtitan_ascend.overrides.common.linear.grouped_linear import (
            npu_grouped_linear,
        )

        config = source_config()
        for activation, beta, linear_beta in (
            (npu_fused_swiglu(SwiGLU.Config()), None, None),
            (npu_situ_glu(SiTUGLU.Config(beta=4.0, linear_beta=25.0)), 4.0, 25.0),
        ):
            with self.subTest(activation=type(activation).__name__):
                fused = replace(
                    config,
                    activation_fn=activation,
                    w13=npu_grouped_linear(config.w13),
                    w2=npu_grouped_linear(config.w2),
                )
                result = npu_megamoe(fused)
                self.assertEqual(result.situ_beta, beta)
                self.assertEqual(result.situ_linear_beta, linear_beta)
                self.assertIs(result.w13, fused.w13)
                self.assertIs(result.w2, fused.w2)

    def test_supported_devices_keep_910b_and_add_a5(self):
        previous_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)
        try:
            for name in ("Ascend910B2", "Ascend950DT_9582"):
                with self.subTest(device=name):
                    with patch(
                        "torchtitan_ascend.device.get_device_name", return_value=name
                    ):
                        module = npu_megamoe(source_config()).build()
                    self.assertIsNone(module._executor)
            with patch(
                "torchtitan_ascend.device.get_device_name", return_value="Ascend310P"
            ):
                with self.assertRaisesRegex(RuntimeError, "Ascend910B or Ascend950"):
                    npu_megamoe(source_config()).build()
        finally:
            torch.set_default_dtype(previous_dtype)

    def test_workspace_sharing_rejects_unconfigured_layers(self):
        module = build_megamoe(source_config())
        group = _ExecutionGroup.register(module, SimpleNamespace())
        with self.assertRaisesRegex(RuntimeError, "Configure all MegaMoE"):
            group.prepare()
        self.assertFalse(group.prepared)

    def test_recipe_claims_routed_experts_without_activation_conflicts(self):
        with patch(
            "torch.npu.init", side_effect=AssertionError("config initialized NPU")
        ):
            config = deepseek_v4_1_debugmodel_npu(ep=8)
            add_override(config, npu_megamoe)
            replacements = apply_overrides(config.override, config)
        self.assertIs(type(config.model)._owner, DeepSeekV41Model)
        experts = [layer.feed_forward.routed_experts for layer in config.model.layers]
        self.assertEqual(len(experts), 40)
        self.assertTrue(
            all(isinstance(c, MegaMoeRoutedExperts.Config) for c in experts)
        )
        self.assertEqual(sum("npu_megamoe" in line for line in replacements), 40)
        baseline = deepseek_v4_1_debugmodel_npu(ep=8)
        apply_overrides(baseline.override, baseline)
        self.assertIs(type(baseline.model)._owner, DeepSeekV41Model)
        self.assertTrue(
            all(
                type(layer.feed_forward.routed_experts) is RoutedExperts.Config
                for layer in baseline.model.layers
            )
        )

    def test_parallelize_uses_public_multicore_options(self):
        from torchtitan.models.base.module import Module

        source = replace(
            source_config(), activation_fn=SiTUGLU.Config(beta=4.0, linear_beta=25.0)
        )
        module = build_megamoe(source)
        group = Mock()
        group.size.return_value = 2
        mesh = Mock()
        mesh.get_group.return_value = group
        context = SimpleNamespace(
            tp=1, cp=1, pp=1, ep=2, get_mesh=Mock(return_value=mesh)
        )
        native, activation_parameters, tuning_options = Mock(), Mock(), Mock()
        bindings = {
            "hyper_multicore": SimpleNamespace(
                MegaMoeExperts=native, SiTUGLUParameters=activation_parameters
            ),
            "hyper_multicore.experimental": SimpleNamespace(
                MegaMoeTuningOptions=tuning_options
            ),
        }
        with patch.object(Module, "_parallelize"), patch.dict(sys.modules, bindings):
            module._parallelize(context)
        activation_parameters.assert_called_once_with(beta=4.0, linear_beta=25.0)
        tuning_options.assert_called_once_with(dispatch_mode="push")
        kwargs = native.call_args.kwargs
        self.assertIs(kwargs["activation"], activation_parameters.return_value)
        self.assertIs(kwargs["tuning_options"], tuning_options.return_value)
        self.assertIs(kwargs["ep_group"], group)
        self.assertNotIn("create_parameters", kwargs)
        self.assertNotIn("expert_weight_layout", kwargs)
        module.close()

    def test_execution_group_collects_layers_without_model_hooks(self):
        from torchtitan.models.base.module import Module

        first, second, late = [build_megamoe(source_config()) for _ in range(3)]
        modules = (first, second)
        ep_group = Mock()
        mesh = Mock()
        mesh.get_group.return_value = ep_group
        context = SimpleNamespace(
            tp=1, cp=1, pp=1, ep=2, get_mesh=Mock(return_value=mesh)
        )
        native = Mock(side_effect=lambda **kwargs: ReferenceExecutor())
        inputs = (
            torch.ones(2, 8, dtype=torch.bfloat16),
            torch.full((2, 2), 0.5),
            torch.tensor([[0, 1], [2, 3]]),
            torch.ones(4, dtype=torch.int32),
        )

        def check_shared_before_execution(*args):
            native.share_execution_resources.assert_called_once_with(
                [module._executor for module in modules]
            )
            return inputs[0]

        bindings = {
            "hyper_multicore": SimpleNamespace(
                MegaMoeExperts=native, SiTUGLUParameters=Mock()
            ),
            "hyper_multicore.experimental": SimpleNamespace(
                MegaMoeTuningOptions=Mock()
            ),
        }
        with (
            patch.object(Module, "_parallelize"),
            patch.dict(sys.modules, bindings),
            patch.object(
                MegaMoeRoutedExperts,
                "_execute",
                side_effect=check_shared_before_execution,
            ) as execute,
        ):
            for module in modules:
                module._parallelize(context)
            group = first._execution_group
            self.assertIs(group, second._execution_group)
            native.share_execution_resources.assert_not_called()
            for module in modules:
                module(*inputs)
            with self.assertRaisesRegex(RuntimeError, "before first forward"):
                late._parallelize(context)
        self.assertEqual(execute.call_count, 2)
        self.assertTrue(group.prepared)
        self.assertIsNone(late._executor)
        self.assertIsNone(late._execution_group)
        for module in modules:
            module.close()
        self.assertEqual(len(group.members), 0)

    def test_config_generation_does_not_require_hyper(self):
        original_import = builtins.__import__

        def without_hyper(name, *args, **kwargs):
            if name in ("hyper_parallel", "hyper_multicore") or name.startswith(
                ("hyper_parallel.", "hyper_multicore.")
            ):
                raise ModuleNotFoundError(name)
            return original_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=without_hyper):
            baseline = deepseek_v4_1_debugmodel_npu()
            mega = deepseek_v4_1_debugmodel_npu(ep=8)
            add_override(mega, npu_megamoe)
            apply_overrides(mega.override, mega)
        self.assertIs(type(baseline.model)._owner, DeepSeekV41Model)
        self.assertIs(type(mega.model)._owner, DeepSeekV41Model)

    def test_close_is_idempotent_and_preserves_parameter_identity(self):
        module = build_megamoe(source_config())
        parameters = dict(module.named_parameters())
        executor = ReferenceExecutor()
        module._executor = executor
        module.close()
        module.close()
        self.assertTrue(executor.closed)
        self.assertEqual(set(parameters), set(dict(module.named_parameters())))
        for name, parameter in module.named_parameters():
            self.assertIs(parameter, parameters[name])
        with self.assertRaisesRegex(RuntimeError, "before forward"):
            module(None, None, None, None)

    def test_projection_transforms_are_not_silently_discarded(self):
        config = source_config()
        projection = derive(config.w13, TransformedLinear.Config)
        with self.assertRaisesRegex(ValueError, "unmodified GroupedLinear"):
            npu_megamoe(replace(config, w13=projection))

    def test_weight_layout_and_gradients_keep_original_parameters(self):
        torch.manual_seed(7)
        module = build_megamoe(source_config())
        module._executor = ReferenceExecutor()
        for parameter in module.parameters():
            torch.nn.init.normal_(parameter, std=0.1)
        reference = copy.deepcopy(module)
        x = torch.randn(5, 8, dtype=torch.bfloat16, requires_grad=True)
        scores = torch.rand(5, 2, requires_grad=True)
        ids = torch.tensor([[0, 1], [1, 2], [2, 3], [3, 0], [0, 2]])
        expected_x = x.detach().clone().requires_grad_()
        expected_scores = scores.detach().clone().requires_grad_()
        pieces = []
        for token in range(5):
            terms = []
            for choice in range(2):
                expert = ids[token, choice]
                weight = reference.w13.weight[expert].bfloat16()
                gate = F.linear(expected_x[token], weight[0])
                up = F.linear(expected_x[token], weight[1])
                hidden = F.silu(gate) * up
                routed = F.linear(hidden, reference.w2.weight[expert].bfloat16())
                terms.append(routed.float() * expected_scores[token, choice])
            pieces.append(sum(terms))
        expected = torch.stack(pieces).bfloat16()
        actual = module(x, scores, ids, torch.bincount(ids.flatten(), minlength=4))
        torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.001)
        grad = torch.randn_like(actual)
        actual.backward(grad)
        expected.backward(grad)
        torch.testing.assert_close(x.grad, expected_x.grad, rtol=0.03, atol=0.001)
        torch.testing.assert_close(
            scores.grad, expected_scores.grad, rtol=0.03, atol=0.001
        )
        self.assertEqual(set(module.state_dict()), {"w13.weight", "w2.weight"})
        for name, parameter in module.named_parameters():
            torch.testing.assert_close(
                parameter.grad,
                dict(reference.named_parameters())[name].grad,
                rtol=0.03,
                atol=0.001,
            )

    def test_activation_remat_replays_only_when_policy_requests_it(self):
        module = build_megamoe(source_config())
        module._executor = ReferenceExecutor()
        for parameter in module.parameters():
            torch.nn.init.normal_(parameter, std=0.1)
        x = torch.ones(2, 8, dtype=torch.bfloat16, requires_grad=True)
        scores = torch.full((2, 2), 0.5, requires_grad=True)
        ids = torch.tensor([[0, 1], [2, 3]])
        counts = torch.ones(4, dtype=torch.int32)

        def block(x, scores):
            return module(x, scores, ids, counts).square().sum()

        def run(save_patterns, expected_calls):
            module.configure_remat_regions(save_patterns)
            module.zero_grad(set_to_none=True)
            x.grad = scores.grad = None
            with patch.object(
                module._executor, "forward", wraps=module._executor.forward
            ) as forward:
                loss = remat.checkpoint(region_name="block")(block)(x, scores)
                loss.backward()
            self.assertEqual(forward.call_count, expected_calls)
            return (
                loss.detach(),
                x.grad,
                scores.grad,
                *(p.grad for p in module.parameters()),
            )

        saved = run(("*megamoe",), 1)
        recomputed = run((), 2)
        for actual, expected in zip(recomputed, saved, strict=True):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_unsupported_math_and_parallelism_fail_explicitly(self):
        config = source_config()
        with self.assertRaisesRegex(ValueError, "SwiGLU and SiTUGLU"):
            npu_megamoe(replace(config, activation_fn=Sigmoid.Config()))
        with self.assertRaisesRegex(ValueError, "postprocessing"):
            npu_megamoe(replace(config, output_postprocess=config.w2))
        module = build_megamoe(config)
        for tp, cp, pp, ep in [(2, 1, 1, 8), (1, 2, 1, 8), (1, 1, 2, 8), (1, 1, 1, 1)]:
            with self.subTest(tp=tp, cp=cp, pp=pp, ep=ep):
                with self.assertRaisesRegex(ValueError, "TP=CP=PP=1 and EP>1"):
                    module._parallelize(SimpleNamespace(tp=tp, cp=cp, pp=pp, ep=ep))


if __name__ == "__main__":
    unittest.main()
