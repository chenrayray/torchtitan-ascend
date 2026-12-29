# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""FSDP selection must retain K3.1's model owner and DSA hooks."""

import sys
import types
import unittest
from dataclasses import dataclass
from unittest import mock

import torch
from torchtitan.config.parallelism import ParallelismConfig

from torchtitan_ascend import setup

setup()

from torchtitan.models.kimi_k3.model import KimiK3Model as UpstreamKimiK3Model

from torchtitan_ascend.extensions.hyper_parallel.fsdp.parallelism import (
    HyperParallelismConfig,
)
from torchtitan_ascend.models.kimi_k3_1 import build_model_config, KimiK31Model
from torchtitan_ascend.models.kimi_k3_1.dsa import KimiDSAAttention
from torchtitan_ascend_recipes.models.kimi_k3_1 import (
    kimi_k3_1_23B_npu,
    kimi_k3_1_pro_1node_hyper_npu,
    kimi_k3_1_pro_npu,
)


@dataclass(kw_only=True, slots=True)
class _UnknownBackendConfig(ParallelismConfig):
    fsdp_backend: str = "unknown"


class TestK31BackendSelection(unittest.TestCase):
    def test_model_config_keeps_k31_and_dsa(self):
        config = build_model_config(
            "debugmodel", parallelism=ParallelismConfig(), seq_len=2048, multimodal=True
        )
        self.assertIs(config._owner, KimiK31Model)
        self.assertTrue(
            any(
                isinstance(layer.attention, KimiDSAAttention.Config)
                for layer in config.layers
            )
        )

    def test_native_dispatch_uses_upstream(self):
        model = object.__new__(KimiK31Model)
        context, precision = mock.Mock(), mock.Mock()
        parallelism = ParallelismConfig()
        with mock.patch.object(UpstreamKimiK3Model, "_apply_fsdp") as apply:
            model._apply_fsdp(
                parallelism_context=context,
                precision=precision,
                parallelism=parallelism,
            )
        apply.assert_called_once_with(
            parallelism_context=context, precision=precision, parallelism=parallelism
        )

    def test_hyper_dispatch_uses_k31_model(self):
        model = object.__new__(KimiK31Model)
        context, precision = mock.Mock(), mock.Mock()
        parallelism = HyperParallelismConfig()
        hp_module = types.ModuleType("torchtitan_ascend.models.kimi_k3_1.hp_fsdp")
        apply = mock.Mock()
        hp_module.__dict__["apply_hyper_parallel_fsdp"] = apply
        with mock.patch.dict(sys.modules, {hp_module.__name__: hp_module}):
            model._apply_fsdp(
                parallelism_context=context,
                precision=precision,
                parallelism=parallelism,
            )
        apply.assert_called_once_with(
            model,
            parallelism_context=context,
            precision=precision,
            parallelism=parallelism,
        )

    def test_unknown_backend_fails(self):
        model = object.__new__(KimiK31Model)
        with self.assertRaisesRegex(ValueError, "Unsupported FSDP backend"):
            model._apply_fsdp(
                parallelism_context=mock.Mock(),
                precision=mock.Mock(),
                parallelism=_UnknownBackendConfig(),
            )

    def test_recipes_keep_k31_and_select_backend(self):
        native = kimi_k3_1_pro_npu()
        hyper = kimi_k3_1_pro_1node_hyper_npu()
        reduced = kimi_k3_1_23B_npu()
        for recipe in (native, hyper, reduced):
            self.assertIs(type(recipe.model), KimiK31Model.Config)
            self.assertIs(recipe.model._owner, KimiK31Model)
        self.assertEqual(getattr(native.parallelism, "fsdp_backend", "torch"), "torch")
        self.assertEqual(hyper.parallelism.fsdp_backend, "hyper_parallel")
        with self.assertRaises(ValueError):
            kimi_k3_1_pro_1node_hyper_npu(parallelism=ParallelismConfig())

    def test_one_node_recipe_matches_benchmark_parameter_shapes(self):
        recipe = kimi_k3_1_pro_1node_hyper_npu()
        self.assertEqual(recipe.parallelism.data_parallel_shard_degree, -1)
        self.assertEqual(recipe.model.max_context_length, 4096)
        self.assertEqual(recipe.training.num_tokens_per_microbatch_per_dp_rank, 4096)
        self.assertEqual(recipe.precision.dtype, "float32")
        self.assertEqual(recipe.precision.param_dtype, "bfloat16")
        self.assertEqual(recipe.precision.reduce_dtype, "float32")
        self.assertEqual(len(recipe.model.layers), 20)
        self.assertEqual(recipe.model.dim, 7168)
        self.assertEqual(
            [
                layer.layer_id
                for layer in recipe.model.layers
                if isinstance(layer.attention, KimiDSAAttention.Config)
            ],
            [3, 7, 11, 15, 19],
        )
        for layer in recipe.model.layers[1:]:
            moe = layer.feed_forward
            self.assertEqual(moe.num_experts, 24)
            self.assertEqual(moe.router.num_experts, 24)
            self.assertEqual(moe.router.gate.out_features, 24)
            self.assertEqual(moe.routed_experts.w13.group_size, 24)
            self.assertEqual(moe.routed_experts.w2.group_size, 24)
            self.assertEqual(moe.routed_experts.token_dispatcher.num_experts, 24)
        with torch.device("meta"), mock.patch(
            "torchtitan.models.common.attention.kda.require_attn_gym"
        ):
            model = recipe.model.build()
        self.assertEqual(
            sum(parameter.numel() for parameter in model.parameters()), 29_929_576_480
        )

    def test_model_config_preserves_upstream_tp_support(self):
        parallelism = ParallelismConfig(
            tensor_parallel_degree=2, expert_parallel_degree=2
        )
        config = build_model_config(
            "debugmodel", parallelism=parallelism, seq_len=2048, multimodal=True
        )
        self.assertIs(config._owner, KimiK31Model)
        model = object.__new__(KimiK31Model)
        context, precision = mock.Mock(), mock.Mock()
        with mock.patch.object(UpstreamKimiK3Model, "_apply_fsdp") as apply:
            model._apply_fsdp(
                parallelism_context=context,
                precision=precision,
                parallelism=parallelism,
            )
        apply.assert_called_once_with(
            parallelism_context=context, precision=precision, parallelism=parallelism
        )

    def test_cp_storage_mesh_matches_torch_fsdp(self):
        import torch.distributed as dist
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.fsdp import DataParallelMeshDims
        from torch.distributed.fsdp._fully_shard._fsdp_init import _get_mesh_info
        from torch.testing._internal.distributed.fake_pg import FakeStore

        from torchtitan_ascend.models.kimi_k3_1.hp_fsdp import _flatten_fsdp_shard_axes

        dist.init_process_group("fake", store=FakeStore(), rank=0, world_size=8)
        try:
            mesh = init_device_mesh(
                "cpu", (2, 2, 2), mesh_dim_names=("dp_shard", "cp", "tp")
            )
            dims = DataParallelMeshDims(shard=("dp_shard", "cp"))
            torch_mesh = _get_mesh_info(mesh, dims).mesh
            hyper_mesh, hyper_dims = _flatten_fsdp_shard_axes(mesh, dims)

            self.assertEqual(hyper_dims.shard_names, ("dp_shard_cp",))
            self.assertEqual(hyper_mesh.mesh_dim_names, ("dp_shard_cp", "tp"))
            self.assertEqual(hyper_mesh["dp_shard_cp"], torch_mesh)
            self.assertIs(hyper_mesh.get_group("tp"), mesh.get_group("tp"))
            self.assertEqual(dist.get_process_group_ranks(mesh.get_group("cp")), [0, 2])
        finally:
            dist.destroy_process_group()

    def test_pro_recipes_have_identical_parameter_shapes(self):
        native = kimi_k3_1_pro_npu()
        hyper = kimi_k3_1_pro_npu(
            parallelism=HyperParallelismConfig(enable_sequence_parallel=False)
        )
        # Construct parameter metadata only; no attention kernel is invoked.
        with torch.device("meta"), mock.patch(
            "torchtitan.models.common.attention.kda.require_attn_gym"
        ):
            native_model = native.model.build()
            hyper_model = hyper.model.build()
        self.assertEqual(
            {name: value.shape for name, value in native_model.named_parameters()},
            {name: value.shape for name, value in hyper_model.named_parameters()},
        )

    def test_decoder_parameters_are_owned_by_their_layers(self):
        for ep, tied in ((1, False), (2, False), (1, True)):
            with self.subTest(ep=ep, tied=tied):
                self._check_decoder_parameter_ownership(ep, tied)

    def _check_decoder_parameter_ownership(self, ep, tied):
        from hyper_parallel.core.fully_shard.hsdp_utils import (
            get_managed_modules_parameters,
        )

        from torchtitan_ascend.models.kimi_k3_1 import hp_fsdp

        recipe = kimi_k3_1_pro_1node_hyper_npu()
        recipe.model.layers = recipe.model.layers[:4]
        recipe.model.enable_weight_tying = tied
        with torch.device("meta"), mock.patch(
            "torchtitan.models.common.attention.kda.require_attn_gym"
        ):
            model = recipe.model.build()

        owners = {}

        def wrap(module, *, ignored_params=None, **kwargs):
            parameters = get_managed_modules_parameters((module,), ignored_params)
            owners[module] = set(parameters)
            for parameter in parameters:
                parameter._hsdp_param_initialized = True

        context = mock.Mock(tp=2 if ep > 1 else 1, ep=ep, pp=1, pp_enabled=False)
        shard_axis = mock.Mock()
        shard_axis.size.return_value = 4
        dense_mesh = {"dp_shard": shard_axis}
        expert_mesh = {"edp_shard": shard_axis} if ep > 1 else None
        with (
            mock.patch.object(
                hp_fsdp,
                "resolve_fsdp_mesh",
                return_value=(dense_mesh, None),
            ),
            mock.patch.object(
                hp_fsdp, "resolve_sparse_fsdp_mesh", return_value=(expert_mesh, None)
            ),
            mock.patch.object(hp_fsdp, "wrap_fsdp", side_effect=wrap) as wrap_fsdp,
            mock.patch.object(hp_fsdp, "KimiK31PrefetchBuilder"),
        ):
            hp_fsdp.apply_hyper_parallel_fsdp(
                model,
                parallelism_context=context,
                precision=recipe.precision,
                parallelism=recipe.parallelism,
            )

        root_names = {
            name
            for name, parameter in model.named_parameters()
            if parameter in owners[model]
        }
        root_parameters = {
            "norm.weight",
            "output_res_norm.weight",
            "output_res_proj.weight",
        }
        if tied:
            self.assertIs(model.tok_embeddings.weight, model.lm_head.weight)
            self.assertNotIn(model.tok_embeddings, owners)
            self.assertNotIn(model.lm_head, owners)
            root_parameters.add("tok_embeddings.weight")
        self.assertEqual(root_names, root_parameters)
        self.assertFalse(wrap_fsdp.call_args.kwargs["reshard_after_forward"])
        for call in wrap_fsdp.call_args_list:
            policy = call.kwargs["mp_policy"]
            self.assertEqual(policy.param_dtype, torch.bfloat16)
            self.assertEqual(policy.reduce_dtype, torch.float32)
            self.assertEqual(
                policy.cast_forward_inputs, call.args[0] is model.vision_encoder
            )
        for layer in model.layers.values():
            parameters = set(layer.parameters())
            if ep > 1 and hasattr(layer.feed_forward, "routed_experts"):
                experts = layer.feed_forward.routed_experts
                expert_parameters = set(experts.parameters())
                self.assertEqual(expert_parameters, owners[experts])
                parameters -= expert_parameters
                expert_call = next(
                    call for call in wrap_fsdp.call_args_list if call.args[0] is experts
                )
                self.assertIs(expert_call.kwargs["mesh"], expert_mesh)
            self.assertEqual(parameters, owners[layer])


if __name__ == "__main__":
    unittest.main()
