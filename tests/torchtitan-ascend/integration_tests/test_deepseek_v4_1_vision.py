# SPDX-License-Identifier: BSD-3-Clause
"""Validate V4.1 vision training on one or two NPUs via torchrun."""

import json
import math
import os
from dataclasses import dataclass

import pytest
import torch
import torch.distributed as dist
import torch_remat as remat
from torch.distributed.tensor import DTensor
from torchtitan.components.data import GrainDataLoader, SingleDatasetConfig
from torchtitan.config import Configurable
from torchtitan.distributed.activation_remat import (
    DefaultActivationRematConfig,
    FullActivationRematConfig,
)

from torchtitan_ascend.models.deepseek_v4_1.vision_data import (
    IMAGE_PLACEHOLDER,
    VisionCollator,
)


class SyntheticVisionSource(Configurable):
    """Small deterministic RGB documents for the V4.1 integration test."""

    @dataclass(kw_only=True, slots=True)
    class Config(Configurable.Config):
        pass

    def __init__(self, config: Config):
        del config
        from PIL import Image

        red = Image.new("RGB", (28, 14), (232, 24, 56))
        blue = Image.new("RGB", (42, 28), (16, 70, 198))
        self.rows = [
            {"text": f"{IMAGE_PLACEHOLDER} A red rectangle.", "images": [red]},
            {
                "text": f"{IMAGE_PLACEHOLDER} and {IMAGE_PLACEHOLDER} have different colors.",
                "images": [blue, red],
            },
            {"text": f"Here is {IMAGE_PLACEHOLDER} in blue.", "images": [blue]},
            {"text": "This row contains only text."},
            {"text": "Another text-only document."},
            {"text": "A short sentence about color."},
            {"text": "Language training uses causal labels."},
            {"text": "A second text-only microbatch."},
        ]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict:
        return self.rows[index]


def _vision_config(*, with_engram: bool):
    from torchtitan_ascend.config.override_utils import override_target
    from torchtitan_ascend.models.deepseek_v4_1.flavors import _make_v41_config
    from torchtitan_ascend.models.deepseek_v4_1.model import compression_alignment
    from torchtitan_ascend.models.deepseek_v4_1.sharding import (
        set_deepseek_v4_1_sharding_config,
    )
    from torchtitan_ascend.models.deepseek_v4_1.vision import (
        ImageLayout,
        VisionEmbeddings,
    )
    from torchtitan_ascend.overrides.common.activation.swiglu import (
        npu_shared_expert_swiglu,
    )
    from torchtitan_ascend.overrides.common.norm import npu_rmsnorm
    from torchtitan_ascend.overrides.common.rope import npu_real_cache_rope
    from torchtitan_ascend.overrides.dist_muon import npu_dist_muon
    from torchtitan_ascend_recipes.models.deepseek_v4_1 import (
        deepseek_v4_1_debugmodel_npu,
    )
    from torchtitan_ascend_recipes.tests.models.deepseek_v4_1 import vision_test_spec

    config = deepseek_v4_1_debugmodel_npu(muon=False)
    # Use the common 910B RoPE and reference mHC/Compressor in this test.
    config.override.imports = [
        override_target(op)
        for op in (
            npu_rmsnorm,
            npu_shared_expert_swiglu,
            npu_dist_muon,
            npu_real_cache_rope,
        )
    ]
    model = _make_v41_config(
        vision_test_spec(
            max_context_length=config.training.max_context_length,
            enable_engram=with_engram,
        ),
        config.parallelism,
        engram_tokenizer_path=config.hf_assets_path,
    )
    set_deepseek_v4_1_sharding_config(model, enable_sp=False, enable_ep=False)
    config.model = model
    config.loss.loss_fn.global_vocab_size = model.vocab_size
    vision = VisionEmbeddings.Config(
        dim=128,
        num_heads=4,
        num_layers=2,
        hidden_dim=256,
        image_token_id=2047,
        layout=ImageLayout(downsample_ratio=2, min_pixels=196, max_image_tokens=16),
    )
    model.vision = vision
    config.dataloader = GrainDataLoader.Config(
        dataset=SingleDatasetConfig(source=SyntheticVisionSource.Config()),
        collator=VisionCollator.Config(
            layout=vision.layout,
            image_token_id=vision.image_token_id,
            alignment=compression_alignment(model.compress_ratios),
        ),
        shuffle=False,
    )
    return config


def _local(tensor):
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


@pytest.mark.npu
def test_vision_training(tmp_path, monkeypatch):
    pytest.importorskip("torch_npu")
    if (
        "LOCAL_RANK" not in os.environ
        or not hasattr(torch, "npu")
        or not torch.npu.is_available()
    ):
        pytest.skip("requires torchrun and one or two Ascend NPUs")
    world_size = int(os.environ["WORLD_SIZE"])
    assert world_size in (1, 2)
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))

    from torchtitan_ascend import setup
    from torchtitan_ascend.models.deepseek_v4_1.compressor import Compressor
    from torchtitan_ascend.models.deepseek_v4_1.mhc import HcPre
    from torchtitan_ascend.overrides.common.rope import AscendComplexRoPE

    setup()
    with_engram = {"0": False, "1": True}[os.environ.get("V41_VISION_ENGRAM", "1")]
    config = _vision_config(with_engram=with_engram)
    # Use a fresh torchrun per policy. Rebuilding the distributed mesh in a
    # worker can leave DTensor placements bound to the previous trainer.
    mode = os.environ.get("V41_VISION_REMAT", "off")
    config.activation_remat = {
        "off": None,
        "default": DefaultActivationRematConfig(),
        "full": FullActivationRematConfig(),
    }[mode]
    config.dump_folder = str(tmp_path)
    trainer = None
    try:
        trainer = config.build()
        model = trainer.engine.model_parts[0]
        assert type(model.layers["0"].attention.rope) is AscendComplexRoPE
        assert type(model.layers["0"].attention.compressor) is Compressor
        assert type(model.layers["0"].hc_attn_pre) is HcPre
        assert (model.engram_hash is not None) == with_engram
        engram_layers = [
            i for i, layer in model.layers.items() if layer.engram is not None
        ]
        assert engram_layers == (["1"] if with_engram else [])
        names = (
            "vision.patch_embed.weight",
            "vision.aligner_w2.weight",
            "vision.image_newline",
            "layers.0.attention.wkv.weight",
            "lm_head.weight",
        )
        engram_table = "layers.1.engram.embed.weight"
        if with_engram:
            assert not model.layers["1"].engram.embed.fp8_embed
            names += (engram_table, "layers.1.engram.wkv.weight")
        parameters = {name: model.get_parameter(name) for name in names}
        before = {
            name: _local(param).detach().clone() for name, param in parameters.items()
        }
        metrics = []
        gradient_norms = []
        image_counts = []

        def capture_images(module, args, kwargs, output):
            del module, args, output
            images = kwargs["images"]
            image_counts.append(0 if images is None else len(images.spans))

        model.vision.register_forward_hook(capture_images, with_kwargs=True)

        # Probe inside each checkpoint boundary, including the image-free rank.
        replays = {layer.attention_norm: 0 for layer in model.layers.values()}
        replays.update({block.norm1: 0 for block in model.vision.blocks})
        if with_engram:
            replays[model.layers["1"].engram.embed] = 0

        def count_replay(module, inputs):
            if remat.is_recomputing():
                replays[module] += 1

        for module in replays:
            module.register_forward_pre_hook(count_replay)

        def capture_grads(optimizer, args, kwargs):
            del optimizer, args, kwargs
            norms = {}
            for name, param in parameters.items():
                assert param.grad is not None, name
                grad = _local(param.grad)
                assert torch.isfinite(grad).all().item(), name
                norms[name] = grad.float().norm().item()
            gradient_norms.append(norms)

        trainer.engine.optim.optimizers.register_step_pre_hook(capture_grads)
        original_log = trainer.metrics_processor.log

        def capture_metrics(
            step, global_avg_loss, global_max_loss, grad_norm, *args, **kwargs
        ):
            metrics.append((float(global_avg_loss), float(grad_norm)))
            return original_log(
                step, global_avg_loss, global_max_loss, grad_norm, *args, **kwargs
            )

        monkeypatch.setattr(trainer.metrics_processor, "log", capture_metrics)
        trainer.train()
        torch.npu.synchronize()
        assert trainer.engine.num_completed_steps == config.training.steps == 10
        assert len(metrics) == len(gradient_norms) == len(image_counts) == 10
        assert set(replays.values()) == {0 if mode == "off" else config.training.steps}
        assert all(math.isfinite(value) for row in metrics for value in row)
        rank = dist.get_rank()
        expected = {0, 1, 3} if world_size == 1 else ({1, 3} if rank == 0 else {0})
        assert set(image_counts) == expected
        updates = {}
        for name, param in parameters.items():
            after = _local(param)
            assert torch.isfinite(after).all().item(), name
            peak_grad = max(row[name] for row in gradient_norms)
            update = (before[name] - after).abs().max().item()
            updates[name] = update
            if name == engram_table and world_size > 1:
                # Sparse lookups may leave a shard untouched. Keep the JSON
                # metrics local but check activity across the entire table.
                peaks = after.new_tensor([peak_grad, update], dtype=torch.float32)
                dist.all_reduce(peaks, op=dist.ReduceOp.MAX)
                peak_grad, update = peaks.tolist()
            assert peak_grad > 0, name
            assert update > 0, name
        print(
            json.dumps(
                {
                    "rank": rank,
                    "world_size": world_size,
                    "activation_remat": mode,
                    "images": image_counts,
                    "loss_and_grad_norm": metrics,
                    "parameter_gradient_norms": gradient_norms,
                    "parameter_max_abs_updates": updates,
                }
            ),
            flush=True,
        )
    finally:
        if trainer is not None:
            trainer.close()
        if dist.is_initialized():
            dist.destroy_process_group()
