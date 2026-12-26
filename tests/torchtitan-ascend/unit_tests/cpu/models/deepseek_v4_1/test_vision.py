# SPDX-License-Identifier: BSD-3-Clause
"""CPU checks for DeepSeek V4.1 packed image/text training."""

import json
from dataclasses import replace

import grain.python as grain
import pytest
import torch
import torch_remat as remat
from PIL import Image
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from torchtitan.components.data import (
    DatasetBuildContext,
    GrainDataLoader,
    IndexedJsonlSource,
    SingleDatasetConfig,
)
from torchtitan.components.loss import IGNORE_INDEX
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.distributed.activation_remat import (
    DefaultActivationRematConfig,
    FullActivationRematConfig,
)

from torchtitan_ascend.models.deepseek_v4_1.flavors import _make_v41_config
from torchtitan_ascend.models.deepseek_v4_1.vision import (
    ImageBatch,
    ImageLayout,
    ImageSpan,
    VisionEmbeddings,
)
from torchtitan_ascend.models.deepseek_v4_1.vision_data import (
    IMAGE_PLACEHOLDER,
    image_to_patches,
    VisionCollator,
)
from torchtitan_ascend_recipes.tests.models.deepseek_v4_1 import vision_test_spec


class TestTokenizer:
    __test__ = False
    eos_id = 2

    def encode(self, text, **kwargs):
        del kwargs
        return [ord(char) for char in text]


@pytest.fixture
def configs():
    layout = ImageLayout(patch_size=2, downsample_ratio=2, min_pixels=1)
    vision = VisionEmbeddings.Config(
        dim=32,
        num_heads=2,
        num_layers=1,
        hidden_dim=48,
        image_token_id=2047,
        layout=layout,
    )
    collator = VisionCollator.Config(
        image_token_id=vision.image_token_id, layout=layout, alignment=2
    ).build(
        context=DatasetBuildContext(
            tokenizer=TestTokenizer(),
            max_context_length=32,
            num_tokens_per_microbatch=32,
            read_options=grain.ReadOptions(),
        ),
    )
    return vision, collator


def test_patches_preserve_raster_and_channel_order(configs):
    vision, _ = configs
    image = Image.new("RGB", (4, 2), (255, 0, 0))
    image.paste((0, 255, 0), (2, 0, 4, 2))
    patches, height, width = image_to_patches(image, layout=vision.layout)
    assert (height, width) == (1, 2)
    torch.testing.assert_close(
        patches.reshape(2, 3, 4),
        torch.tensor([[1, -1, -1], [-1, 1, -1]], dtype=torch.bfloat16)
        .unsqueeze(-1)
        .expand(-1, -1, 4),
    )
    for size in ((1, 10000), (1200, 1), (800, 600)):
        layout = replace(vision.layout, max_image_tokens=8)
        _, height, width = image_to_patches(Image.new("RGB", size), layout=layout)
        assert 4 <= layout.span_length(height, width) <= 8


def test_mixed_pack_document_boundaries_and_target_mask(configs, tmp_path):
    vision, collator = configs
    path = tmp_path / "square.png"
    Image.new("RGB", (2, 2)).save(path)
    marker = IMAGE_PLACEHOLDER
    rows = [
        {"text": f"a{marker}{marker}b", "images": [str(path), str(path)]},
        {"text": "xyz"},
    ]
    batch = collator(rows)
    images = batch.model_kwargs["images"]
    assert images.spans == (ImageSpan(1, 1, 1), ImageSpan(5, 1, 1))
    assert images.pixel_values.shape == (2, 12)
    assert batch.input[:14].tolist() == [
        97,
        *([vision.image_token_id] * 8),
        98,
        120,
        121,
        122,
        0,
    ]
    assert batch.labels[:14].tolist() == [
        *([IGNORE_INDEX] * 8),
        98,
        2,
        121,
        122,
        2,
        IGNORE_INDEX,
    ]
    assert batch.positions[:16].tolist() == [*range(10), *range(4), 0, 1]
    assert not batch.padding_mask[:13].any()
    assert batch.padding_mask[13:].all()
    assert batch.loss_token_counts.item() == 5
    assert batch.routing_token_counts.tolist() == [13]

    with pytest.raises(ValueError, match="placeholder count"):
        collator([{"text": marker}])
    with pytest.raises(ValueError, match="context length"):
        collator([{"text": "x" * 33}])
    with pytest.raises(ValueError, match="token microbatch"):
        collator([{"text": "x" * 20}, {"text": "y" * 20}])


def test_jsonl_loader_reads_relative_image_paths(configs, tmp_path):
    vision, _ = configs
    Image.new("RGB", (2, 2)).save(tmp_path / "patch.png")
    path = tmp_path / "examples.jsonl"
    samples = [
        {"text": f"{IMAGE_PLACEHOLDER} ab", "images": ["patch.png"]},
        {"text": "efg"},
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in samples))
    loader = GrainDataLoader.Config(
        dataset=SingleDatasetConfig(
            source=IndexedJsonlSource.Config(patterns=(str(path),))
        ),
        collator=VisionCollator.Config(
            image_token_id=vision.image_token_id,
            layout=vision.layout,
            image_root=str(tmp_path),
        ),
        repeat=False,
        shuffle=False,
    ).build(
        dp_world_size=1,
        dp_rank=0,
        tokenizer=TestTokenizer(),
        max_context_length=32,
        num_tokens_per_microbatch=32,
    )
    try:
        batch = next(iter(loader))
        assert batch.model_kwargs["images"].spans == (ImageSpan(0, 1, 1),)
        assert batch.labels[3] == ord(" ")
    finally:
        loader.close()


def test_image_isolation_and_delimiter_placement(configs):
    vision, _ = configs
    torch.manual_seed(21)
    tower = vision.build(decoder_dim=16)
    tower.init_states()
    spans = (ImageSpan(1, 1, 2), ImageSpan(6, 3, 1))
    pixels = torch.randn(5, 12, requires_grad=True)
    first, second = tower.encode(pixels, spans=spans)
    (independent,) = tower.encode(pixels[:2], spans=spans[:1])
    torch.testing.assert_close(first, independent)
    (first_pixel_grad,) = torch.autograd.grad(first.square().sum(), pixels)
    assert first_pixel_grad[:2].abs().max().item() > 0
    assert torch.count_nonzero(first_pixel_grad[2:]).item() == 0
    assert (first.shape, second.shape) == ((1, 16), (2, 16))

    hidden = torch.randn(13, 16)
    merged = tower(hidden, images=ImageBatch(pixels, spans))
    expected = torch.stack(
        (
            tower.image_start,
            second[0],
            tower.image_newline,
            second[1],
            tower.image_newline,
            tower.image_end,
        )
    )
    torch.testing.assert_close(merged[6:12], expected)
    torch.testing.assert_close(merged[[0, 5, 12]], hidden[[0, 5, 12]])
    with pytest.raises(ValueError, match="patch count"):
        tower(hidden, images=ImageBatch(pixels[:-1], spans))
    with pytest.raises(ValueError, match="overlapping image span"):
        tower(hidden, images=ImageBatch(pixels, (spans[0], ImageSpan(3, 3, 1))))


def _mixed_batch(collator):
    return collator(
        [
            {"text": f"a{IMAGE_PLACEHOLDER}bc", "images": [Image.new("RGB", (3, 3))]},
            {"text": "efg"},
        ]
    )


def _forward(model, batch):
    return model(
        batch.input,
        positions=batch.positions,
        padding_mask=batch.padding_mask,
        attention_metadata=model._get_attention_metadata(
            positions=batch.positions, padding_mask=batch.padding_mask
        ),
        aux_loss_denominators=batch.routing_token_counts,
        **batch.model_kwargs,
    )


def test_text_state_and_model_gradients(configs):
    vision, collator = configs
    torch.manual_seed(71)
    text_config = _make_v41_config(
        vision_test_spec(max_context_length=32), ParallelismConfig()
    )
    assert text_config.engram_hash is None
    assert all(layer.engram is None for layer in text_config.layers)
    text = text_config.build()
    text.init_states()
    model = replace(text_config, vision=vision).build()
    model.init_states()
    missing, unexpected = model.load_state_dict(text.state_dict(), strict=False)
    assert set(missing) == {
        key for key in model.state_dict() if key.startswith("vision.")
    }
    assert not any(key.startswith("vision.layers.") for key in missing)
    assert not unexpected
    state = model.state_dict()
    model.load_state_dict(state, strict=True)
    adapter = model.state_dict_adapter_cls(model.config, None)
    vision_state = {key: state[key] for key in missing}
    exported = adapter.to_hf(vision_state)
    assert exported["vision.patch_embed.proj.weight"].shape == (32, 3, 2, 2)
    assert "vision.blocks.0.attn.wqkv.weight" in exported
    assert "aligner.w1.weight" in exported
    torch.testing.assert_close(adapter.from_hf(exported), vision_state)

    pure = collator([{"text": "abc"}, {"text": "efg"}])
    pure_logits = _forward(model, pure)
    torch.testing.assert_close(pure_logits, _forward(text, pure), atol=0, rtol=0)
    torch.nn.functional.cross_entropy(pure_logits, pure.labels).backward()
    for name, param in model.vision.named_parameters():
        assert param.grad is not None and param.grad.count_nonzero() == 0, name
    model.zero_grad(set_to_none=True)

    batch = _mixed_batch(collator)
    image_doc, text_doc = slice(0, 7), slice(8, 11)  # Position 7 is alignment padding.
    images = batch.model_kwargs["images"]
    pixels = (-images.pixel_values).requires_grad_()
    changed = replace(
        batch,
        model_kwargs={"images": replace(images, pixel_values=pixels)},
    )

    # Exclude the indexer's training-only auxiliary gradient from the isolation check.
    model.eval()
    changed_logits = _forward(model, changed)
    (own_grad,) = torch.autograd.grad(
        changed_logits[image_doc].square().sum(), pixels, retain_graph=True
    )
    (cross_grad,) = torch.autograd.grad(changed_logits[text_doc].square().sum(), pixels)
    assert own_grad.abs().max().item() > 0
    assert cross_grad.count_nonzero().item() == 0

    # Changing the image can change MoE group sizes and FP32 rounding.
    original_logits = _forward(model, batch).detach()
    image_delta = original_logits[image_doc] - changed_logits[image_doc]
    assert image_delta.abs().max().item() > 1e-6
    torch.testing.assert_close(
        original_logits[text_doc], changed_logits[text_doc], atol=1e-6, rtol=0
    )

    model.train()
    logits = _forward(model, batch)
    torch.nn.functional.cross_entropy(logits, batch.labels).backward()
    for name in (
        "vision.patch_embed.weight",
        "vision.image_newline",
        "vision.aligner_w2.weight",
        "layers.0.attention.wkv.weight",
        "lm_head.weight",
    ):
        grad = model.get_parameter(name).grad
        assert grad is not None and torch.isfinite(grad).all(), name
        assert grad.abs().max().item() > 0, name


_REMAT_POLICIES = pytest.mark.parametrize(
    "policy",
    [DefaultActivationRematConfig(), FullActivationRematConfig()],
    ids=["default", "full"],
)


@_REMAT_POLICIES
def test_vision_engram_mask_history_and_remat(configs, tmp_path, policy):
    vision, collator = configs
    torch.manual_seed(71)
    # Match TestTokenizer's ASCII IDs, leaving the image ID outside token_map.
    tokenizer = Tokenizer(WordLevel({chr(i): i for i in range(128)}))
    tokenizer.save(str(tmp_path / "tokenizer.json"))
    config = _make_v41_config(
        vision_test_spec(max_context_length=32, enable_engram=True),
        ParallelismConfig(),
        engram_tokenizer_path=str(tmp_path),
    )
    model = replace(config, vision=vision).build()
    model.init_states()
    assert model.engram_hash.layout.layer_ids == (1,)
    assert vision.image_token_id >= model.engram_hash.token_map.numel()

    # A single placeholder within the look-back window must stop all older
    # history, even when the caller supplies no padding mask.
    tokens = torch.tensor([ord("a"), vision.image_token_id, ord("b"), ord("c")])
    hashes, mask = model._engram_hashes(tokens, None, None)
    assert mask.tolist() == [True, False, True, True]
    isolated = model.engram_hash(tokens[2:], torch.zeros_like(tokens[2:]))
    torch.testing.assert_close(hashes[2:], isolated)

    batch = _mixed_batch(collator)
    valid = ~batch.padding_mask & batch.input.ne(vision.image_token_id)

    def check_gate(module, inputs, output):
        residual, _, token_mask = inputs
        torch.testing.assert_close(token_mask, valid)
        torch.testing.assert_close(output[~valid], residual[~valid], atol=0, rtol=0)
        assert not torch.equal(output[valid], residual[valid])

    engram = model.layers["1"].engram
    with engram.register_forward_hook(check_gate), torch.no_grad():
        _forward(model, batch)

    _assert_remat_matches_eager(model, batch, policy)
    for name in (
        "layers.1.engram.embed.weight",
        "layers.1.engram.wkv.weight",
        "vision.patch_embed.weight",
        "lm_head.weight",
    ):
        grad = model.get_parameter(name).grad
        assert torch.isfinite(grad).all() and grad.count_nonzero() > 0, name


@_REMAT_POLICIES
@pytest.mark.parametrize("with_vision", [True, False], ids=["mixed", "text"])
def test_vision_and_decoder_remat_matches_eager(configs, policy, with_vision):
    vision, collator = configs
    torch.manual_seed(71)
    if with_vision:
        config = _make_v41_config(
            vision_test_spec(max_context_length=32), ParallelismConfig()
        )
        model = replace(config, vision=vision).build()
        batch = _mixed_batch(collator)
    else:
        # Include the initial SWA and both forms of state reuse missing from
        # the three-layer test model. Every checkpoint must return only tensors.
        spec = replace(
            vision_test_spec(max_context_length=32),
            n_layers=6,
            compress_ratios=(0, 2, 2, 1, 1, 1),
            kv_source_layers=(1, 3),
            index_source_layers=(1, 3, 5),
            candidate_source_layer=3,
        )
        model = _make_v41_config(spec, ParallelismConfig()).build()
        batch = collator([{"text": "abc"}, {"text": "efg"}])
    model.init_states()
    _assert_remat_matches_eager(model, batch, policy)


def _assert_remat_matches_eager(model, batch, policy):
    def step():
        model.zero_grad(set_to_none=True)
        logits = _forward(model, batch)
        torch.nn.functional.cross_entropy(logits, batch.labels).backward()
        grads = {name: p.grad for name, p in model.named_parameters()}
        assert all(grad is not None for grad in grads.values())
        return logits.detach(), grads

    replayed = set()

    def record_replay(module, inputs):
        if remat.is_recomputing():
            replayed.add(module)

    probes = {layer.attention_norm for layer in model.layers.values()}
    probes.update(
        layer.engram for layer in model.layers.values() if layer.engram is not None
    )
    if model.vision is not None:
        probes.update(block.norm1 for block in model.vision.blocks)
    for module in probes:
        module.register_forward_pre_hook(record_replay)

    previous_mode = torch.get_deterministic_debug_mode()
    try:
        torch.use_deterministic_algorithms(True)
        expected = step()
        policy.apply(model)
        for encoder_fqn in model.multimodal_encoder_fqns:
            if (encoder := getattr(model, encoder_fqn)) is not None:
                policy.apply(encoder)
        torch.testing.assert_close(step(), expected, atol=0, rtol=0)
        assert replayed == probes
    finally:
        torch.set_deterministic_debug_mode(previous_mode)
