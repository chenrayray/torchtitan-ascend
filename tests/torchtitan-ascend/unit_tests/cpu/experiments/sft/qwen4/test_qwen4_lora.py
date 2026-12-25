# SPDX-License-Identifier: BSD-3-Clause

import json

import numpy as np
import pytest
import torch
import torch.distributed.checkpoint as dcp
from safetensors import safe_open
from safetensors.torch import save_file
from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict

from torchtitan_ascend.experiments.sft.qwen4.checkpoint import (
    digest,
    INDEX_NAME,
    TEXT_PREFIX,
)
from torchtitan_ascend.experiments.sft.qwen4.data import Qwen4AssistantTokens
from torchtitan_ascend.experiments.sft.qwen4.model import (
    Qwen4ActivationRematConfig,
    Qwen4TextModel,
)
from torchtitan_ascend.experiments.sft.qwen4.prepare_bf16 import (
    block_dequantize,
    write_ngram,
)


def test_checkpoint_scales_are_applied_in_fp32(tmp_path):
    block = torch.ones((132, 130), dtype=torch.float32).to(torch.float8_e4m3fn)
    scales = torch.tensor([[0.0123, 0.11], [0.42, 2.17]], dtype=torch.float32)
    dequantized = block_dequantize(block, scales)
    assert dequantized.dtype == torch.bfloat16
    for row in range(2):
        for column in range(2):
            torch.testing.assert_close(
                dequantized[row * 128, column * 128],
                scales[row, column].bfloat16(),
                rtol=0,
                atol=0,
            )
    chunks = {f"part.{i}": block[: i + 1, :8] for i in range(3)}
    scale = torch.tensor(0.005126953125)
    table = tmp_path / "table.safetensors"
    write_ngram(table, "weight", list(chunks), (6, 8), scale, chunks.__getitem__)
    expected = (
        torch.cat([part.float() for part in chunks.values()]).mul(scale).bfloat16()
    )
    with safe_open(table, framework="pt") as actual:
        torch.testing.assert_close(
            actual.get_tensor("weight"), expected, rtol=0, atol=0
        )


def test_assistant_labels_are_shifted_once():
    processor = Qwen4AssistantTokens.Config(context_length=4, vocab_size=32).build(
        context=None
    )
    row = {"id": "sample", "input_ids": [3, 5, 7, 11], "labels": [-100, -100, 7, 11]}
    sample = processor(row, np.random.default_rng(1))
    np.testing.assert_array_equal(sample.input_ids, [3, 5, 7])
    np.testing.assert_array_equal(sample.labels, [-100, 7, 11])
    with pytest.raises(ValueError, match="Unexpected tokens"):
        processor({**row, "labels": [-100, -100, 8, 11]}, np.random.default_rng(1))


@pytest.fixture
def reference_fixture(tmp_path):
    # The Qwen4 reference configs and model only exist from transformers 5.26;
    # environments with an older release skip the two cases using this fixture.
    pytest.importorskip(
        "transformers.models.qwen4_moe.modeling_qwen4_moe",
        reason="Qwen4 reference model requires transformers 5.26",
    )
    from transformers import Qwen4MoeConfig, Qwen4MoeTextConfig
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextModel

    torch.manual_seed(42)
    text = Qwen4MoeTextConfig(
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        layer_types=["linear_attention", "full_attention"],
        max_position_embeddings=64,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_conv_kernel_dim=4,
        num_experts=2,
        num_experts_per_tok=1,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        hc_count=2,
        hc_lowrank=8,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=8,
        indexer_budget=4,
        indexer_compress_ratio=4,
        ngram_size=3,
        heads_per_ngram=2,
        ngram_vocab_size_base=64,
        make_ngram_vocab_size_divisible_by=8,
        ple_layer_ids=[1],
        ple_embed_dim=16,
        ple_conv_kernel_size=4,
        bos_token_id=1,
        eos_token_id=63,
        pad_token_id=0,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.5,
            "mrope_section": [2, 1, 1],
        },
        tie_word_embeddings=False,
        use_cache=False,
    )
    config = Qwen4MoeConfig(text_config=text)
    config.save_pretrained(tmp_path)
    text._attn_implementation = "eager"
    text._experts_implementation = "eager"
    reference = Qwen4MoeTextModel(text).bfloat16().eval()
    rope = reference.rotary_emb
    rope.inv_freq, _ = rope.compute_default_rope_parameters(text)
    rope.original_inv_freq = rope.inv_freq.clone()
    head = torch.nn.Linear(32, 64, bias=False, dtype=torch.bfloat16)
    state = {
        **{
            f"{TEXT_PREFIX}{name}": tensor
            for name, tensor in reference.state_dict().items()
        },
        "lm_head.weight": head.weight.detach(),
    }
    save_file(state, tmp_path / "model.safetensors")
    (tmp_path / INDEX_NAME).write_text(
        json.dumps({"weight_map": dict.fromkeys(state, "model.safetensors")})
    )
    (tmp_path / "qwen4_training_weights.json").write_text(
        json.dumps({"index_sha256": digest(tmp_path / INDEX_NAME)})
    )
    return tmp_path, reference, head, state


def test_reference_logits_and_fp32_adapter_update(reference_fixture):
    path, reference, head, state = reference_fixture
    config = Qwen4TextModel.Config(
        weights_path=str(path), rank=2, alpha=4, debug_fixture=True
    )
    with torch.device("meta"):
        model = config.build()
    parameters, flops = config.get_nparams_and_flops(model, 24)
    assert parameters > 0 and flops > 0
    model.to_empty(device="cpu")
    with torch.no_grad():
        model.init_states()
    missing = model.load_state_dict(state, strict=False)
    assert not missing.unexpected_keys
    assert len(missing.missing_keys) == 8
    assert all(".lora_" in name for name in missing.missing_keys)
    tokens = torch.arange(1, 25, dtype=torch.long)
    attention = torch.ones_like(tokens).unsqueeze(0)
    with torch.no_grad():
        expected = head(
            reference(tokens.unsqueeze(0), attention_mask=attention).last_hidden_state
        ).squeeze(0)
        torch.testing.assert_close(
            model(tokens, attention_mask=attention), expected, rtol=0, atol=0
        )

    adapters = {
        name: param for name, param in model.named_parameters() if param.requires_grad
    }
    before = {name: p.detach().clone() for name, p in adapters.items()}
    assert set(adapters) == set(missing.missing_keys)
    optim = torch.optim.AdamW(adapters.values(), lr=1e-3)
    logits = model(tokens, attention_mask=attention)
    target = torch.cat((torch.full((12,), -100), tokens[12:]))
    loss = torch.nn.functional.cross_entropy(logits.float(), target)
    assert loss.dtype == torch.float32 and loss.isfinite()
    loss.backward()
    assert all(
        p.grad is not None and p.grad.dtype == torch.float32 for p in adapters.values()
    )
    assert any(p.grad.count_nonzero() for p in adapters.values())
    optim.step()
    assert all(
        state["exp_avg"].dtype == torch.float32 for state in optim.state.values()
    )
    assert any(not torch.equal(before[name], p) for name, p in adapters.items())
    assert all(
        param.grad is None and torch.equal(param, state[name])
        for name, param in model.named_parameters()
        if name not in adapters
    )

    with torch.no_grad():
        saved_logits = model(tokens, attention_mask=attention).clone()
    native = path / "native-checkpoint"
    state_model, state_optim = get_state_dict(model, optim)
    dcp.save({"model": state_model, "optim": state_optim}, checkpoint_id=native)
    for param in adapters.values():
        param.detach().zero_()
        optim.state[param]["exp_avg"].zero_()
    state_model, state_optim = get_state_dict(model, optim)
    restored = {"model": state_model, "optim": state_optim}
    dcp.load(restored, checkpoint_id=native, no_dist=True)
    set_state_dict(
        model,
        optim,
        model_state_dict=restored["model"],
        optim_state_dict=restored["optim"],
    )
    with torch.no_grad():
        torch.testing.assert_close(
            model(tokens, attention_mask=attention), saved_logits, rtol=0, atol=0
        )
    assert any(item["exp_avg"].count_nonzero() for item in optim.state.values())


def test_single_card_ple_placement_and_recomputation(reference_fixture):
    path, _, _, state = reference_fixture
    config = Qwen4TextModel.Config(
        weights_path=str(path),
        rank=2,
        debug_fixture=True,
        ple_cpu_offload=True,
        trim_right_padding=True,
    )
    with torch.device("meta"):
        model = config.build()
    model.to_empty(device="meta")
    ple = model.model.language_model.layers[0].ple.ple_embedding
    assert ple.ngram_embedding.weight.device.type == "cpu"
    assert not ple.ngram_embedding.weight.requires_grad
    assert model.lm_head.weight.device.type == "meta"
    model.to_empty(device="cpu")
    with torch.no_grad():
        model.init_states()
    model.load_state_dict(state, strict=False)
    model.train()
    inputs = {
        "input": torch.tensor([1, 2, 3, 4, 0, 0]),
        "labels": torch.tensor([-100, -100, 4, 5, -100, -100]),
        "padding_mask": torch.tensor([False, False, False, False, True, True]),
    }
    tokens, labels, model_kwargs, _ = model.preprocess_inputs(inputs)
    assert tokens.tolist() == [1, 2, 3, 4] and labels.tolist() == [-100, -100, 4, 5]
    expected = model(inputs["input"], attention_mask=~inputs["padding_mask"][None])
    Qwen4ActivationRematConfig().apply(model)
    actual = model(tokens, **model_kwargs)
    torch.testing.assert_close(actual, expected[: len(tokens)], rtol=0, atol=0)
    torch.nn.functional.cross_entropy(actual.float(), labels).backward()
    assert all(
        param.grad is not None for param in model.parameters() if param.requires_grad
    )


def test_single_device_lora_resolves_frozen_experts(tmp_path, monkeypatch):
    from torchtitan.config.override import apply_overrides

    from torchtitan_ascend.experiments.sft.qwen4.overrides.frozen_experts import (
        AscendQwen4FrozenExperts,
    )
    from torchtitan_ascend_recipes.experiments.sft.qwen4 import (
        qwen4_fp8_source_lora_sft_one_npu,
    )

    (tmp_path / "config.json").write_text('{"text_config": {"vocab_size": 256}}')
    monkeypatch.setenv("QWEN4_BF16_WEIGHTS", str(tmp_path))
    monkeypatch.setenv("QWEN4_SFT_TOKEN_DATA", str(tmp_path / "tokens.jsonl"))
    config = qwen4_fp8_source_lora_sft_one_npu()
    apply_overrides(config.override, config)
    assert isinstance(config.model, AscendQwen4FrozenExperts.Config)
    assert config.model.ple_cpu_offload and not config.model.ple_vocab_shard
