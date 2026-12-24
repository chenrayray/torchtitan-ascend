# SPDX-License-Identifier: BSD-3-Clause

"""Full-size parity against an independently prepared Transformers checkpoint."""

import hashlib
import json
import os
import resource
import time
from pathlib import Path

import pytest
import torch
import torch.distributed.checkpoint as dcp

from torchtitan_ascend.experiments.qwen4_sft.model import (
    Qwen4TextModel,
    Qwen4TextStateDictAdapter,
)


def test_qwen4_reference_parity():
    from transformers import AutoTokenizer, Qwen4MoeForConditionalGeneration
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    base_path = os.environ.get("QWEN4_BF16_WEIGHTS")
    reference_path = os.environ.get("QWEN4_REFERENCE_WEIGHTS")
    if not base_path or not reference_path:
        pytest.skip("Requires the independently prepared full-size checkpoints")
    t0 = time.monotonic()
    torch.manual_seed(20261205)
    tokenizer = AutoTokenizer.from_pretrained(
        base_path, local_files_only=True, trust_remote_code=True, use_fast=False
    )
    encoder = get_class_from_dynamic_module(
        "encoding_qwen4.Qwen4ChatEncoder", base_path, local_files_only=True
    )(tokenizer)
    messages = [
        {"role": "system", "content": "Solve the mathematics problem."},
        {"role": "user", "content": "What is 17 plus 29?"},
        {
            "role": "assistant",
            "content": r"Adding 17 and 29 gives 46. The answer is \boxed{46}.",
        },
    ]
    ids, assistant_labels = encoder.render_tokens_and_labels(
        messages, reasoning_effort="off"
    )
    inputs = torch.tensor(ids[:-1])
    labels = torch.tensor(assistant_labels[1:])
    attention = torch.ones_like(inputs).unsqueeze(0)

    config = Qwen4TextModel.Config(weights_path=base_path)
    with torch.device("meta"):
        model = config.build()
    model.to_empty(device="cpu")
    with torch.no_grad():
        model.init_states()
    adapter = Qwen4TextStateDictAdapter(config, base_path)
    weights = adapter.to_hf(model.state_dict())
    dcp.load(
        weights, storage_reader=adapter.get_hf_storage_reader(base_path), no_dist=True
    )
    result = model.load_state_dict(adapter.from_hf(weights), strict=False)
    assert set(result.missing_keys) == model._expected_lora
    assert not result.unexpected_keys
    model.eval()
    with torch.inference_mode():
        actual = model(inputs, attention_mask=attention).float()
    del weights, model

    reference = Qwen4MoeForConditionalGeneration.from_pretrained(
        reference_path,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="eager",
        experts_implementation="eager",
        use_kernels=False,
    ).eval()
    with torch.inference_mode():
        expected = (
            reference(
                input_ids=inputs.unsqueeze(0), attention_mask=attention, use_cache=False
            )
            .logits[0]
            .float()
        )
    actual_loss = torch.nn.functional.cross_entropy(actual, labels)
    expected_loss = torch.nn.functional.cross_entropy(expected, labels)
    record = {
        "device": "cpu",
        "torch": torch.__version__,
        "tokens": inputs.numel(),
        "supervised_tokens": int((labels != -100).sum()),
        "token_ids_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
        "max_abs_logit_diff": (actual - expected).abs().max().item(),
        "actual_loss_fp32": actual_loss.item(),
        "reference_loss_fp32": expected_loss.item(),
        "seconds": time.monotonic() - t0,
        "cpu_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    print(json.dumps(record), flush=True)
    receipt = os.environ.get("QWEN4_PARITY_RECEIPT")
    if receipt:
        Path(receipt).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    assert torch.isfinite(actual).all() and torch.isfinite(expected).all()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(actual_loss, expected_loss, rtol=0, atol=0)
