# SPDX-License-Identifier: BSD-3-Clause

"""Text inputs from the official Qwen4 chat renderer and frozen SFT records."""

from dataclasses import dataclass

import numpy as np
from torchtitan.components.data.dataset import SampleProcessor, TextSequence
from torchtitan.components.loss import IGNORE_INDEX
from torchtitan.components.tokenizer import BaseTokenizer


class Qwen4Tokenizer(BaseTokenizer):
    @dataclass(kw_only=True, slots=True)
    class Config(BaseTokenizer.Config):
        pass

    def __init__(self, config, *, tokenizer_path):
        from transformers import AutoTokenizer

        del config
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_path,
            trust_remote_code=True,
            local_files_only=True,
            use_fast=False,
        )
        self.eos_id = self.tokenizer.eos_token_id

    def encode(self, text, **kwargs):
        return self.tokenizer.encode(text, **kwargs)

    def decode(self, ids, **kwargs):
        return self.tokenizer.decode(ids, **kwargs)

    def get_vocab_size(self):
        return len(self.tokenizer)


class Qwen4AssistantTokens(SampleProcessor):
    """Shift pre-rendered Qwen4 labels once, preserving the assistant-only mask."""

    @dataclass(kw_only=True, slots=True)
    class Config(SampleProcessor.Config):
        context_length: int
        vocab_size: int

    def __init__(self, config, *, context):
        del context
        self.context_length = config.context_length
        self.vocab_size = config.vocab_size

    def __call__(self, sample, rng):
        del rng
        ids = np.asarray(sample["input_ids"], dtype=np.int64)
        labels = np.asarray(sample["labels"], dtype=np.int64)
        if (
            ids.ndim != 1
            or ids.shape != labels.shape
            or not 2 <= ids.size <= self.context_length + 1
        ):
            raise ValueError(
                f"Invalid Qwen4 SFT sequence dimensions for {sample['id']!r}"
            )
        supervised = labels != IGNORE_INDEX
        if labels[0] != IGNORE_INDEX or not np.any(supervised):
            raise ValueError(
                f"Example has no correctly aligned assistant target: {sample['id']!r}"
            )
        if (
            np.any(ids < 0)
            or np.any(ids >= self.vocab_size)
            or not np.array_equal(labels[supervised], ids[supervised])
        ):
            raise ValueError(f"Unexpected tokens or labels for {sample['id']!r}")
        return TextSequence(input_ids=ids[:-1], labels=labels[1:])
