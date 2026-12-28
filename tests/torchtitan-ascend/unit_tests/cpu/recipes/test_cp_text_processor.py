# SPDX-License-Identifier: BSD-3-Clause
"""CPU checks for the cross-document CP text-alignment processor."""

from types import SimpleNamespace

import numpy as np

import torchtitan_ascend

torchtitan_ascend.setup()

from torchtitan_ascend_recipes.models.deepseek_v4_1 import (
    _AlignedTextProcessor,
    _pad_token_id,
)


class _FakeTokenizer:
    _hf_config = {"pad_token": "<|pad|>"}

    def encode(self, text, *, add_bos=True, add_eos=True):
        del text, add_bos, add_eos
        return [10, 11, 12, 13, 14, 15]

    def token_to_id(self, token):
        return 2001 if token == "<|pad|>" else None


def _processor(*, alignment=2):
    return _AlignedTextProcessor(
        _AlignedTextProcessor.Config(alignment=alignment),
        context=SimpleNamespace(tokenizer=_FakeTokenizer()),
    )


def test_pads_and_leaves_aligned_documents_alone():
    assert _pad_token_id(_FakeTokenizer()) == 2001

    padded = _processor()({"text": "x"}, np.random.default_rng(0))
    assert padded is not None
    # TextProcessor drops the final token: 6 tokenizer ids -> 5 model tokens.
    assert len(padded.input_ids) == 6
    assert padded.input_ids[-1] == 2001
    assert padded.labels[-1] == -100
    assert padded.padding_mask.tolist() == [False] * 5 + [True]

    aligned = _processor(alignment=1)({"text": "x"}, np.random.default_rng(0))
    assert aligned is not None
    assert len(aligned.input_ids) == 5
    assert aligned.padding_mask is None
