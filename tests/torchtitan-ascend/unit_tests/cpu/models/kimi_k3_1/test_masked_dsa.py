# SPDX-License-Identifier: BSD-3-Clause
"""Check packed DSA mask semantics."""

import torch


def test_selected_key_mask():
    from torchtitan_ascend.overrides.kimi_k3_1.masked_attention import (
        _selected_key_mask,
    )

    indices = torch.tensor([[0, 0, -1], [1, 0, -1], [-1, -1, -1], [3, -1, -1]])
    mask, empty = _selected_key_mask(indices, num_keys=4)
    assert empty.tolist() == [False, False, True, False]
    assert (~mask).tolist() == [
        [True, False, False, False],
        [True, True, False, False],
        [True, False, False, False],
        [False, False, False, True],
    ]
