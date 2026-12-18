# SPDX-License-Identifier: BSD-3-Clause
"""Check the public KDA wrapper's autograd calling convention on CPU."""

import pytest
import torch

from torchtitan_ascend.overrides.common.attention.kda import (
    AscendChunkKDAFunction,
    chunk_kda,
)


def test_kda_autograd_flags_are_positional(monkeypatch):
    calls = []

    def forward(ctx, *args):
        calls.append(args)
        return args[0].clone(), None

    monkeypatch.setattr(AscendChunkKDAFunction, "forward", forward)
    q = torch.randn(1, 4, 2, 128)
    out, state = chunk_kda(
        q,
        q,
        q,
        q,
        q[..., 0],
        use_qk_l2norm_in_kernel=True,
        use_beta_sigmoid_in_kernel=True,
    )
    assert torch.equal(out, q)
    assert state is None
    assert len(calls[0]) == 19
    assert calls[0][-2:] == (True, True)


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"allow_neg_eigval": True}, "allow_neg_eigval"),
        ({"cp_context": object()}, "cp_context"),
        ({"unexpected": True}, "unsupported arguments: unexpected"),
    ],
)
def test_kda_rejects_unsupported_arguments(kwargs, match):
    q = torch.randn(1, 4, 2, 128)
    with pytest.raises(ValueError, match=match):
        chunk_kda(q, q, q, q, q[..., 0], **kwargs)
