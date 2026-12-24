# SPDX-License-Identifier: BSD-3-Clause
"""TorchTitan component overrides for FSDPTurbo vocabulary parallelism."""

from .host_vocab_optimizer import npu_host_vocab_clipper, npu_host_vocab_optim
from .vocab_sharded_embedding import (
    AscendVocabParallelEmbedding,
    npu_vocab_parallel_embedding,
)

__all__ = [
    "AscendVocabParallelEmbedding",
    "npu_host_vocab_clipper",
    "npu_host_vocab_optim",
    "npu_vocab_parallel_embedding",
]
