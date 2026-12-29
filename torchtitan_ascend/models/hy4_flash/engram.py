# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.

"""Hashed n-gram Engram memory implemented with device-neutral torch ops."""

from dataclasses import dataclass
from typing import cast

import numpy as np
import torch
import torch.nn as nn
import torch_remat as remat

from torchtitan.models.base.module import Module
from torchtitan.models.common import Linear, RMSNorm, VocabParallelEmbedding


def _fp8_round_trip(x: torch.Tensor) -> torch.Tensor:
    """Apply Engram's per-vector FP8 E4M3 quantization straight-through estimator."""
    info = torch.finfo(torch.float8_e4m3fn)
    scale = x.detach().abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / info.max
    quantized = (x / scale).clamp(-info.max, info.max).to(torch.float8_e4m3fn)
    quantized = quantized.to(x.dtype) * scale
    return x + (quantized - x).detach()


class Hy4EngramEmbedding(Module):
    """One flat embedding table with a distinct row range per hash head."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        head_vocab_sizes: tuple[int, ...]
        embedding_dim: int
        embedding: VocabParallelEmbedding.Config

    def __init__(self, config: Config):
        super().__init__()
        self.head_vocab_sizes = config.head_vocab_sizes
        cast(nn.Module, self).register_buffer(
            "offsets", self.head_offsets(), persistent=False
        )
        self.embedding = config.embedding.build()

    def head_offsets(self) -> torch.Tensor:
        return torch.tensor([0] + list(self.head_vocab_sizes[:-1])).cumsum(0)

    def _init_self_buffers(self, *, buffer_device: torch.device | None = None) -> None:
        if buffer_device is None:
            buffer_device = self.offsets.device
        self.offsets = self.head_offsets().to(buffer_device)

    def forward(self, hash_ids: torch.Tensor) -> torch.Tensor:
        indices = hash_ids.clamp_min(0) + self.offsets
        embeddings = self.embedding(indices)
        return embeddings.masked_fill(hash_ids.unsqueeze(-1) < 0, 0.0)


class Hy4EngramBranchScales(Module):
    """Per-stream scales for the shared Engram value signal."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        hc_mult: int
        dim: int
        param_init: dict | None = None

    def __init__(self, config: Config):
        super().__init__()
        module = cast(nn.Module, self)
        for index in range(config.hc_mult):
            module.register_parameter(str(index), nn.Parameter(torch.empty(config.dim)))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return torch.stack(
            [scale * hidden_states for scale in cast(nn.Module, self).parameters()],
            dim=-2,
        )


class Hy4EngramLayer(Module):
    """Hash, normalize, project, and gate n-gram memory for each hidden stream."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        layer_id: int
        dim: int
        hc_mult: int
        max_ngram_size: int
        n_head_per_ngram: int
        n_embed_per_ngram: int
        head_vocab_sizes: tuple[tuple[int, ...], ...]
        pad_id: int
        lookup_table_size: int
        fp8_embedding: bool
        seed: int
        multi_head_embedding: Hy4EngramEmbedding.Config
        lookup_per_head_norms: tuple[RMSNorm.Config, ...]
        value_proj: Linear.Config
        key_projs: tuple[Linear.Config, ...]
        norm_key: tuple[RMSNorm.Config, ...]
        norm_query: tuple[RMSNorm.Config, ...]
        unified_rmsnorm: RMSNorm.Config
        unified_per_hc_scales: Hy4EngramBranchScales.Config
        param_init: dict | None = None

    def __init__(self, config: Config):
        super().__init__()
        self.layer_id = config.layer_id
        self.hidden_size = config.dim
        self.hc_mult = config.hc_mult
        self.max_ngram_size = config.max_ngram_size
        self.n_head_per_ngram = config.n_head_per_ngram
        self.fp8_embedding = config.fp8_embedding
        self.pad_id = config.pad_id
        self.seed = config.seed
        flat_vocab_sizes = tuple(
            size for order in config.head_vocab_sizes for size in order
        )
        self.num_hash_heads = len(flat_vocab_sizes)
        self._head_vocab_sizes = flat_vocab_sizes
        module = cast(nn.Module, self)
        module.register_buffer(
            "head_vocab_sizes", torch.tensor(flat_vocab_sizes), persistent=False
        )
        module.register_buffer(
            "lookup_table",
            torch.arange(config.lookup_table_size, dtype=torch.int32),
        )
        module.register_buffer(
            "hash_multipliers",
            self.draw_hash_multipliers(config.lookup_table_size),
            persistent=False,
        )
        self.multi_head_embedding = config.multi_head_embedding.build()
        self.lookup_per_head_norms = nn.ModuleList(
            norm.build() for norm in config.lookup_per_head_norms
        )
        self.value_proj = config.value_proj.build()
        self.key_projs = nn.ModuleList(
            projection.build() for projection in config.key_projs
        )
        self.norm_key = nn.ModuleList(norm.build() for norm in config.norm_key)
        self.norm_query = nn.ModuleList(norm.build() for norm in config.norm_query)
        self.unified_rmsnorm = config.unified_rmsnorm.build()
        self.unified_pre_gamma = nn.Parameter(torch.empty(config.dim))
        self.unified_per_hc_scales = config.unified_per_hc_scales.build()

    def draw_hash_multipliers(self, compressed_vocab_size: int) -> torch.Tensor:
        half_bound = max(1, np.iinfo(np.int64).max // compressed_vocab_size // 2)
        generator = np.random.default_rng(self.seed + 10007 * self.layer_id)
        drawn = generator.integers(
            0, half_bound, size=self.max_ngram_size, dtype=np.int64
        )
        return torch.tensor((drawn * 2 + 1).tolist(), dtype=torch.int64)

    def _init_self_buffers(self, *, buffer_device: torch.device | None = None) -> None:
        if buffer_device is None:
            buffer_device = self.lookup_table.device
        self.head_vocab_sizes = torch.tensor(
            self._head_vocab_sizes, dtype=torch.int64, device=buffer_device
        )
        self.lookup_table = torch.arange(
            self.lookup_table.shape[0], dtype=torch.int32, device=buffer_device
        )
        compressed_vocab_size = int(self.lookup_table.max()) + 1
        self.hash_multipliers = self.draw_hash_multipliers(compressed_vocab_size).to(
            buffer_device
        )

    def load_state_dict(self, state_dict, strict=True, assign=False):
        result = super().load_state_dict(state_dict, strict=strict, assign=assign)
        self.hash_multipliers = self.draw_hash_multipliers(
            int(self.lookup_table.max().item()) + 1
        ).to(self.lookup_table.device)
        return result

    def hash_ngrams(self, ngram_tokens: torch.Tensor) -> torch.Tensor:
        table_size = self.lookup_table.shape[0]
        compressed = self.lookup_table[ngram_tokens.clamp_max(table_size - 1)]
        compressed = torch.where(
            ngram_tokens < table_size,
            compressed,
            self.lookup_table[self.pad_id],
        )
        mixed = compressed.long() * self.hash_multipliers
        hash_ids = []
        for ngram_size in range(2, self.max_ngram_size + 1):
            mix = mixed[..., 0]
            for offset in range(1, ngram_size):
                mix = torch.bitwise_xor(mix, mixed[..., offset])
            order_start = (ngram_size - 2) * self.n_head_per_ngram
            moduli = self.head_vocab_sizes[
                order_start : order_start + self.n_head_per_ngram
            ]
            hash_ids.append(mix.unsqueeze(-1) % moduli)
        return torch.cat(hash_ids, dim=-1)

    def forward(
        self,
        hidden_states: torch.Tensor,
        ngram_tokens: torch.Tensor,
        engram_mask: torch.Tensor,
    ) -> torch.Tensor:
        hash_ids = self.hash_ngrams(ngram_tokens)
        embeddings = self.multi_head_embedding(hash_ids).to(hidden_states.dtype)
        if self.fp8_embedding:
            embeddings = _fp8_round_trip(embeddings)
        embeddings = torch.stack(
            [
                norm(embeddings[..., head, :])
                for head, norm in enumerate(self.lookup_per_head_norms)
            ],
            dim=-2,
        )
        embeddings = embeddings.flatten(start_dim=-2)

        gates = []
        for hc_index in range(self.hc_mult):
            key = self.key_projs[hc_index](embeddings)
            remat.recompute_needs_tensor(key)
            key = self.norm_key[hc_index](key)
            query = self.norm_query[hc_index](hidden_states.select(-2, hc_index))
            gate = (key * query).sum(dim=-1) * self.hidden_size**-0.5
            gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
            gates.append(gate.sigmoid())
        gates = torch.stack(gates, dim=-1).unsqueeze(-1)

        value = self.value_proj(embeddings)
        remat.recompute_needs_tensor(value)
        main_signal = self.unified_pre_gamma * self.unified_rmsnorm(value)
        branch = self.unified_per_hc_scales(main_signal)
        engram_output = gates * main_signal.unsqueeze(-2) + branch
        return engram_output.masked_fill(~engram_mask.unsqueeze(-1).unsqueeze(-1), 0.0)


__all__ = [
    "Hy4EngramBranchScales",
    "Hy4EngramEmbedding",
    "Hy4EngramLayer",
]
