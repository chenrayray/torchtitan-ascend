# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2023 DeepSeek
# Ported from the DeepSeek-V4.1-Flash reference inference code. See LICENSE.

"""Conditional n-gram memory ported from the V4.1-Flash inference code."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from functools import partial
from typing import Any, cast, TYPE_CHECKING

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_remat as remat

from torchtitan.models.base.module import Module
from torchtitan.models.common import Linear
from torchtitan.models.common.embedding import VocabParallelEmbedding

from .engram_fp8 import fp8_row_ste

logger = logging.getLogger(__name__)

_WKV_PARAM_INIT = {"weight": partial(nn.init.trunc_normal_, std=0.02)}


def find_next_prime(start: int, seen_primes: set[int]) -> int:
    """The smallest prime above ``start`` not yet handed out."""
    from sympy import isprime

    candidate = start + 1
    while not isprime(candidate) or candidate in seen_primes:
        candidate += 1
    return candidate


def compute_hash_multipliers(
    layer_ids: tuple[int, ...],
    max_ngram_size: int,
    compressed_vocab_size: int,
) -> torch.Tensor:
    """One odd, int64-safe multiplier per (layer, lookback), from a per-layer
    RNG with the fixed seed the released tables were hashed with."""
    max_long = np.iinfo(np.int64).max
    multiplier_bound = max(1, (max_long // compressed_vocab_size) // 2)
    rows = []
    for layer_id in layer_ids:
        generator = np.random.default_rng(10007 * layer_id)
        values = generator.integers(
            low=0,
            high=multiplier_bound,
            size=(max_ngram_size,),
            dtype=np.int64,
        )
        rows.append(torch.tensor(values * 2 + 1))
    return torch.stack(rows)


@dataclass(frozen=True)
class EngramLayout:
    """Bucket layout of the n-gram hash tables, field-for-field as upstream."""

    max_ngram_size: int
    layer_ids: tuple[int, ...]
    num_embeddings: tuple[int, ...]  # table rows, per engram layer
    primes: tuple[
        tuple[tuple[int, ...], ...], ...
    ]  # [layer][n-gram size][head] bucket modulus
    n_heads: int
    head_dim: int

    @property
    def n_hash_cols(self) -> int:
        """Rows fetched per token per layer: one per (n-gram order, head) pair."""
        return (self.max_ngram_size - 1) * self.n_heads

    @property
    def flat_primes(self) -> list[list[int]]:
        """``[layer][flat (order, head) column]`` bucket sizes, in hash output order."""
        return [[p for per_ngram in layer for p in per_ngram] for layer in self.primes]

    def layer_offsets(self) -> torch.Tensor:
        """``[n_layers, n_hash_cols]`` int64 row offsets into each layer's flat table."""
        offsets = [np.cumsum([0, *sizes[:-1]]) for sizes in self.flat_primes]
        return torch.tensor(np.array(offsets), dtype=torch.int64)

    def check_consistency(self) -> None:
        """Assert the prime allocation matches the configured table sizes."""
        flat = self.flat_primes
        for layer_index, sizes in enumerate(flat):
            total = int(sum(sizes))
            expected = self.num_embeddings[layer_index]
            if total != expected:
                raise ValueError(
                    f"engram layer {self.layer_ids[layer_index]}: sum of bucket primes "
                    f"{total} != engram_num_embeddings {expected}; the prime allocation "
                    "does not match the checkpoint layout"
                )
        all_primes = [p for sizes in flat for p in sizes]
        if len(all_primes) != len(set(all_primes)):
            raise ValueError(
                "bucket primes are not disjoint across (layer, order, head)"
            )


def _allocate_bucket_primes(
    num_layers: int, max_ngram_size: int, n_heads: int, vocab_size: int
) -> tuple[tuple[tuple[int, ...], ...], ...]:
    """``[layer][n-gram size][head]`` bucket moduli, the hub spec's allocation."""
    primes, seen = [], set()
    for _ in range(num_layers):
        per_ngram = []
        for _ in range(max_ngram_size - 1):
            sizes, current = [], vocab_size - 1
            for _ in range(n_heads):
                current = find_next_prime(current, seen)
                seen.add(current)
                sizes.append(current)
            per_ngram.append(tuple(sizes))
        primes.append(tuple(per_ngram))
    return tuple(primes)


def build_engram_layout(
    source: Any, *, derive_num_embeddings: bool = False
) -> EngramLayout | None:
    """Build and consistency-check the layout from the ``engram_*`` fields.

    ``derive_num_embeddings`` takes the table sizes from the prime
    allocation (debug flavor) instead of the stored ones.
    """
    layer_ids = tuple(source.engram_layer_ids)
    if not layer_ids:
        return None  # upstream from_args: no engram layers -> no layout
    if derive_num_embeddings:
        # debug flavor: derive the table sizes from the prime allocation itself
        logger.warning(
            "engram_num_embeddings derived from the prime allocation "
            "(debug flavor); nothing here is weight-compatible with a "
            "released checkpoint"
        )
    primes = _allocate_bucket_primes(
        len(layer_ids),
        source.engram_max_ngram_size,
        source.engram_n_heads,
        source.engram_vocab_size,
    )
    num_embeddings: tuple[int, ...] = (
        tuple(sum(p for per_ngram in layer for p in per_ngram) for layer in primes)
        if derive_num_embeddings
        else tuple(source.engram_num_embeddings)
    )
    layout = EngramLayout(
        max_ngram_size=source.engram_max_ngram_size,
        layer_ids=layer_ids,
        num_embeddings=num_embeddings,
        primes=primes,
        n_heads=source.engram_n_heads,
        head_dim=source.engram_head_dim,
    )
    layout.check_consistency()
    return layout


def build_compressed_token_map(tokenizer) -> tuple[list[int], int]:
    """Map every token id onto a smaller id space where tokens that normalize alike collapse together."""
    from tokenizers import normalizers, Regex

    # a private-use char keeps a single-space token from collapsing to
    # the empty string and merging with unrelated tokens
    sentinel = "\ue000"
    normalizer = normalizers.Sequence(
        [
            normalizers.NFKC(),
            normalizers.NFD(),
            normalizers.StripAccents(),
            normalizers.Lowercase(),
            normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
            normalizers.Replace(Regex(r"^ $"), sentinel),
            normalizers.Strip(),
            normalizers.Replace(sentinel, " "),
        ]
    )

    # the raw Rust tokenizer, matching what training decodes with
    vocab_size = tokenizer.get_vocab_size(with_added_tokens=True)
    key_to_new: dict[str, int] = {}
    lookup = [0] * vocab_size
    for token_id in range(vocab_size):
        text = tokenizer.decode([token_id], skip_special_tokens=False)
        if "\ufffd" in text:
            # partial UTF-8 byte token: key it by its raw form
            key = tokenizer.id_to_token(token_id)
        else:
            normalized = normalizer.normalize_str(text)
            key = normalized if normalized else text

        new_id = key_to_new.get(key)
        if new_id is None:
            new_id = len(key_to_new)
            key_to_new[key] = new_id
        lookup[token_id] = new_id

    return lookup, len(key_to_new)


def load_engram_tokenizer(tokenizer_path: str | None):
    """Load the tokenizer defining the compressed vocab (the hash space)."""
    if tokenizer_path is None:
        raise ValueError(
            "engram layers require the tokenizer that defines the compressed "
            "vocab (every hash multiplier derives from it); pass "
            "engram_tokenizer_path to build_model_config"
        )
    from tokenizers import Tokenizer

    path = os.path.join(tokenizer_path, "tokenizer.json")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"engram tokenizer file not found: {path} (pass the directory "
            "containing tokenizer.json as engram_tokenizer_path)"
        )
    return Tokenizer.from_file(path)


class NgramHashState(Module):
    """Model-level n-gram hasher: packed ids -> per-layer table row ids.

    One instance shared by every engram layer. The tokenizer is read in
    ``_init_self_buffers`` so meta-device construction needs no local files.
    """

    DEAD = -1

    # buffers registered in __init__, declared for the lint-time type checker
    primes: torch.Tensor
    offsets: torch.Tensor
    multipliers: torch.Tensor
    token_map: torch.Tensor
    pad_id: int

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        engram_layer_ids: tuple[int, ...]
        engram_num_embeddings: tuple[int, ...]
        engram_max_ngram_size: int = 4
        engram_vocab_size: int = 16_000_000
        engram_n_heads: int = 8
        engram_head_dim: int = 256
        engram_pad_id: int = 2
        # None: derive from the tokenizer; an int is asserted against it
        engram_compressed_vocab_size: int | None = None
        tokenizer_path: str | None = None
        derive_num_embeddings: bool = False
        # the shared instance from build_model_config; None -> built from
        # the engram_* fields
        layout: "EngramLayout | None" = None

    def __init__(self, config: Config):
        super().__init__()
        layout = config.layout or build_engram_layout(
            config, derive_num_embeddings=config.derive_num_embeddings
        )
        if layout is None:
            raise ValueError("NgramHashState requires engram_layer_ids")
        self.layout = layout
        # the tokenizer is a weight-space constant; it is read in
        # _init_self_buffers so meta construction needs no local files
        self._tokenizer_path = config.tokenizer_path
        self._expected_compressed_vocab_size = config.engram_compressed_vocab_size
        self._engram_pad_id = config.engram_pad_id
        module = cast(nn.Module, self)
        module.register_buffer(
            "primes", torch.tensor(layout.primes, dtype=torch.int64), persistent=False
        )
        module.register_buffer("offsets", layout.layer_offsets(), persistent=False)

    def _init_self_buffers(self, *, buffer_device: torch.device | None = None) -> None:
        if buffer_device is None:
            # after to_empty(), the existing buffers record the target device
            buffer_device = self.primes.device
        tokenizer = load_engram_tokenizer(self._tokenizer_path)
        token_map, compressed_vocab_size = build_compressed_token_map(tokenizer)
        if (
            self._expected_compressed_vocab_size is not None
            and compressed_vocab_size != self._expected_compressed_vocab_size
        ):
            raise ValueError(
                f"tokenizer compressed vocab {compressed_vocab_size} != "
                f"engram_compressed_vocab_size "
                f"{self._expected_compressed_vocab_size}; every hash multiplier "
                "derives from this size, so a mismatch silently rehashes the "
                "whole engram table"
            )
        self.pad_id = int(token_map[self._engram_pad_id])
        module = cast(nn.Module, self)
        with torch.device(buffer_device):
            module.register_buffer(
                "primes",
                torch.tensor(self.layout.primes, dtype=torch.int64),
                persistent=False,
            )
            module.register_buffer(
                "offsets", self.layout.layer_offsets(), persistent=False
            )
            module.register_buffer(
                "multipliers",
                compute_hash_multipliers(
                    self.layout.layer_ids,
                    self.layout.max_ngram_size,
                    compressed_vocab_size,
                ),
                persistent=False,
            )
            module.register_buffer(
                "token_map",
                torch.tensor(token_map, dtype=torch.int64),
                persistent=False,
            )

    def forward(
        self,
        input_ids: torch.Tensor,
        doc_ids: torch.Tensor,
        token_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Hash the n-grams ending at every packed position.

        Returns ``[T, n_engram_layers, n_hash_cols]`` row ids into the flat
        per-layer tables (offsets added).
        """
        if input_ids.ndim != 1:
            raise ValueError(
                f"input_ids must be packed 1-D [T], got shape {tuple(input_ids.shape)}"
            )
        if doc_ids.shape != input_ids.shape:
            raise ValueError("doc_ids must align with input_ids")
        # no content validation: a Python branch on tensor values is a host
        # sync on every microbatch (doc_ids are non-negative by construction)

        device = input_ids.device
        compressed = self.token_map[input_ids]
        if token_mask is not None:
            compressed = torch.where(token_mask, compressed, self.DEAD)

        total = input_ids.shape[0]
        tokens: list[torch.Tensor] = []
        blocked = torch.zeros(total, dtype=torch.bool, device=device)
        for shift in range(self.layout.max_ngram_size):
            # out-of-range slots read DEAD, like inference's `positions < shift`
            source = F.pad(compressed, (shift, 0), value=self.DEAD)[:total]
            doc = F.pad(doc_ids, (shift, 0), value=-1)[:total]
            blocked = blocked | (doc != doc_ids) | (source == self.DEAD)
            tokens.append(torch.where(blocked, self.pad_id, source))
        tokens_t = torch.stack(tokens, dim=-1)  # [T, max_ngram_size]

        # the running XOR after step i is the hash of the (i+1)-gram; each
        # order lands in its own prime-sized bucket range
        products = tokens_t.unsqueeze(1) * self.multipliers  # [T, n_layers, max_ngram]
        rolling, hashes = products[..., 0], []
        for i in range(1, self.layout.max_ngram_size):
            rolling = torch.bitwise_xor(rolling, products[..., i])
            hashes.append(rolling.unsqueeze(-1) % self.primes[:, i - 1])
        return torch.cat(hashes, dim=-1) + self.offsets


class EngramEmbedding(VocabParallelEmbedding):
    """The engram table as torchtitan's vocab-parallel embedding: the local
    half of the inference code's ``ParallelEngramEmbedding``, with the fp8
    STE on the gathered rows.

    The table must be divisible by the TP degree (VocabParallelEmbedding.forward ranges
    ids by ceil chunks while the framework shards with torch.chunk; dead-row
    padding via ``EngramLayer.Config.pad_table_rows_to``, and the generic
    even-sharding validation rejects anything else); quantizing partial
    rows and reducing is bit-identical to reducing first (``STE(0) == 0``).
    """

    # declared for the lint-time type checker (nn.Embedding owns these)
    weight: torch.Tensor
    num_embeddings: int

    @dataclass(kw_only=True, slots=True)
    class Config(VocabParallelEmbedding.Config):
        # simulate the hub's fp8 storage on the gathered rows (STE)
        fp8_embed: bool = True

        if TYPE_CHECKING:
            # Inherited from TorchTitan; keep runtime dataclass fields unchanged.
            num_embeddings: int
            embedding_dim: int

    def __init__(self, config: Config):
        super().__init__(config)
        self.fp8_embed = config.fp8_embed

    def reset_parameters(self) -> None:
        # O(1) magnitudes keep the UE8M0 scale near the kernel-parity default
        nn.init.normal_(self.weight, std=0.02)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """Vocab-parallel lookup with the fp8 STE on the gathered rows."""
        rows = super().forward(input)
        if self.fp8_embed:
            rows = fp8_row_ste(rows)
        return rows


class EngramLayer(Module):
    """N-gram lookup into the residual stream, gated by match quality; the
    residual add is inside (``h + gate * value``)."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        layer_id: int
        dim: int
        hc_mult: int
        norm_eps: float  # released value: 1e-20 (not the usual RMSNorm 1e-6)
        # engram_* fields carry the config.json names verbatim
        engram_layer_ids: tuple[int, ...]
        engram_num_embeddings: tuple[int, ...]
        engram_max_ngram_size: int = 4
        engram_vocab_size: int = 16_000_000
        engram_n_heads: int = 8
        engram_head_dim: int = 256
        engram_pad_id: int = 2
        # training-side knobs (do not affect the forward value)
        fp8_embed: bool = True
        quantize_wkv_act: bool = False
        derive_num_embeddings: bool = False
        # pad the table rows up to a multiple of this (the TP degree)
        pad_table_rows_to: int = 1
        # submodule configs, derived from the layout when not given
        embed: "EngramEmbedding.Config | None" = None
        wkv: "Linear.Config | None" = None
        # the shared instance from build_model_config (one EngramLayout
        # serves every layer, the hash state and the state-dict adapter);
        # None -> built from the engram_* fields (standalone construction)
        layout: "EngramLayout | None" = None

        def __post_init__(self) -> None:
            if self.layout is None:
                self.layout = build_engram_layout(
                    self, derive_num_embeddings=self.derive_num_embeddings
                )
            assert self.layout is not None
            if self.embed is None:
                rows = self.layout.num_embeddings[
                    self.layout.layer_ids.index(self.layer_id)
                ]
                if self.pad_table_rows_to > 1 and rows % self.pad_table_rows_to:
                    rows = -(-rows // self.pad_table_rows_to) * self.pad_table_rows_to
                self.embed = EngramEmbedding.Config(
                    num_embeddings=rows,
                    embedding_dim=self.layout.head_dim,
                    fp8_embed=self.fp8_embed,
                )
            if self.wkv is None:
                self.wkv = Linear.Config(
                    in_features=self.layout.n_hash_cols * self.layout.head_dim,
                    out_features=self.dim * (self.hc_mult + 1),
                    bias=False,
                    param_init=_WKV_PARAM_INIT,
                )

    def __init__(self, config: Config):
        super().__init__()
        layout = config.layout
        assert layout is not None
        if config.layer_id not in layout.layer_ids:
            raise ValueError(
                f"layer {config.layer_id} is not an engram layer ({layout.layer_ids})"
            )
        self.layer_id = config.layer_id
        self.layer_hash_index = layout.layer_ids.index(config.layer_id)
        self.dim = config.dim
        self.hc_mult = config.hc_mult
        self.clamp_value = 1e-6
        self.eps = config.norm_eps
        self.quantize_wkv_act = config.quantize_wkv_act
        assert config.embed is not None and config.wkv is not None
        self.embed = config.embed.build()
        self.wkv = config.wkv.build()
        self.q_weight = nn.Parameter(torch.ones(config.hc_mult, config.dim))
        self.k_weight = nn.Parameter(torch.ones(config.hc_mult, config.dim))

    def _init_self_parameters(self) -> None:
        nn.init.ones_(self.q_weight)
        nn.init.ones_(self.k_weight)

    def forward(
        self,
        x: torch.Tensor,
        hash_ids: torch.Tensor,
        token_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``x: [.., hc_mult, dim]``; returns the residual stream with the gated lookup added."""
        rows = cast(nn.Module, self.embed)(hash_ids).flatten(
            -2
        )  # [.., n_hash_cols * head_dim]
        if self.quantize_wkv_act:
            rows = fp8_row_ste(rows)
        kv = cast(nn.Module, self.wkv)(rows)
        # The gate reads the projection outside the linear remat region.
        remat.recompute_needs_tensor(kv)
        key, value = kv.split([self.hc_mult * self.dim, self.dim], dim=-1)
        key = key.float().unflatten(-1, (self.hc_mult, self.dim))
        weight = self.q_weight.float() * self.k_weight.float()
        h, eps = x.float(), self.eps
        # normalized per (token, hc copy) over `dim`, not jointly
        rstd = torch.rsqrt(h.square().mean(-1) + eps) * torch.rsqrt(
            key.square().mean(-1) + eps
        )
        dot = (h * weight * key).sum(-1) * rstd * self.dim**-0.5
        # signed sqrt before the sigmoid
        gate = torch.sigmoid(
            torch.copysign(dot.abs().clamp_min(self.clamp_value).sqrt(), dot)
        )
        if token_mask is not None:
            gate = gate.masked_fill(~token_mask.unsqueeze(-1), 0)
        return (h + gate.unsqueeze(-1) * value.float().unsqueeze(-2)).to(x.dtype)


__all__ = [
    "EngramEmbedding",
    "EngramLayer",
    "NgramHashState",
    "build_engram_layout",
    "build_compressed_token_map",
    "load_engram_tokenizer",
]
