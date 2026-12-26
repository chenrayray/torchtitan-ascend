# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
#
# This code is based on the DeepSeekV4 implementations from the DeepSeek AI team.
# https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro
#
# Modification points:
# 1. Adapt V4 HF mappings to V4.1 source/reuse ownership;
# 2. Remove V4-only, MTP and hash-routing entries;
# 3. Filter unsupported HF checkpoint weights.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The V4.1 state-dict adapter: the V4.1-effective subset of the V4 mapping.

Inherits upstream V4's :class:`DeepSeekV4StateDictAdapter` for the bulk of
the HF<->torchtitan key mapping (embeddings, attention projections, norms,
MoE experts and the mHC coefficients). V4.1 drops the V4-only entries (the
HcHead merge, the MTP stack and the hash-routing ``tid2eid`` table) and
re-maps the compressor/indexer weights conditionally on V4.1's source/reuse
wiring: only source layers own compressor weights, and only Full/Reindex
indexers own projection weights, so reuse layers map nothing.

Engram keys pass through by name (``layers.{i}.engram.*`` on both sides,
matching the released ``model.safetensors.index.json``). ``engram.embed``
ships as FP8 E4M3 + a row-wise 32-element UE8M0 scale grid and ``engram.wkv``
as FP8 E4M3 + the checkpoint-wide 32x32 block grid; both fold into bf16
training masters (``from_hf``: exact dequantization; ``to_hf``:
re-quantization). ``q_weight`` / ``k_weight`` ship bf16 and pass through.
"""

from __future__ import annotations

import re
from typing import Any

import torch
import torch.nn.functional as F
from torch.distributed.tensor import DTensor

from torchtitan.models.deepseek_v4.state_dict_adapter import DeepSeekV4StateDictAdapter

from .engram_fp8 import (
    BLOCK_SIZE,
    dequantize_rows,
    E4M3_DTYPE,
    FP8_MAX,
    FP8_MIN,
    quantize_rows,
    UE8M0_DTYPE,
    ue8m0_scale,
)
from .indexer import REUSE

_ENGRAM_EMBED_RE = re.compile(r"^(?:model\.)?layers\.(\d+)\.engram\.embed\.weight$")
_ENGRAM_WKV_RE = re.compile(r"^(?:model\.)?layers\.(\d+)\.engram\.wkv\.weight$")
_ENGRAM_SCALE_RE = re.compile(
    r"^(?:model\.)?layers\.(\d+)\.engram\.(embed|wkv)\.(weight_scale_inv|scale)$"
)


def _match_engram_weight(key: str) -> tuple[int, str] | None:
    """Match an engram weight key; returns ``(layer_id, "embed" | "wkv")`` or
    None (the hub's optional ``model.`` prefix included)."""
    m = _ENGRAM_EMBED_RE.match(key)
    if m is not None:
        return int(m.group(1)), "embed"
    m = _ENGRAM_WKV_RE.match(key)
    if m is not None:
        return int(m.group(1)), "wkv"
    return None


def _dequantize_blocks(
    weight_fp8: torch.Tensor, scale: torch.Tensor, block_size: int = BLOCK_SIZE
) -> torch.Tensor:
    """Fold an fp8 tensor + its ``[rows//32, cols//32]`` block-scale grid
    into a bf16 master (the checkpoint-wide 32x32 scheme)."""
    rows, cols = weight_fp8.shape
    if rows % block_size or cols % block_size:
        raise ValueError(
            f"engram.wkv shape {(rows, cols)} is not divisible by the "
            f"{block_size}x{block_size} block size"
        )
    values = weight_fp8.to(torch.float32).reshape(
        rows // block_size, block_size, cols // block_size, block_size
    )
    scales = scale.to(torch.float32)[:, None, :, None]
    return (values * scales).reshape(rows, cols).to(torch.bfloat16)


def _quantize_blocks(
    master: torch.Tensor, block_size: int = BLOCK_SIZE
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a master into the hub's fp8 + 32x32-block UE8M0 storage."""
    rows, cols = master.shape
    if rows % block_size or cols % block_size:
        raise ValueError(
            f"engram.wkv shape {(rows, cols)} is not divisible by the "
            f"{block_size}x{block_size} block size"
        )
    blocks = master.float().reshape(
        rows // block_size, block_size, cols // block_size, block_size
    )
    scale = ue8m0_scale(blocks.abs().amax(dim=(1, 3)))
    quantized = (blocks / scale[:, None, :, None]).clamp(FP8_MIN, FP8_MAX)
    return (
        quantized.reshape(rows, cols).to(torch.float8_e4m3fn),
        scale.to(torch.float8_e8m0fnu),
    )


def _quantize_table_rows_chunked(
    master: torch.Tensor, *, chunk_rows: int = 1 << 20
) -> tuple[torch.Tensor, torch.Tensor]:
    """Row-chunked ``quantize_rows`` for the (very large) engram tables:
    bounds the fp32 working copy to ``chunk_rows`` rows instead of the
    whole table. Bit-identical to ``quantize_rows``."""
    rows, head_dim = master.shape
    scale_cols = head_dim // BLOCK_SIZE
    if head_dim % BLOCK_SIZE:
        raise ValueError(
            f"engram table head_dim {head_dim} is not divisible by the "
            f"{BLOCK_SIZE} block size"
        )
    quantized = torch.empty((rows, head_dim), dtype=E4M3_DTYPE)
    scale = torch.empty((rows, scale_cols), dtype=UE8M0_DTYPE)
    for start in range(0, rows, chunk_rows):
        end = min(start + chunk_rows, rows)
        chunk_q, chunk_scale = quantize_rows(master[start:end])
        quantized[start:end] = chunk_q
        scale[start:end] = chunk_scale
    return quantized, scale


class DeepSeekV41StateDictAdapter(DeepSeekV4StateDictAdapter):
    """V4.1 adapter: inherits V4's mapping, overrides the V4.1 differences."""

    from_hf_map: dict[str, str]

    def __init__(self, model_config, hf_assets_path):
        super().__init__(model_config, hf_assets_path)
        self._drop_hf_keys = set()
        self._engram_layer_ids = [
            layer_id
            for layer_id, layer_cfg in enumerate(model_config.layers)
            if getattr(layer_cfg, "engram", None) is not None
        ]
        # true row counts (strip ceil-shard / TP-alignment padding) and the
        # model's padded table capacities (zero-fill the dead rows on load)
        self._engram_num_rows: dict[int, int] = {}
        self._engram_padded_rows: dict[int, int] = {}
        for layer_id in self._engram_layer_ids:
            layout = model_config.layers[layer_id].engram.layout
            assert layout is not None
            self._engram_num_rows[layer_id] = layout.num_embeddings[
                layout.layer_ids.index(layer_id)
            ]
            self._engram_padded_rows[layer_id] = model_config.layers[
                layer_id
            ].engram.embed.num_embeddings

        for v4_only in (
            "layers.{}.enorm.weight",
            "layers.{}.hnorm.weight",
            "layers.{}.e_proj.weight",
            "layers.{}.h_proj.weight",
            "layers.{}.norm.weight",
            "layers.{}.hc_head_base",
            "layers.{}.hc_head_fn",
            "layers.{}.hc_head_scale",
            "hc_head_base",
            "hc_head_fn",
            "hc_head_scale",
            "layers.{}.ffn.gate.tid2eid",
        ):
            self.from_hf_map.pop(v4_only, None)
            if "{}" in v4_only:
                self._drop_hf_keys.update(
                    v4_only.format(layer_id)
                    for layer_id in range(model_config.n_layers)
                )
            else:
                self._drop_hf_keys.add(v4_only)

        for layer_id in range(model_config.n_layers):
            for v4_key in (
                f"layers.{layer_id}.attn.compressor.ape",
                f"layers.{layer_id}.attn.compressor.norm.weight",
                f"layers.{layer_id}.attn.compressor.wgate.weight",
                f"layers.{layer_id}.attn.compressor.wkv.weight",
                f"layers.{layer_id}.attn.indexer.compressor.ape",
                f"layers.{layer_id}.attn.indexer.compressor.norm.weight",
                f"layers.{layer_id}.attn.indexer.compressor.wgate.weight",
                f"layers.{layer_id}.attn.indexer.compressor.wkv.weight",
                f"layers.{layer_id}.attn.indexer.wq_b.weight",
                f"layers.{layer_id}.attn.indexer.weights_proj.weight",
            ):
                self.from_hf_map.pop(v4_key, None)
                self._drop_hf_keys.add(v4_key)

            layer_cfg = model_config.layers[layer_id]
            compressor_cfg = layer_cfg.attention.compressor
            if compressor_cfg is not None and compressor_cfg.is_source:
                self.from_hf_map[
                    f"layers.{layer_id}.attn.compressor.norm.weight"
                ] = f"layers.{layer_id}.attention.compressor.norm.weight"
                self.from_hf_map[
                    f"layers.{layer_id}.attn.compressor.wkv.weight"
                ] = f"layers.{layer_id}.attention.compressor.wkv.weight"
                if compressor_cfg.wgate is not None:
                    self.from_hf_map[
                        f"layers.{layer_id}.attn.compressor.wgate.weight"
                    ] = f"layers.{layer_id}.attention.compressor.wgate.weight"

            indexer_cfg = layer_cfg.attention.indexer
            if indexer_cfg is not None and indexer_cfg.mode is not REUSE:
                self.from_hf_map[
                    f"layers.{layer_id}.attn.indexer.wq_b.weight"
                ] = f"layers.{layer_id}.attention.indexer.wq_b.weight"
                self.from_hf_map[
                    f"layers.{layer_id}.attn.indexer.weights_proj.weight"
                ] = f"layers.{layer_id}.attention.indexer.weights_proj.weight"
                if indexer_cfg.wk is not None:
                    self.from_hf_map[
                        f"layers.{layer_id}.attn.indexer.wk.weight"
                    ] = f"layers.{layer_id}.attention.indexer.wk.weight"
                    if indexer_cfg.k_norm is not None:
                        self.from_hf_map[
                            f"layers.{layer_id}.attn.indexer.k_norm.weight"
                        ] = f"layers.{layer_id}.attention.indexer.k_norm.weight"

        self._drop_hf_keys.difference_update(self.from_hf_map)
        vision = model_config.vision
        self._vision_hf_map = {}
        if vision is not None:
            self._patch_size = vision.layout.patch_size
            self._vision_hf_map.update(
                {
                    name: f"vision.{name}"
                    for name in ("image_start", "image_end", "image_newline")
                }
            )
            self._vision_hf_map["vision.norm.weight"] = "vision.norm.weight"
            for parameter in ("weight", "bias"):
                self._vision_hf_map[
                    f"vision.patch_embed.proj.{parameter}"
                ] = f"vision.patch_embed.{parameter}"
                for layer in ("w1", "w2"):
                    self._vision_hf_map[
                        f"aligner.{layer}.{parameter}"
                    ] = f"vision.aligner_{layer}.{parameter}"
                for layer_id in range(vision.num_layers):
                    prefix = f"vision.blocks.{layer_id}"
                    for projection in ("wqkv", "wo"):
                        self._vision_hf_map[
                            f"{prefix}.attn.{projection}.{parameter}"
                        ] = f"{prefix}.{projection}.{parameter}"
            for layer_id in range(vision.num_layers):
                prefix = f"vision.blocks.{layer_id}"
                for norm in ("norm1", "norm2"):
                    key = f"{prefix}.{norm}.weight"
                    self._vision_hf_map[key] = key
                for projection in ("w1", "w2"):
                    self._vision_hf_map[
                        f"{prefix}.mlp.{projection}.weight"
                    ] = f"{prefix}.{projection}.weight"

    def to_hf(
        self, state_dict: dict[str, Any], *, to_quantized_layout: bool = False
    ) -> dict[str, Any]:
        exported = super().to_hf(state_dict, to_quantized_layout=to_quantized_layout)
        for hf_key, titan_key in self._vision_hf_map.items():
            if titan_key in exported:
                value = exported.pop(titan_key)
                if hf_key == "vision.patch_embed.proj.weight":
                    value = value.unflatten(1, (3, self._patch_size, self._patch_size))
                exported[hf_key] = value
        return self._quantize_engram_tables(exported)

    def from_hf(self, hf_state_dict, *, is_quantized_layout=False):
        folded = self._fold_engram_tables(hf_state_dict)
        filtered = {
            key: value
            for key, value in folded.items()
            if not key.startswith("mtp.") and key not in self._drop_hf_keys
        }
        converted = super().from_hf(filtered, is_quantized_layout=is_quantized_layout)
        for hf_key, titan_key in self._vision_hf_map.items():
            if hf_key in converted:
                value = converted.pop(hf_key)
                if hf_key == "vision.patch_embed.proj.weight":
                    value = value.flatten(1)
                converted[titan_key] = value
        return converted

    def _fold_engram_tables(self, hf_state_dict: dict[str, Any]) -> dict[str, Any]:
        """Fold the engram FP8 storages into bf16 masters (values only).

        Keys pass through untouched (model-tree spellings equal the hub
        spellings), so the bf16 weights ride V4's same-name mapping and
        only the released fp8 values fold here: ``embed`` via
        ``dequantize_rows`` (plus the ceil-shard padding trim), ``wkv`` via
        ``_dequantize_blocks``; scale-less weights are already-dequantized
        masters and pass through. The tables additionally take the dead
        TP-alignment rows the model's padded ``EngramEmbedding`` needs.
        """
        if not self._engram_layer_ids:
            return hf_state_dict
        scales: dict[tuple[int, str], torch.Tensor] = {}
        for key, value in hf_state_dict.items():
            scale_match = _ENGRAM_SCALE_RE.match(key)
            if scale_match is not None:
                scales[(int(scale_match.group(1)), scale_match.group(2))] = value
        folded = {}
        for key, value in hf_state_dict.items():
            if _ENGRAM_SCALE_RE.match(key) is not None:
                continue  # consumed below (folded into the bf16 master)
            matched = _match_engram_weight(key)
            if matched is None or key in self._drop_hf_keys:
                folded[key] = value
                continue
            layer_id, part = matched
            scale = scales.pop((layer_id, part), None)
            if part == "embed":
                rows = self._engram_num_rows[layer_id]
                if scale is None:
                    master = value  # already dequantized (to_hf output)
                else:
                    if value.shape[0] > rows:  # ceil-shard padding on the hub export
                        value, scale = value[:rows], scale[:rows]
                    master = dequantize_rows(value, scale)
                if master.shape[0] < self._engram_padded_rows[layer_id]:
                    # dead TP-alignment rows on the model's padded table
                    master = F.pad(
                        master, (0, 0, 0, self._engram_padded_rows[layer_id] - rows)
                    )
                folded[key] = master
            else:
                if scale is None:
                    folded[key] = value
                else:
                    folded[key] = _dequantize_blocks(value, scale)
        return folded

    def _quantize_engram_tables(self, hf_state_dict: dict[str, Any]) -> dict[str, Any]:
        """Quantize the engram masters back into the hub's fp8 storages.

        Backends without native fp8 storage dtypes fail here (the quantize
        cast raises) rather than writing a non-hub-format checkpoint.
        """
        if not self._engram_layer_ids:
            return hf_state_dict
        # materialize only the engram weights (every other DTensor stays
        # sharded for the checkpoint writer to gather); the tables drop
        # the dead TP-alignment rows: the export carries the true row count
        prepared = {}
        for key, value in hf_state_dict.items():
            matched = _match_engram_weight(key)
            if matched is None:
                prepared[key] = value
                continue
            if isinstance(value, DTensor):
                value = value.full_tensor()
            if (
                matched[0] in self._engram_num_rows
                and matched[1] == "embed"
                and value.shape[0] > self._engram_num_rows[matched[0]]
            ):
                value = value[: self._engram_num_rows[matched[0]]]
            prepared[key] = value
        hf_state_dict = prepared
        out = {}
        for key, value in hf_state_dict.items():
            matched = _match_engram_weight(key)
            if (
                matched is None
                or matched[0] not in self._engram_num_rows
                or not value.is_floating_point()
                or value.dtype == torch.float8_e4m3fn
            ):
                out[key] = value
                continue
            layer_id, part = matched
            if part == "embed":
                weight, scale = _quantize_table_rows_chunked(value)
            else:
                weight, scale = _quantize_blocks(value)
            out[key] = weight
            out[key.replace(f"engram.{part}.weight", f"engram.{part}.scale")] = scale
        return out
