# SPDX-License-Identifier: BSD-3-Clause
"""Read and project shared VQ4 G32 expert weights."""
import hashlib
import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.numpy import load_file

from .checkpoint import FP8_REVISION

SCALE_CODEC = "qwen4-shared-vq4-g32-e8m0-delta3-v1"
PTQ_INDEX_SHA256 = "a37c8ddba70a8731e16422f024b554ae337ecb79b888d6055495619d3694394a"
PROJECTION = re.compile(
    r"model\.language_model\.layers\.(\d+)\.mlp\.experts\.(gate_up_proj|down_proj)"
)
FP4 = np.asarray([0, 0.5, 1, 1.5, 2, 3, 4, 6], np.float32)
VALUES = np.arange(256, dtype=np.int16)
EXPONENT = (VALUES >> 3) & 15
MANTISSA = VALUES & 7
FP8 = np.where(EXPONENT == 0, MANTISSA / 512, np.ldexp(1 + MANTISSA / 8, EXPONENT - 7))
FP8 = (FP8 * np.where(VALUES & 128, -1, 1)).astype(np.float32)
FP8[[127, 255]] = np.nan


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def unpack_exponents(data, projection, span, n, groups):
    key = projection + ".exponent"
    base = data[key + "_base"]
    packed = data[key + "_delta"]
    require(
        base.ndim == 2 and base.shape[1] == n and base.dtype == np.uint8,
        "Invalid exponent bases",
    )
    require(
        groups % 8 == 0
        and packed.shape == (*base.shape, groups * 3 // 8)
        and packed.dtype == np.uint8,
        "Invalid 3-bit scale stream",
    )
    selected = packed[span].reshape(*base[span].shape, -1, 3).astype(np.uint32)
    words = selected[..., 0] | (selected[..., 1] << 8) | (selected[..., 2] << 16)
    digits = (
        ((np.expand_dims(words, axis=-1) >> np.arange(0, 24, 3, dtype=np.uint32)) & 7)
        .reshape(*base[span].shape, groups)
        .astype(np.int16)
    )
    exponent = (digits + base[span, :, None]).copy()
    positions = data.get(projection + ".escape_pos")
    overrides = data.get(projection + ".escape_values")
    require(
        (positions is None) == (overrides is None),
        "Incomplete sparse exponent escape stream",
    )
    if positions is None:
        require(np.all(exponent < 255), "Invalid E8M0 exponent")
        return exponent
    require(
        positions.ndim == overrides.ndim == 1
        and positions.size == overrides.size
        and np.issubdtype(positions.dtype, np.integer)
        and overrides.dtype == np.uint8,
        "Invalid sparse exponent escape stream",
    )
    if positions.size:
        start, end = span.start * n * groups, span.stop * n * groups
        require(
            np.all(positions[:-1] < positions[1:])
            and positions[0] >= 0
            and positions[-1] < base.size * groups,
            "Unordered or out-of-range exponent escapes",
        )
        lo, hi = np.searchsorted(positions, [start, end])
        exponent.reshape(-1)[positions[lo:hi].astype(np.int64) - start] = overrides[
            lo:hi
        ]
    require(np.all(exponent < 255), "Invalid E8M0 exponent")
    return exponent


def decode_projection(data, name, span):
    n, k = (2048, 256) if name == "down" else (256, 2048)
    precision = data[name + ".precision"]
    require(
        precision.shape == (256,) and np.isin(precision, (2, 4, 8)).all(),
        "Invalid expert precision map",
    )
    output = np.empty((span.stop - span.start, n, k), dtype=np.float32)
    for bits in (2, 4, 8):
        mask = precision == bits
        local_mask = mask[span]
        start = int(mask[: span.start].sum())
        selected = int(local_mask.sum())
        end = start + selected
        if not selected:
            continue
        ranks = slice(start, end)
        if bits == 2:
            table, codes = data[name + ".table"], data[name + ".codes"]
            require(
                table.shape == (256, 4)
                and table.dtype == codes.dtype == np.uint8
                and codes.shape == (int(mask.sum()), n, k // 4),
                "Invalid VQ4 table or index shape",
            )
            values = FP8[table[codes[ranks]]].reshape(selected, n, k // 32, 32)
            exponent = unpack_exponents(data, name, ranks, n, k // 32)
            decoded = np.ldexp(values, exponent[..., None] - 127).reshape(
                selected, n, k
            )
        elif bits == 4:
            payload, scale = data[name + ".w4"], data[name + ".s4"]
            require(
                payload.shape == (int(mask.sum()), n, k // 2)
                and scale.shape == (int(mask.sum()), n, k // 32)
                and payload.dtype == scale.dtype == np.uint8,
                "Invalid W4 packing",
            )
            packed = payload[ranks]
            codes = np.stack((packed & 15, packed >> 4), axis=-1).reshape(
                selected, n, k // 32, 32
            )
            values = FP4[codes & 7] * np.where(codes & 8, np.float32(-1), np.float32(1))
            decoded = np.ldexp(
                values, scale[ranks].astype(np.int16)[..., None] - 127
            ).reshape(selected, n, k)
        else:
            payload, scale = data[name + ".w8"], data[name + ".s8"]
            require(
                payload.shape == (int(mask.sum()), n, k)
                and scale.shape == (int(mask.sum()), n // 128, k // 128)
                and payload.dtype == np.uint8
                and scale.dtype == np.float32,
                "Invalid native W8 packing",
            )
            values = FP8[payload[ranks]].reshape(selected, n // 128, 128, k // 128, 128)
            decoded = (values * scale[ranks, :, None, :, None]).reshape(selected, n, k)
        require(
            np.isfinite(decoded).all(), f"Nonfinite reconstruction of {name} W{bits}"
        )
        output[local_mask] = decoded
    return output


class FrozenExperts:
    def __init__(self, root, verify=False):
        self.root = Path(root)
        self.index_path = self.root / "sidecar-index.json"
        index = json.loads(self.index_path.read_bytes())
        require(
            index["source_revision"] == FP8_REVISION
            and index["tensor_parallel"] == 2
            and index["group_size"] == 32
            and index["scale_codec"] == SCALE_CODEC
            and index["exact_roundtrip_verified"] is True
            and index["unchanged_tensors_verified"] is True
            and set(index["layers"]) == set(range(40)),
            "Unexpected sidecar identity",
        )
        names = {
            f"layer-{layer:02d}-tp{rank}.safetensors"
            for layer in range(40)
            for rank in (0, 1)
        }
        require(set(index["files"]) == names, "Expected all 80 G32 sidecar files")
        self.index = index
        self.digest = file_sha(self.index_path)
        self.rank = lru_cache(maxsize=2)(self._load_rank)
        require(
            self.digest == PTQ_INDEX_SHA256, "Expected the published VQ4-PTQ sidecar"
        )
        if verify:
            for name, item in index["files"].items():
                file = self.root / name
                require(
                    file.stat().st_size == item["bytes"]
                    and file_sha(file) == item["sha256"],
                    f"Sidecar failed manifest verification: {name}",
                )

    def _load_rank(self, layer, tp_rank):
        return load_file(self.root / f"layer-{layer:02d}-tp{tp_rank}.safetensors")

    def __call__(self, key, span):
        match = PROJECTION.fullmatch(key)
        if match is None or span is None or not 0 <= span.start < span.stop <= 256:
            raise ValueError("Only contiguous expert shards are supported")
        layer, projection = int(match[1]), match[2]
        a, b = self.rank(layer, 0), self.rank(layer, 1)
        names = ("down",) if projection == "down_proj" else ("gate", "up")
        for name in names:
            require(
                np.array_equal(a[name + ".precision"], b[name + ".precision"]),
                "TP precision maps differ",
            )
        parts = [
            torch.from_numpy(decode_projection(shard, name, span)).to(torch.bfloat16)
            for name in names
            for shard in (a, b)
        ]
        return torch.cat(parts, dim=-1 if projection == "down_proj" else -2)

    def project(self, layer, projection, master, span, *, device=None):
        """Project the FP32 master view and return the BF16 inputs and packed payloads."""
        names = ("down",) if projection == "down_proj" else ("gate", "up")
        axis = -1 if projection == "down_proj" else -2
        planes = np.split(master, 2 * len(names), axis=axis)
        restored, packed = [], {}
        for plane, (name, tp_rank) in zip(
            planes, ((name, rank) for name in names for rank in (0, 1)), strict=True
        ):
            sidecar = self.rank(layer, tp_rank)
            rebuilt, codes, _, _ = quantize_plane(
                plane, sidecar, name, span, device=device
            )
            restored.append(rebuilt)
            packed.setdefault(tp_rank, {}).update(codes)
        return np.concatenate(restored, axis=axis), packed

    def non_w2_rows(self, layer, projection):
        names = ("down",) if projection == "down_proj" else ("gate", "up")
        first, second = (
            self.root / f"layer-{layer:02d}-tp{tp}.safetensors" for tp in (0, 1)
        )
        with safe_open(first, framework="numpy") as a, safe_open(
            second, framework="numpy"
        ) as b:
            masks = []
            for name in names:
                key = f"{name}.precision"
                precision = a.get_tensor(key)
                require(
                    np.array_equal(precision, b.get_tensor(key)),
                    "TP precision maps differ",
                )
                masks.append(precision != 2)
            return masks


def nearest_codes(values, table, initial):
    """Use the original Voronoi cell when it is provably nearest."""
    distances = np.square(table[:, None, :] - table[None, :, :]).sum(axis=-1)
    np.fill_diagonal(distances, np.inf)
    # Identical entries do not change a value or its stored code.
    distances[distances == 0] = np.inf
    radius2 = distances.min(axis=1) * 0.25
    old = table[initial]
    error = np.square(values - old).sum(axis=-1)
    result = initial.copy()
    candidates = np.flatnonzero(error.reshape(-1) >= radius2[initial].reshape(-1))
    source = values.reshape(-1, 4)
    codes = result.reshape(-1)
    for start in range(0, len(candidates), 2048):
        select = candidates[start : start + 2048]
        cost = np.square(source[select, None, :] - table[None, :, :]).sum(axis=-1)
        new = cost.argmin(axis=1)
        better = cost[np.arange(len(select)), new] < error.reshape(-1)[select]
        codes[select[better]] = new[better]
    return result


def nearest_codes_npu(weights, level, table, original, device):
    """Filter on NPU and resolve the uncertified boundaries with the CPU reference."""
    distances = np.square(table[:, None, :] - table[None, :, :]).sum(axis=-1)
    np.fill_diagonal(distances, np.inf)
    distances[distances == 0] = np.inf
    radius = torch.from_numpy(distances.min(axis=1) * np.float32(0.24999)).to(device)
    centers = torch.from_numpy(table).to(device)
    output, codes = [], []
    for offset in range(0, len(weights), 4):
        region = slice(offset, offset + 4)
        u = (
            torch.from_numpy(weights[region])
            .to(device)
            .reshape(*level[region].shape, 8, 4)
        )
        inv_scale = torch.from_numpy(
            np.ldexp(np.ones_like(level[region], dtype=np.float32), -level[region])
        ).to(device)
        normalized = (u * inv_scale[..., None, None]).reshape(-1, 4)
        initial = original[region]
        indices = torch.from_numpy(initial.reshape(-1).astype(np.int32)).to(device)
        selected = centers.index_select(0, indices)
        error = (normalized - selected).square().sum(dim=1)
        candidate = torch.nonzero(
            error >= radius.index_select(0, indices), as_tuple=False
        ).reshape(-1)
        if candidate.numel():
            possibly_changed = candidate.cpu().numpy()
            updates = nearest_codes(
                normalized.index_select(0, candidate).cpu().numpy(),
                table,
                initial.reshape(-1)[possibly_changed],
            )
            indices.index_copy_(
                0, candidate, torch.from_numpy(updates.astype(np.int32)).to(device)
            )
            selected = centers.index_select(0, indices)
        decoded = selected.reshape(u.shape) / inv_scale[..., None, None]
        output.append(decoded.reshape(weights[region].shape).cpu().numpy())
        codes.append(indices.to(torch.uint8).reshape(initial.shape).cpu().numpy())
    return np.concatenate(output), np.concatenate(codes)


def quantize_plane(master, source, name, span, device=None):
    precision = source[name + ".precision"]
    _, n, k = master.shape
    restored = np.empty(master.shape, dtype=np.float32)
    payloads = {}
    flips = area = 0
    for bits, field in ((2, "codes"), (4, "w4"), (8, "w8")):
        mask = precision == bits
        chosen = mask[span]
        begin = int(mask[: span.start].sum())
        count = int(chosen.sum())
        indexes = slice(begin, begin + count)
        key = name + "." + field
        original = source[key][indexes]
        if not count:
            payloads[key] = original.copy()
            continue
        weights = master[chosen]
        if bits == 2:
            level = unpack_exponents(source, name, indexes, n, k // 32) - 127
            table = FP8[source[name + ".table"]]
            if device is None:
                values = np.ldexp(
                    weights.reshape(count, n, k // 32, 8, 4), -level[..., None, None]
                )
                selected = nearest_codes(
                    values, table, original.reshape(count, n, k // 32, 8)
                )
                output = np.ldexp(table[selected], level[..., None, None]).reshape(
                    count, n, k
                )
                packed = selected.reshape(original.shape)
            else:
                output, packed = nearest_codes_npu(
                    weights, level, table, original, device
                )
        elif bits == 4:
            level = source[name + ".s4"][indexes].astype(np.int16) - 127
            values = np.ldexp(weights.reshape(count, n, k // 32, 32), -level[..., None])
            threshold = (FP4[1:] + FP4[:-1]) * 0.5
            magnitude = np.searchsorted(threshold, np.abs(values)).astype(np.uint8)
            code = magnitude | (np.signbit(values).astype(np.uint8) << 3)
            output = np.ldexp(
                np.copysign(FP4[magnitude], values), level[..., None]
            ).reshape(count, n, k)
            flat = code.reshape(count, n, k)
            packed = flat[..., ::2] | (flat[..., 1::2] << 4)
        else:
            level = source[name + ".s8"][indexes, :, None, :, None]
            tiles = weights.reshape(count, n // 128, 128, k // 128, 128)
            values = np.clip(tiles / level, -448.0, 448.0)
            packed = (
                torch.from_numpy(values.reshape(weights.shape))
                .to(torch.float8_e4m3fn)
                .view(torch.uint8)
                .numpy()
            )
            output = (FP8[packed].reshape(tiles.shape) * level).reshape(weights.shape)
        if not np.isfinite(output).all():
            raise ValueError(f"Nonfinite VQ4 projection for {name} {bits}-bit arm")
        restored[chosen] = output
        payloads[key] = packed
        if bits == 2:
            flips += int(np.count_nonzero(packed != original))
            area += packed.size
    return restored, payloads, flips, area
