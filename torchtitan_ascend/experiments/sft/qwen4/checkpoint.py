# SPDX-License-Identifier: BSD-3-Clause

"""Checkpoint contracts shared by Qwen4 training and export."""

import hashlib
import json
import re
import struct
from pathlib import Path

FP8_REVISION = "4d35041fcd017a5608bd83bb65388757919d029c"
FP8_REPO = "Qwen/Qwen4-35B-A3B-FP8"
FP8_MANIFEST_SHA256 = "dc930bbb60fb864a4562b0cfae2e7ad8668d20cc20e74e967ceaf86485cbf19b"
INDEX_NAME = "model.safetensors.index.json"
TEXT_PREFIX = "model.language_model."
TARGET_PATTERN = re.compile(
    r"model\.language_model\.layers\.\d+\."
    r"(linear_attn\.(in_proj_qkv|out_proj)|self_attn\.(q_proj|o_proj))\.weight"
)
_SHA256_LINE = re.compile(r"([a-f0-9]{64})  (model-\d{5}-of-00033\.safetensors)")
BUFFER_BYTES = 16 * 1024 * 1024


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_index(directory: Path) -> dict[str, str]:
    return json.loads((directory / INDEX_NAME).read_text())["weight_map"]


def read_header(path: Path) -> tuple[bytes, dict, int]:
    with path.open("rb") as stream:
        (size,) = struct.unpack("<Q", stream.read(8))
        if size > 100_000_000:
            raise ValueError(f"Safetensors header is too large: {path}")
        raw = stream.read(size)
    header = json.loads(raw)
    header.pop("__metadata__", None)
    return raw, header, 8 + size


def target_weights(config: dict, index: dict[str, str]) -> list[str]:
    layer_types = config["text_config"]["layer_types"]
    layer_projections = {
        "linear_attention": ("linear_attn.in_proj_qkv", "linear_attn.out_proj"),
        "full_attention": ("self_attn.q_proj", "self_attn.o_proj"),
        "indexed_attention": ("self_attn.q_proj", "self_attn.o_proj"),
    }
    targets = [
        f"{TEXT_PREFIX}layers.{layer}.{projection}.weight"
        for layer, kind in enumerate(layer_types)
        for projection in layer_projections[kind]
    ]
    if set(targets) != {key for key in index if TARGET_PATTERN.fullmatch(key)}:
        raise ValueError(
            "Qwen4 attention projections do not match the checkpoint index"
        )
    return targets


def source_fingerprints(source: Path, manifest: Path) -> dict[str, str]:
    if digest(manifest) != FP8_MANIFEST_SHA256:
        raise ValueError(f"Expected the official LFS manifest for {FP8_REVISION}")
    index = read_index(source)
    checksums = {}
    for line in manifest.read_text().splitlines():
        match = _SHA256_LINE.fullmatch(line)
        if match is None:
            raise ValueError("Invalid official FP8 LFS manifest")
        expected, name = match.groups()
        if name in checksums:
            raise ValueError(f"Duplicate source shard: {name}")
        checksums[name] = expected
    if len(checksums) != 33 or set(checksums) != set(index.values()):
        raise ValueError("The source must contain all 33 official FP8 shards")
    for name, expected in sorted(checksums.items()):
        if digest(source / name) != expected:
            raise ValueError(f"Official FP8 shard failed SHA-256 verification: {name}")
    return checksums


def read_fp8_config(source: Path) -> dict:
    config = json.loads((source / "config.json").read_text())
    quant = config["quantization_config"]
    if (
        config["model_type"] != "qwen4_moe"
        or quant["quant_method"] != "fp8"
        or quant["weight_block_size"] != [128, 128]
        or quant["weight_per_tensor"]
    ):
        raise ValueError("Expected the official Qwen4 block FP8 checkpoint")
    return config
