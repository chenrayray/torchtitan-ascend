# SPDX-License-Identifier: BSD-3-Clause

"""Materialize exact BF16 training weights from Qwen4's official FP8 release."""

import argparse
import json
import math
import re
import struct
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from shutil import copyfile

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .checkpoint import (
    digest,
    FP8_REPO,
    FP8_REVISION,
    INDEX_NAME,
    read_fp8_config,
    read_index,
    source_fingerprints,
    TEXT_PREFIX,
)

_EXPERT = re.compile(r"(.+\.mlp\.experts)\.(gate_up_proj|down_proj)")
_NGRAM_PART = re.compile(r"(.+\.ngram_embedding)\.shard_(\d+)\.weight")


def block_dequantize(weight: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    rows, columns = weight.shape
    if scales.shape != (math.ceil(rows / 128), math.ceil(columns / 128)):
        raise ValueError("FP8 scales do not match the 128 by 128 weight blocks")
    if not scales.isfinite().all() or not scales.gt(0).all():
        raise ValueError("An FP8 block has a non-positive or non-finite scale")
    expanded = scales.float().repeat_interleave(128, 0).repeat_interleave(128, 1)
    return (weight.float() * expanded[:rows, :columns]).bfloat16()


def decode_weight(get_tensor, key: str) -> torch.Tensor:
    weight = get_tensor(key)
    if weight.dtype == torch.float8_e4m3fn:
        return block_dequantize(
            weight, get_tensor(f"{key.removesuffix('.weight')}.weight_scale_inv")
        )
    if weight.dtype not in (torch.bfloat16, torch.float32, torch.int32, torch.int64):
        raise ValueError(f"Unsupported source tensor dtype: {key} {weight.dtype}")
    return weight


def decode_experts(get_tensor, key: str, shape: tuple[int, ...]) -> torch.Tensor:
    match = _EXPERT.fullmatch(key)
    if match is None:
        raise ValueError(f"The official FP8 checkpoint lacks a text parameter: {key}")
    result = torch.empty(shape, dtype=torch.bfloat16)
    for index in range(shape[0]):
        stem = f"{match[1]}.{index}"
        if match[2] == "gate_up_proj":
            gate = decode_weight(get_tensor, f"{stem}.gate_proj.weight")
            up = decode_weight(get_tensor, f"{stem}.up_proj.weight")
            result[index].copy_(torch.cat((gate, up), dim=0))
        else:
            result[index].copy_(decode_weight(get_tensor, f"{stem}.down_proj.weight"))
    return result


def write_ngram(
    destination: Path,
    output_key: str,
    keys: list[str],
    shape: tuple[int, ...],
    scale: torch.Tensor,
    get_tensor,
) -> None:
    if scale.numel() != 1 or not scale.isfinite().all() or not scale.gt(0).all():
        raise ValueError("PLE must carry one positive finite global FP8 scale")
    size = math.prod(shape) * 2
    table = {output_key: {"dtype": "BF16", "shape": shape, "data_offsets": [0, size]}}
    header = json.dumps({"__metadata__": {"format": "pt"}, **table}).encode()
    header += b" " * (-len(header) % 8)
    total_rows = 0
    with destination.open("xb") as stream:
        stream.write(struct.pack("<Q", len(header)))
        stream.write(header)
        for key in keys:
            raw = get_tensor(key)
            if raw.dtype != torch.float8_e4m3fn or raw.shape[1:] != shape[1:]:
                raise ValueError(f"Unexpected source PLE shard format: {key}")
            # Bound host memory without rounding the FP8 scale before multiplication.
            for rows in raw.split(262144):
                converted = (rows.float() * scale.float()).bfloat16().contiguous()
                stream.write(converted.view(torch.uint16).numpy().tobytes())
            total_rows += raw.shape[0]
        if total_rows != shape[0] or stream.tell() != 8 + len(header) + size:
            raise ValueError("Concatenated PLE table has the wrong shape")


def _text_shapes(config: dict) -> dict[str, tuple[int, ...]]:
    from transformers import Qwen4MoeConfig
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextModel

    hf = Qwen4MoeConfig.from_dict(config).text_config
    hf._attn_implementation = "eager"
    hf._experts_implementation = "eager"
    with torch.device("meta"):
        model = Qwen4MoeTextModel(hf)
    return {
        **{
            f"{TEXT_PREFIX}{key}": tuple(value.shape)
            for key, value in model.state_dict().items()
        },
        "lm_head.weight": (hf.vocab_size, hf.hidden_size),
    }


def prepare(source: Path, manifest: Path, output: Path) -> dict:
    if output.exists() or not output.parent.is_dir():
        raise ValueError("Choose a new training-weight directory")
    config = read_fp8_config(source)
    source_fingerprints(source, manifest)
    source_index = read_index(source)
    config.pop("quantization_config")
    shapes = _text_shapes(config)
    groups = defaultdict(list)
    ple_parts = defaultdict(dict)
    for key in source_index:
        match = _NGRAM_PART.fullmatch(key)
        if match is not None:
            ple_parts[match[1]][int(match[2])] = key
    for key in shapes:
        if key.endswith(".ngram_embedding.weight"):
            groups["qwen4-ple.safetensors"].append(key)
        else:
            layer = re.search(r"\.layers\.(\d+)\.", key)
            filename = (
                f"qwen4-layer-{int(layer[1]):03d}.safetensors"
                if layer
                else "qwen4-text.safetensors"
            )
            groups[filename].append(key)
    staging = output.with_name(output.name + ".partial")
    staging.mkdir()
    bf16_index = {}
    scales = {}
    with ExitStack() as stack:
        readers = {
            name: stack.enter_context(
                safe_open(source / name, framework="pt", device="cpu")
            )
            for name in set(source_index.values())
        }

        def get_tensor(key):
            return readers[source_index[key]].get_tensor(key)

        for filename, keys in groups.items():
            if filename == "qwen4-ple.safetensors":
                if len(keys) != 1:
                    raise ValueError("Expected exactly one Qwen4 PLE input table")
                (key,) = keys
                prefix = key.removesuffix(".weight")
                parts = ple_parts[prefix]
                if set(parts) != set(range(config["text_config"]["split_ngram_parts"])):
                    raise ValueError("The official PLE shard index is incomplete")
                scale = get_tensor(f"{prefix}.weight_scale")
                write_ngram(
                    staging / filename,
                    key,
                    [parts[i] for i in sorted(parts)],
                    shapes[key],
                    scale,
                    get_tensor,
                )
                scales[prefix] = scale.item()
            else:
                weights = {}
                for key in keys:
                    weights[key] = (
                        decode_weight(get_tensor, key)
                        if key in source_index
                        else decode_experts(get_tensor, key, shapes[key])
                    )
                    if tuple(weights[key].shape) != shapes[key]:
                        raise ValueError(f"Text weight dimensions do not match: {key}")
                save_file(weights, staging / filename, metadata={"format": "pt"})
            bf16_index.update(dict.fromkeys(keys, filename))
    (staging / INDEX_NAME).write_text(
        json.dumps({"weight_map": bf16_index}), encoding="utf-8"
    )
    (staging / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    for name in (
        "tokenization_qwen4.py",
        "encoding_qwen4.py",
        "tokenizer_config.json",
        "tiktoken.model",
    ):
        copyfile(source / name, staging / name)
    receipt = {
        "source": FP8_REPO,
        "revision": FP8_REVISION,
        "source_manifest_sha256": digest(manifest),
        "index_sha256": digest(staging / INDEX_NAME),
        "weight_dtype": "bfloat16",
        "num_text_tensors": len(bf16_index),
        "global_ple_scales": scales,
    }
    (staging / "qwen4_training_weights.json").write_text(
        json.dumps(receipt, indent=2), encoding="utf-8"
    )
    staging.rename(output)
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "manifest", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.source, args.manifest, args.output)))


if __name__ == "__main__":
    main()
