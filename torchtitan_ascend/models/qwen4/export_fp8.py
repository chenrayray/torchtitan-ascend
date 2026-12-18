# SPDX-License-Identifier: BSD-3-Clause

"""Merge only the BF16 attention projections into a copy of official FP8."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from shutil import copyfile

import torch
import torch.distributed.checkpoint as dcp
from safetensors import safe_open

from .checkpoint import (
    BUFFER_BYTES,
    digest,
    FP8_REPO,
    FP8_REVISION,
    read_fp8_config,
    read_header,
    read_index,
    source_fingerprints,
    target_weights,
)


def adapter_state(
    checkpoint: Path, targets: list[str], rank: int
) -> dict[str, torch.Tensor]:
    reader = dcp.FileSystemReader(checkpoint)
    meta = reader.read_metadata().state_dict_metadata
    required = {
        f"{name.removesuffix('.weight')}.lora_{side}.weight"
        for name in targets
        for side in ("a", "b")
    }
    available = {
        name for name in meta if name.endswith((".lora_a.weight", ".lora_b.weight"))
    }
    if required != available:
        raise ValueError("Saved adapters do not match the FP8 export allowlist")
    state = {}
    for name in sorted(required):
        item = meta[name]
        if len(item.size) != 2 or item.size[0 if ".lora_a." in name else 1] != rank:
            raise ValueError(f"Adapter rank is inconsistent: {name}")
        if item.properties.dtype != torch.float32:
            raise ValueError(f"Adapter master weight is not FP32: {name}")
        state[name] = torch.empty(item.size, dtype=torch.float32)
    dcp.load(state, storage_reader=reader, no_dist=True)
    return state


def region_digest(stream, offset: int, count: int) -> bytes:
    stream.seek(offset)
    fingerprint = hashlib.sha256()
    while count:
        data = stream.read(min(count, BUFFER_BYTES))
        if not data:
            raise ValueError("Unexpected end of safetensors data")
        fingerprint.update(data)
        count -= len(data)
    return fingerprint.digest()


def patch_shard(
    source: Path,
    destination: Path,
    targets: list[str],
    adapters: dict[str, torch.Tensor],
    scale: float,
) -> dict[str, int]:
    copyfile(source, destination)
    raw_header, entries, data_start = read_header(source)
    modified = set()
    with (
        safe_open(source, framework="pt", device="cpu") as weights,
        destination.open("r+b") as output,
    ):
        for name in targets:
            entry = entries[name]
            if entry["dtype"] != "BF16":
                raise ValueError(f"Refusing to modify a non-BF16 projection: {name}")
            prefix = name.removesuffix(".weight")
            a = adapters[f"{prefix}.lora_a.weight"]
            b = adapters[f"{prefix}.lora_b.weight"]
            weight = weights.get_tensor(name)
            if (b.shape[0], a.shape[1]) != tuple(weight.shape):
                raise ValueError(f"Adapter dimensions do not match: {name}")
            merged = (weight.float() + (b @ a) * scale).bfloat16()
            if not merged.isfinite().all():
                raise ValueError(f"Non-finite merged tensor: {name}")
            data = merged.contiguous().view(torch.uint16).numpy().tobytes()
            begin, end = entry["data_offsets"]
            if len(data) != end - begin:
                raise ValueError(f"Merged tensor changed storage size: {name}")
            output.seek(data_start + begin)
            output.write(data)
            if not torch.equal(weight, merged):
                modified.add(name)
    if read_header(destination)[0] != raw_header:
        raise ValueError(f"Export unexpectedly changed the header of {source.name}")
    fp8 = scales = unchanged = 0
    with source.open("rb") as before, destination.open("rb") as after:
        for name, entry in entries.items():
            if name in targets:
                continue
            begin, end = entry["data_offsets"]
            if region_digest(before, data_start + begin, end - begin) != region_digest(
                after, data_start + begin, end - begin
            ):
                raise ValueError(
                    f"Export changed a tensor outside the allowlist: {name}"
                )
            unchanged += 1
            fp8 += entry["dtype"].startswith("F8_")
            scales += name.endswith((".weight_scale", ".weight_scale_inv"))
    return {
        "changed": len(modified),
        "unchanged": unchanged,
        "fp8": fp8,
        "scales": scales,
    }


def export(
    source: Path,
    manifest: Path,
    checkpoint: Path,
    output: Path,
    rank: int,
    alpha: float,
) -> dict:
    if output.exists() or not output.parent.is_dir():
        raise ValueError("Choose a new output folder under an existing parent")
    if rank <= 0 or not 0 < alpha < float("inf"):
        raise ValueError("LoRA rank and alpha must be positive")
    config = read_fp8_config(source)
    index = read_index(source)
    targets = target_weights(config, index)
    if len(targets) != 80:
        raise ValueError("Expected 60 GDN and 20 sparse-attention BF16 projections")
    excluded = set(config["quantization_config"]["modules_to_not_convert"])
    for target in targets:
        prefix = target.removesuffix(".weight")
        if prefix not in excluded or f"{prefix}.weight_scale_inv" in index:
            raise ValueError(f"Projection is not an unquantized BF16 target: {target}")
    source_shas = source_fingerprints(source, manifest)
    adapters = adapter_state(checkpoint, targets, rank)
    grouped = defaultdict(list)
    for name in targets:
        grouped[index[name]].append(name)
    staging = output.with_name(output.name + ".partial")
    staging.mkdir()
    result = {
        "source": FP8_REPO,
        "revision": FP8_REVISION,
        "source_manifest_sha256": digest(manifest),
        "checkpoint_metadata_sha256": digest(checkpoint / ".metadata"),
        "rank": rank,
        "alpha": alpha,
        "allowed_targets": targets,
        "patched_shards": sorted(grouped),
        "copied_shards": sorted(set(source_shas) - set(grouped)),
    }
    totals = dict.fromkeys(("changed", "unchanged", "fp8", "scales"), 0)
    for path in sorted(source.iterdir()):
        if not path.is_file() or path.name.startswith("."):
            continue
        destination = staging / path.name
        if path.name in grouped:
            counts = patch_shard(
                path, destination, grouped[path.name], adapters, alpha / rank
            )
        else:
            copyfile(path, destination)
            expected = source_shas.get(path.name) or digest(path)
            if digest(destination) != expected:
                raise ValueError(f"Unmodified export file is different: {path.name}")
            counts = {}
            if path.name in source_shas:
                _, entries, _ = read_header(path)
                counts = {
                    "unchanged": len(entries),
                    "fp8": sum(
                        record["dtype"].startswith("F8_") for record in entries.values()
                    ),
                    "scales": sum(
                        name.endswith((".weight_scale", ".weight_scale_inv"))
                        for name in entries
                    ),
                }
        for key, number in counts.items():
            totals[key] += number
    if not totals["changed"]:
        raise ValueError("The supplied adapter does not change any BF16 weight")
    result.update(totals)
    (staging / "qwen4_fp8_lora_export.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    staging.rename(output)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "manifest", "checkpoint", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--alpha", type=float, default=16)
    args = parser.parse_args()
    result = export(
        args.source, args.manifest, args.checkpoint, args.output, args.rank, args.alpha
    )
    print(
        json.dumps(
            {key: value for key, value in result.items() if key != "allowed_targets"}
        )
    )


if __name__ == "__main__":
    main()
