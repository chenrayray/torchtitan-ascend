# SPDX-License-Identifier: BSD-3-Clause

"""Decode the published VQ4 PTQ expert shards for native checkpoint loading."""

import argparse
import json
from pathlib import Path
from shutil import copyfile

from safetensors.torch import save_file

from .checkpoint import digest, FP8_REPO, FP8_REVISION, INDEX_NAME, read_index
from .vq4 import FrozenExperts


def prepare(source: Path, output: Path) -> None:
    text = source / "text-base"
    experts = FrozenExperts(source / "experts", verify=True)
    receipt = json.loads((text / "qwen4_training_weights.json").read_bytes())
    if (receipt["source"], receipt["revision"]) != (FP8_REPO, FP8_REVISION):
        raise ValueError("Expected the pinned text checkpoint")
    index = read_index(text)
    stage = output.with_name(output.name + ".partial")
    if output.exists():
        raise FileExistsError(output)
    stage.mkdir()
    for name in set(index.values()) | {
        "config.json",
        "tokenization_qwen4.py",
        "encoding_qwen4.py",
        "tokenizer_config.json",
        "tiktoken.model",
    }:
        if Path(name).name != name:
            raise ValueError("Unexpected file path in the Qwen4 text checkpoint")
        copyfile(text / name, stage / name)
    for layer in sorted(experts.index["layers"]):
        prefix = f"model.language_model.layers.{layer}.mlp.experts."
        keys = [prefix + projection for projection in ("gate_up_proj", "down_proj")]
        if any(key in index for key in keys):
            raise ValueError("The VQ4 text bundle must omit routed experts")
        filename = f"vq4-experts-{layer:03d}.safetensors"
        save_file(
            {key: experts(key, slice(0, 256)) for key in keys},
            stage / filename,
            metadata={"format": "pt"},
        )
        index.update(dict.fromkeys(keys, filename))
    (stage / INDEX_NAME).write_text(json.dumps({"weight_map": index}), encoding="utf-8")
    receipt.update(
        index_sha256=digest(stage / INDEX_NAME),
        num_text_tensors=len(index),
        vq4_ptq_index_sha256=experts.digest,
    )
    (stage / "qwen4_training_weights.json").write_text(
        json.dumps(receipt, indent=2), encoding="utf-8"
    )
    stage.rename(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    prepare(args.source, args.output)


if __name__ == "__main__":
    main()
