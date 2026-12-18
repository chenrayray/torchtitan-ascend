#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-3-Clause
set -euo pipefail

# The TorchTitan wheel omits these files. Preserve their repo-relative paths.
files=(run_train.sh scripts/download_hf_assets.py tests/assets
       tests/integration_tests/{__init__,features,models}.py)
info=$(uv pip show torchtitan)
if [[ $# -gt 0 ]]; then
    # Docker already has the matching upstream checkout for CI.
    tar -C "$1" -cf - "${files[@]}" | tar -xf -
else
    version=$(sed -n 's/^Version: //p' <<< "$info")
    curl -fsSL --retry 3 "https://codeload.github.com/pytorch/torchtitan/tar.gz/refs/tags/v$version" |
        tar -xz --strip-components=1 "${files[@]/#/torchtitan-$version/}"
fi

# The multimodal loader resolves this dataset relative to its installed module.
site=$(sed -n 's/^Location: //p' <<< "$info")
mkdir -p "$site/tests/assets"
ln -sfn "$PWD/tests/assets/synthetic_multimodal" "$site/tests/assets/"
