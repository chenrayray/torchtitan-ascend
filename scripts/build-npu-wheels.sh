#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-3-Clause
set -euo pipefail

repo=$(cd "$(dirname "$0")/.." && pwd)
install=(uv pip install -c "$repo/constraints.txt" --override "$repo/overrides.txt")
build_dir=$(mktemp -d)
trap 'rm -rf "$build_dir"' EXIT
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 MAX_JOBS="${MAX_JOBS:-16}"

"${install[@]}" pyyaml typing-extensions 'setuptools>=81' wheel 'cmake>=3.20,<4' \
    numpy 'ninja>=1.11.1' nanobind auditwheel 'pybind11==3.1.0'

git init -q "$build_dir/torch_npu"
cd "$build_dir/torch_npu"
git remote add origin https://gitcode.com/Ascend/pytorch.git
git fetch --depth=1 origin 1a25e6bedae48ed57ad2e5c2486d7242d2cea305
git checkout -q --detach FETCH_HEAD
git submodule update --init --recursive --depth=1
git apply "$repo/fixes/torch_npu/storage.patch"
mkdir -p build/packages
DISABLE_INSTALL_FXRT=TRUE DISABLE_RPC_FRAMEWORK=TRUE python setup.py build bdist_wheel
"${install[@]}" --no-deps dist/torch_npu-*.whl

# The source build uses BishengIR from the matching release wheel.
cd "$build_dir"
"${install[@]}" --reinstall-package triton-ascend --extra-index-url https://mirrors.huaweicloud.com/ascend/repos/pypi triton-ascend
if [[ "${1:-}" == --release-triton ]]; then exit 0; fi
release=$(uv pip show triton-ascend)
version=$(sed -n 's/^Version: //p' <<< "$release")
site_packages=$(sed -n 's/^Location: //p' <<< "$release")
git clone --depth=1 --branch "v$version" https://github.com/triton-lang/triton-ascend.git
cd triton-ascend
# Triton builds against prebuilt LLVM and only needs first-level submodules.
git submodule update --init --depth=1
git apply "$repo/fixes/triton-ascend/TA-3-cxx20-launcher.patch" "$repo/fixes/triton-ascend/zero-stride-store.patch"
PATH="/usr/lib/llvm-15/bin:$PATH" TRITON_HOME="${TRITON_HOME:-$build_dir}" \
    TRITON_ASCEND_BISHENGIR_PATH="$site_packages/triton/backends/ascend/bishengir" \
    TRITON_BUILD_WITH_CLANG_LLD=true TRITON_BUILD_PROTON=OFF TRITON_WHEEL_NAME=triton-ascend \
    TRITON_APPEND_CMAKE_ARGS='-DTRITON_BUILD_UT=OFF' python setup.py bdist_wheel
"${install[@]}" --no-deps --force-reinstall dist/triton_ascend-*.whl
