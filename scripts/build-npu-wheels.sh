#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-3-Clause
set -euo pipefail

repo=$(cd "$(dirname "$0")/.." && pwd)
install=(uv pip install -c "$repo/constraints.txt" --override "$repo/overrides.txt")
build_dir=$(mktemp -d)
trap 'rm -rf "$build_dir"' EXIT
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 MAX_JOBS="${MAX_JOBS:-16}"

# GitCode rejects uv's HEAD request, so download the pinned wheel with GET.
arch=$(uname -m)
case "$arch" in
    aarch64) sha256=d3a3e68e17a61025d335320cac8a5a04a89bff7f114cc1d986263f616a379a68 ;;
    x86_64) sha256=b3d2da70500ae842fcefd1d8a26ff835141bcdedeb5e3743a1409ce7b6638e71 ;;
    *) echo "Unsupported torch_npu wheel architecture: $arch" >&2; exit 1 ;;
esac
url="https://gitcode.com/Ascend/pytorch/releases/download/compatibility_release-pytorch2.16.0/torch_npu-2.16.0rc1-cp312-cp312-manylinux_2_28_${arch}.whl"
wheel="$build_dir/${url##*/}"
curl -fsSL --proto '=https' --retry 3 -o "$wheel" "$url"
echo "$sha256  $wheel" | sha256sum --check -
"${install[@]}" --python "$(command -v python)" --no-deps --force-reinstall "$wheel"
if [[ "${1:-}" == --ensure-torch-npu ]]; then exit 0; fi

"${install[@]}" pyyaml typing-extensions 'setuptools>=81' wheel 'cmake>=3.20,<4' \
    numpy 'ninja>=1.11.1' nanobind auditwheel 'pybind11==3.1.0'

# The source build uses BishengIR from the matching release wheel.
cd "$build_dir"
"${install[@]}" --reinstall-package triton-ascend --extra-index-url https://mirrors.huaweicloud.com/ascend/repos/pypi triton-ascend
if [[ "${1:-}" == --release-triton ]]; then exit 0; fi
release=$(uv pip show triton-ascend)
version=$(sed -n 's/^Version: //p' <<< "$release")
site_packages=$(sed -n 's/^Location: //p' <<< "$release")
for attempt in 1 2 3; do
    git clone --depth=1 --branch "v$version" https://github.com/triton-lang/triton-ascend.git && break
    if (( attempt == 3 )); then exit 1; fi
done
cd triton-ascend
# Triton builds against prebuilt LLVM and only needs first-level submodules.
git submodule update --init --depth=1
git apply "$repo/fixes/triton-ascend/TA-3-cxx20-launcher.patch" "$repo/fixes/triton-ascend/zero-stride-store.patch"
PATH="/usr/lib/llvm-15/bin:$PATH" TRITON_HOME="${TRITON_HOME:-$build_dir}" \
    TRITON_ASCEND_BISHENGIR_PATH="$site_packages/triton/backends/ascend/bishengir" \
    TRITON_BUILD_WITH_CLANG_LLD=true TRITON_BUILD_PROTON=OFF TRITON_WHEEL_NAME=triton-ascend \
    TRITON_APPEND_CMAKE_ARGS='-DTRITON_BUILD_UT=OFF' python setup.py bdist_wheel
"${install[@]}" --no-deps --force-reinstall dist/triton_ascend-*.whl
