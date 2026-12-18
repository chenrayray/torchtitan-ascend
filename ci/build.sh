#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-3-Clause
set -euo pipefail

usage() {
    echo "Usage: $0 cpu <python-version> [docker build options...]"
    echo "       $0 <a2|a5> <python-version> <cann-version> [docker build options...]"
    echo 'Environment: PLATFORM (default linux/arm64), MAX_JOBS (default 32),'
    echo '             CORPORATE_CA_FILE (PEM to trust inside the image)'
}
target=${1:-}
case "$target" in
    -h|--help) usage; exit 0 ;;
    cpu) ;;
    a2) chip=910b ;;
    a5) chip=950 ;;
    *) usage >&2; exit 2 ;;
esac
if [[ ${2:-} != [0-9]* || ( $target != cpu && ${3:-} != [0-9]* ) ]]; then
    usage >&2
    exit 2
fi

repo_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
version=$(<"$repo_dir/assets/version.txt")
python_version=$2
shift 2
platform="${PLATFORM:-linux/arm64}"
if [[ $target == cpu ]]; then
    dockerfile=ci/Dockerfile.cpu
    tag="$version-cpu-bookworm-py$python_version"
    build_args=("$@")
else
    if [[ $platform != linux/arm64 ]]; then
        echo "The $target target requires PLATFORM=linux/arm64." >&2
        exit 2
    fi
    cann_version=$1
    shift
    dockerfile=ci/Dockerfile.npu
    tag="$version-cann$cann_version-$chip-ubuntu22.04-py$python_version"
    build_args=(--build-arg "MAX_JOBS=${MAX_JOBS:-32}" "$@"
                --build-arg "CANN_VERSION=$cann_version" --build-arg "DEVICE=$target")
fi

# The corporate gateway inspects TLS, so pip/uv need its root CA.
ca_file="${CORPORATE_CA_FILE:-}"
if [[ -z "$ca_file" ]]; then
    for candidate in \
        /etc/pki/ca-trust/source/anchors/huawei-web-secure-gateway-ca-v2.pem \
        /etc/pki/ca-trust/source/anchors/huawei-bpit-root.pem \
        /usr/local/share/ca-certificates/huawei-web-secure-gateway-ca-v2.crt
    do
        if [[ -f "$candidate" ]]; then
            ca_file="$candidate"
            break
        fi
    done
fi

if [[ -n "$ca_file" ]]; then
    echo "Using corporate CA: $ca_file" >&2
    build_args+=(--build-arg "CORPORATE_CA=$(cat "$ca_file")")
else
    echo "No corporate CA found; the image will not trust a TLS-inspecting proxy." >&2
fi

exec docker build --platform "$platform" -f "$repo_dir/$dockerfile" \
    -t "torchtitan-ascend:$tag" "${build_args[@]}" \
    --build-arg "PYTHON_VERSION=$python_version" "$repo_dir"
