#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-3-Clause
# Prepare the runtime environment and execute ci/testlists/<target>.txt via run_testlist.py.
set -euo pipefail

usage() {
    echo "Usage: $0 [cpu|a2-1card|a2-2card|a2-8card] [extra pytest arguments...]"
    echo 'Environment: WORKDIR (default /opt/torchtitan), BATCH (default 250)'
    echo '             JOBS (parallel pytest workers; default: auto for cpu/a2-1card, 1 otherwise)'
    echo '             Extra pytest arguments or PYTEST_ADDOPTS require JOBS=1.'
    echo '             SHARD (optional INDEX/TOTAL slice, default 1/1)'
    echo '             TESTLIST (default ci/testlists/<target>.txt; relative to the invocation directory)'
}
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
    usage
    exit 0
fi

TARGET="${1:-cpu}"
if [[ $# -gt 0 ]]; then
    shift
fi
case "$TARGET" in
    cpu|a2-1card|a2-2card|a2-8card) ;;
    *) usage >&2; exit 2 ;;
esac

export PYTHONUNBUFFERED=1
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source_dir="$(cd "$HERE/.." && pwd)"
WORKDIR="${WORKDIR:-/opt/torchtitan}"
LIST="${TESTLIST:-$HERE/testlists/$TARGET.txt}"
if [[ -f "$LIST" ]]; then
    LIST="$(cd "$(dirname "$LIST")" && pwd)/$(basename "$LIST")"
fi

# All CI testlist targets run single-node process groups on localhost; binding Gloo
# to loopback avoids multi-NIC hostname resolution timeouts in containerized runners.
if [[ -d /sys/class/net/lo ]]; then
    export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-lo}"
fi
if [[ "$TARGET" == a2* ]]; then
    # docker exec does not inherit environment changes made by the entrypoint.
    # shellcheck source=ci/npu-env.sh
    source "$HERE/npu-env.sh"
fi

runner=( "$HERE/run_testlist.py" --target "$TARGET" --source-dir "$source_dir"
    --workdir "$WORKDIR" --testlist "$LIST" )
# Validate options, testlist, and workdir before modifying installed packages.
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python "${runner[@]}" --validate-only -- "$@"

echo "[run-testlist] preparing environment for target=$TARGET (workdir=$WORKDIR) ..."
if [[ -n "${ATOMGIT_WORKSPACE:-}" && "$TARGET" == a2* ]]; then
    bash "$source_dir/scripts/build-npu-wheels.sh" --ensure-torch-npu
fi
image_repo=/opt/torchtitan-ascend
# A5 reuses the A2 lists but needs the TorchAO pair from the quant extra.
deps_target=$TARGET
if [[ $TARGET == a2* && ${CI_DEVICE:-} == a5 ]]; then
    deps_target=a5
fi
deps_ready() {
    [[ -d "$image_repo" ]] || return 1
    cmp -s "$source_dir/pyproject.toml" "$image_repo/pyproject.toml" || return 1
    cmp -s "$source_dir/constraints.txt" "$image_repo/constraints.txt" || return 1
    cmp -s "$source_dir/overrides.txt" "$image_repo/overrides.txt" || return 1
    case "$deps_target" in
        cpu) TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -c 'import dist_moe, fsdp_turbo, hyper_parallel, torchao, triton' >/dev/null 2>&1 ;;
        a5) TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -c 'import torchao, torchao_ascend' >/dev/null 2>&1 ;;
        a2-2card) TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -c 'import torchao' >/dev/null 2>&1 ;;
        *) return 0 ;;
    esac
}

# GitCode runs the workflow from main against a prebuilt image.
# Refresh the PR's test dependencies when dependency pins change and keep matching image runs offline.
test_deps=()
if [[ -n "${ATOMGIT_WORKSPACE:-}" ]] && ! deps_ready; then
    case "$deps_target" in
        cpu) test_deps=(--group ci-cpu -r pyproject.toml --extra hyper-parallel --extra fsdpturbo --excludes requirements.txt) ;;
        a5) test_deps=(-r pyproject.toml --extra quant --excludes requirements.txt) ;;
        a2-2card) test_deps=(--group ci) ;;
    esac
fi
uv pip install --directory "$source_dir" --python "$(command -v python)" \
    -c constraints.txt --override overrides.txt --no-build-isolation --no-deps -e . "${test_deps[@]}"

if [[ "$TARGET" == a2* ]]; then
    # Overlay the upstream-mirror tree only. Entries under tests/torchtitan-ascend/
    # run directly from the repository checkout instead of being copied, so
    # repository files never shadow upstream ones and integration assets stay at
    # their repository-relative paths (see tests/README.md).
    cp -a "$source_dir/tests/torchtitan/." "$WORKDIR/tests/"
else
    cp -a "$source_dir/tests/torchtitan/unit_tests/cpu/." "$WORKDIR/tests/unit_tests/cpu/"
fi
cp "$source_dir/tests/conftest.py" "$WORKDIR/tests/"

revision="$(git -C "$source_dir" rev-parse --verify HEAD 2>/dev/null || echo unknown)"
echo "[run-testlist] checkout=$revision"
exec python "${runner[@]}" -- "$@"
