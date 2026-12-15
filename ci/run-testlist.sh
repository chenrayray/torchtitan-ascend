#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run only the entries listed in ci/testlists/<target>.txt.
set -euo pipefail

usage() {
    echo "Usage: $0 [cpu|a2-1card|a2-2card|a2-8card] [extra pytest arguments...]"
    echo 'Environment: WORKDIR (default /opt/torchtitan), BATCH (default 150)'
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
BATCH="${BATCH:-150}"
if [[ ! "$BATCH" =~ ^[1-9][0-9]*$ ]]; then
    echo 'ERROR: BATCH must be a positive integer' >&2
    exit 2
fi

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ "$TARGET" == a2* ]]; then
    # docker exec does not inherit environment changes made by the entrypoint.
    # shellcheck source=ci/npu-env.sh
    source "$HERE/npu-env.sh"
    # TODO: Remove this exclusion when the CI Compressor accepts grad_enabled=True.
    # Keep all eight cases available for direct pytest runs on training-capable CANN.
    set -- --deselect=tests/torchtitan-ascend/unit_tests/gpu/models/deepseek_v4_1/test_compressor.py:: "$@"
fi

LIST="${TESTLIST:-$HERE/testlists/$TARGET.txt}"
if [[ ! -f "$LIST" ]]; then
    echo "ERROR: test list not found: $LIST" >&2
    exit 2
fi

CASES="$(mktemp)"
PARTS_DIR="$(mktemp -d)"
trap 'rm -rf "$CASES" "$PARTS_DIR"' EXIT
sed '/^[[:space:]]*#/d; /^[[:space:]]*$/d' "$LIST" > "$CASES"
COUNT=$(wc -l < "$CASES")
if [[ "$COUNT" -eq 0 ]]; then
    echo "ERROR: no test cases in $LIST" >&2
    exit 2
fi
echo "[run-testlist] target=$TARGET entries=$COUNT"

WORKDIR="${WORKDIR:-/opt/torchtitan}"
cd "$WORKDIR" || { echo "ERROR: workdir $WORKDIR not found" >&2; exit 2; }

source_dir="$(cd "$HERE/.." && pwd)"
# GitCode runs the workflow from main against a prebuilt image.
# Refresh the PR's test dependencies there and keep local image runs offline.
test_deps=()
if [[ -n "${ATOMGIT_WORKSPACE:-}" ]]; then
    case "$TARGET" in
        cpu) test_deps=(--group ci-cpu -r pyproject.toml --extra hyper-parallel --excludes requirements.txt) ;;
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
    cp -a "$source_dir/tests/torchtitan/." ./tests/
    device=gpu
else
    cp -a "$source_dir/tests/torchtitan/unit_tests/cpu/." ./tests/unit_tests/cpu/
    device=cpu
fi
cp "$source_dir/tests/conftest.py" ./tests/

# Run one source of test cases in batches.
run_batched() {
    local cases="$1"
    shift
    local workdir="$1"
    shift
    if [[ ! -s "$cases" ]]; then
        return 0
    fi
    (
        cd "$workdir" || exit 2
        local parts_dir batch_status
        parts_dir="$(mktemp -d)"
        split -l "$BATCH" "$cases" "$parts_dir/part."
        local num_batches=0
        for part in "$parts_dir"/part.*; do
            num_batches=$((num_batches + 1))
            local batch=()
            while IFS= read -r one; do
                batch+=("$one")
            done < "$part"
            echo "[run-testlist] batch $num_batches: running ${#batch[@]} entries"
            if python -m pytest "$@" -vv -rfEs --color=no "${batch[@]}" 2>&1 | tee "$batch_log"; then
                touch "$PARTS_DIR/selected"
            else
                batch_status=$?
                # A pytest filter can deselect an entire batch.
                if [[ $batch_status == 5 ]] && grep -q 'deselected' "$batch_log"; then
                    continue
                fi
                printf '\nBatch %s (%s entries), exit code %s\n' \
                    "$num_batches" "${#batch[@]}" "$batch_status" >> "$failure_summary"
                # Pytest can print a usage error on the same line as its collection status.
                awk -v status="$batch_status" '
                    { sub(/^collecting \.\.\. /, "") }
                    /^ERROR: / { print }
                    /^ERROR: (not found:|file or directory not found:)/ { missing_entry = 1 }
                    /^=+ short test summary info =+$/ { in_summary = 1; next }
                    /^=+/ { in_summary = 0 }
                    in_summary && /^(FAILED|ERROR) / { print }
                    END {
                        if (status == 4 && missing_entry)
                            print "Batch not executed because a listed test could not be found."
                    }
                ' "$batch_log" >> "$failure_summary"
            fi
        done
        rm -rf "$parts_dir"
    )
}

failure_summary="$PARTS_DIR/failures.log"
batch_log="$PARTS_DIR/batch.log"
: > "$failure_summary"

run_batched "$CASES" "$WORKDIR" "$@"
(cd "$source_dir" && find "tests/torchtitan-ascend/unit_tests/$device" -name 'test_*.py' | sort) \
    > "$PARTS_DIR/ascend-cases.txt"
run_batched "$PARTS_DIR/ascend-cases.txt" "$source_dir" "$@"

ASCEND_COUNT="$(wc -l < "$PARTS_DIR/ascend-cases.txt")"

if [[ -s "$failure_summary" ]]; then
    echo
    echo '[run-testlist] ===== failed batches (full pytest output above) ====='
    cat "$failure_summary"
    exit 1
fi
if [[ ! -f "$PARTS_DIR/selected" ]]; then
    echo "ERROR: no tests selected" >&2
    exit 1
fi

echo "[run-testlist] completed $COUNT list entries and $ASCEND_COUNT ascend test files without pytest failures; check pytest summaries for skips"
