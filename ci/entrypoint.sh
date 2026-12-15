#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

if [[ "$CI_DEVICE" == a2 || "$CI_DEVICE" == a5 ]]; then
    # shellcheck source=ci/npu-env.sh
    source "$(dirname "${BASH_SOURCE[0]}")/npu-env.sh"
    python -c 'import torch; assert torch.npu.is_available(), "No visible Ascend NPU"'
fi
exec "$@"
