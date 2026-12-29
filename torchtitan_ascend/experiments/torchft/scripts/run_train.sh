#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-3-Clause
set -euo pipefail

# Resolve the debug recipe's tests/assets paths from the repository root.
cd "$(dirname -- "${BASH_SOURCE[0]}")/../../../.."

ENTRYPOINT=${ENTRYPOINT:-torchtitan_ascend.train}
MODULE=${MODULE:-torchtitan_ascend_recipes.torchft.qwen3_ft}
CONFIG=${CONFIG:-qwen3_ft_replica_0}
export TORCHFT_LIGHTHOUSE=${TORCHFT_LIGHTHOUSE:-http://localhost:29510}

replica_id=${CONFIG##*_}

export FT_NPUS_PER_REPLICA=${FT_NPUS_PER_REPLICA:-2}

port=$((60000 + 100 * replica_id))
export HCCL_NPU_SOCKET_PORT_RANGE=${HCCL_NPU_SOCKET_PORT_RANGE:-"$port-$((port + 99))"}
export TORCHFT_MANAGER_PORT=${TORCHFT_MANAGER_PORT:-$((29700 + replica_id))}
export PET_LOCAL_ADDR=${PET_LOCAL_ADDR:-127.0.0.1}
export TORCH_DEVICE_BACKEND_AUTOLOAD=1
export TORCHINDUCTOR_NPU_BACKEND=${TORCHINDUCTOR_NPU_BACKEND:-triton_experimental}

exec torchrun --nproc-per-node="$FT_NPUS_PER_REPLICA" --rdzv-backend=c10d --rdzv-endpoint=localhost:0 \
    --max-restarts="${MAX_RESTARTS:-3}" --local-ranks-filter="${LOG_RANK:-0}" --role rank --tee 3 \
    -m "$ENTRYPOINT" --module "$MODULE" --config "$CONFIG" \
    --output-dir "${TORCHFT_OUT_DIR:-outputs/ft_manual}" "$@"
