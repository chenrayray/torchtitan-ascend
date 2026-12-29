#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-3-Clause
# Build the Ascend 950 operators for the 96-head Kimi K3.1 DSA tests.
set -eo pipefail
# shellcheck disable=SC1091
source /usr/local/Ascend/ascend-toolkit/set_env.sh

workdir=$(mktemp -d)
trap 'rm -rf "$workdir"' EXIT
git clone --depth=1 --branch v9.3.0-beta2 https://gitcode.com/cann/ops-transformer.git "$workdir"
git -C "$workdir" apply < fixes/ops-transformer/sfag-query-heads.patch
cd "$workdir"
# Use the LIG kernel paired with SFAG in docs/models/kimi_k3_1.md.
git fetch --depth=1 origin 3394700121e069f9974d82a0f9285507c3076770
git restore --source=FETCH_HEAD --worktree -- attention/sparse_lightning_indexer_grad_kl_loss/op_kernel/arch35
bash build.sh --pkg --soc=ascend950 --vendor_name=kimik31_dsa \
    --ops=sparse_flash_attention_grad,sparse_lightning_indexer_grad_kl_loss -j"${MAX_JOBS:-32}"
bash build_out/cann-ops-transformer-kimik31_dsa_linux-aarch64.run --quiet
