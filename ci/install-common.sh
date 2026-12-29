#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-3-Clause
set -euo pipefail

apt-get update
apt-get install -y --no-install-recommends \
    git build-essential libnuma1 ca-certificates curl wget vim less jq procps \
    iproute2 iputils-ping netcat-openbsd rsync unzip "$@"
rm -rf /var/lib/apt/lists/*
printf '%s\n' "alias ll='ls -alF'" >> /etc/bash.bashrc
if [[ -n "$CORPORATE_CA" ]]; then
    printf '%s\n' "$CORPORATE_CA" > /usr/local/share/ca-certificates/corporate-gateway.crt
    update-ca-certificates
fi

python -m venv "$VIRTUAL_ENV"
pip install --no-cache-dir uv 'setuptools>=77' wheel
# Use the CPU wheel index for PyTorch and the configured PyPI mirror for its dependencies.
uv pip install -c constraints.txt --override overrides.txt --torch-backend cpu torch torchvision
uv pip install -c constraints.txt --override overrides.txt -r requirements.txt -r requirements-dev.txt

# The TorchTitan wheel omits the upstream test suite.
version=$(uv pip show torchtitan | sed -n 's/^Version: //p')
for attempt in 1 2 3; do
    git clone --depth=1 --branch "v$version" https://github.com/pytorch/torchtitan.git /opt/torchtitan && break
    if (( attempt == 3 )); then exit 1; fi
done
# Update the test revision with the TorchTitan requirement.
expected_revision=cfd0d6e12a137fd36175b5fa3a69d240705894da
actual_revision=$(git -C /opt/torchtitan rev-parse HEAD)
if [[ "$actual_revision" != "$expected_revision" ]]; then
    echo "Unexpected TorchTitan v$version revision: $actual_revision (expected $expected_revision)" >&2
    exit 1
fi
