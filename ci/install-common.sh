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
uv pip install -c constraints.txt --override overrides.txt --index-url https://download.pytorch.org/whl/cpu torch torchvision
uv pip install -c constraints.txt --override overrides.txt -r requirements.txt -r requirements-dev.txt

# The TorchTitan wheel omits the upstream test suite.
version=$(uv pip show torchtitan | sed -n 's/^Version: //p')
git clone --depth=1 --branch "v$version" https://github.com/pytorch/torchtitan.git /opt/torchtitan
