#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-3-Clause
# Run only in the weekly build stage of Dockerfile.npu.
set -eo pipefail

version='9.3.0~weekly.20261216.01'
repo=https://ascend.devcloud.huaweicloud.com/artifactory/cann-run-mirror/software/legacy/20261216000323579
case "$CI_DEVICE" in
    a2) ops=910b-ops; ops_sha=49e93e612fde3156430767523c6c356cf75a0662f48287e83d4e8a12d06db83e ;;
    a5) ops=950-ops; ops_sha=9bd21e9c62cbf991d1fed9428f221d9bb83029fe7e613dbded2753cc0110e0ff ;;
    *) echo "Unsupported CANN target: $CI_DEVICE" >&2; exit 2 ;;
esac

root=/usr/local/Ascend
[[ $(readlink -f "$root/cann") == "$root/cann-9.3.0-beta.2" ]] || {
    echo "The weekly build requires the CANN 9.3.0-beta.2 base image." >&2
    exit 1
}
workdir=$(mktemp -d)
trap 'rm -rf "$workdir"' EXIT
cd "$workdir"
if [[ -n ${CORPORATE_CA:-} ]]; then
    printf '%s\n' "$CORPORATE_CA" > /usr/local/share/ca-certificates/corporate-gateway.crt
    update-ca-certificates
fi

install_package() {
    local file="Ascend-cann-${1}_${version}_linux-aarch64.run"
    curl -fsSL --proto '=https' --retry 4 --connect-timeout 30 -o "$file" "$repo/$file"
    echo "$2  $file" | sha256sum --check -
    bash "$file" --quiet --install --install-path="$root"
    rm -f "$file"
}

# Keep Python available while dropping paths inherited from the beta image.
ln -s "$(python -c 'import sys; print(sys.prefix)')" /opt/cann-python
export PATH=/opt/cann-python/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
export LD_LIBRARY_PATH=/opt/cann-python/lib
unset ASCEND_HOME_PATH ASCEND_TOOLKIT_HOME ASCEND_TOOLKIT_LATEST_HOME ASCEND_OPP_PATH \
    ASCEND_AICPU_PATH CMAKE_PREFIX_PATH TOOLCHAIN_HOME PYTHONPATH
bash "$root/nnal/nnal_uninstall.sh" </dev/null
bash "$root/cann/cann_uninstall.sh" </dev/null

install_package toolkit fc6803940d4d59943aedca826644ed54059db4e707ca58ec61d342030f0e1505
install_package "$ops" "$ops_sha"
# NNAL locates the matching toolkit when installing ATB.
source "$root/ascend-toolkit/set_env.sh"
export ASCEND_TOOLKIT_HOME="$ASCEND_HOME_PATH"
install_package nnal 8ee069f30e7b6da61a4fc43ecea0241f66fc3da57e1764ad1ff2a95c7ce9c12f
source "$root/nnal/atb/set_env.sh" --cxx_abi=1
info="$ASCEND_HOME_PATH/share/info/hcomm/version.info"
grep -Fx 'release_channel=weekly' "$info"
grep -Fx 'timestamp=20261216_000323579' "$info"
