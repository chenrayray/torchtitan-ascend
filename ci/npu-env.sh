#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-3-Clause
# CANN's setup scripts read unset variables. Both CI callers enable nounset.
# shellcheck disable=SC1090,SC1091
set +u
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source "$ASCEND_HOME_PATH/share/info/ascendnpu-ir/bin/set_env.sh"
source /usr/local/Ascend/nnal/atb/set_env.sh --cxx_abi=1
set -u
