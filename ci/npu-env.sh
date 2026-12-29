#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-3-Clause
# CANN's setup scripts read unset variables. Both CI callers enable nounset.
# shellcheck disable=SC1090,SC1091
set +u
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source "$ASCEND_HOME_PATH/share/info/ascendnpu-ir/bin/set_env.sh"
source /usr/local/Ascend/nnal/atb/set_env.sh --cxx_abi=1
set -u

# CANN setup can reset LD_LIBRARY_PATH while keeping ASCEND_CUSTOM_OPP_PATH.
dsa_opp="$ASCEND_HOME_PATH/opp/vendors/kimik31_dsa_transformer"
if [[ -d "$dsa_opp" ]]; then
    if [[ ":${ASCEND_CUSTOM_OPP_PATH:-}:" != *":$dsa_opp:"* ]]; then
        export ASCEND_CUSTOM_OPP_PATH="$dsa_opp${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
    fi
    if [[ ":$LD_LIBRARY_PATH:" != *":$dsa_opp/op_api/lib:"* ]]; then
        export LD_LIBRARY_PATH="$dsa_opp/op_api/lib:$LD_LIBRARY_PATH"
    fi
fi
unset dsa_opp
