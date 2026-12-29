#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-3-Clause
# PyTorch 2.16 removed c10::string_view. Keep each CANN release's MLA signatures.
set -euo pipefail

cd "${1:?Expected CANN site-packages directory}/cann_ops_transformer/csrc/attention"
for file in quant_flash_mla.cpp sparse_flash_mla.cpp sparse_flash_mla_grad.cpp; do
    test -f "$file"
    if grep -q 'c10::string_view' "$file"; then
        sed -i -e '/^#include <torch\/extension.h>/i#include <string_view>' \
               -e 's/c10::string_view/std::string_view/g' "$file"
    fi
done
