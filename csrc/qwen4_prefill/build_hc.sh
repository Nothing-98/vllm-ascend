#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
# Build only the AscendC HC prefill helpers (f2048.so and hc_residual_header.so).
set -euo pipefail

src=$(cd "$(dirname "$0")" && pwd)
out=$(realpath -m "${1:?pass a fresh output directory}")
: "${ASCEND_HOME_PATH:?source the CANN toolkit environment first}"

mkdir -p "$out"
for spec in fuse:f2048 hc_residual_header:hc_residual_header; do
    bisheng -O2 -fPIC -shared -xasc --npu-arch=dav-2201 \
        "$src/${spec%:*}.asc" \
        -o "$out/${spec#*:}.so" \
        -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime
done
