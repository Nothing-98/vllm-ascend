#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Build only in a new, user-owned directory with the P253 toolchain loaded.
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
out=$(realpath -m "${1:?pass a fresh output directory}")
: "${ASCEND_HOME_PATH:?source the toolkit environment first}"
: "${FLA_ROOT:?set FLA_ROOT to the installed fla_npu ascendc directory}"
mkdir "$out"
cp "$src/r4route/dispatch4.py" "$out/"
for spec in r4conv/exact:exact r4route/route4:route4 unperm:w2048 fuse:f2048 r6safe:r6safe hc_residual_header:hc_residual_header; do
    bisheng -O2 -fPIC -shared -xasc --npu-arch=dav-2201 "$src/${spec%:*}.asc" \
        -o "$out/${spec#*:}.so" -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime
done
mkdir "$out/v9"
# Use the external FLA header tree with the matching guarded epilogue.
cp -RL "${FLA_FWD_O:?set to the prepared chunk_fwd_o directory}" "$out/v9/fla_o"
for op in v9 compress r4compress; do
    cmake -S "$src/$op" -B "$out/$op" -DCMAKE_BUILD_TYPE=Release -DFLA_ROOT="$FLA_ROOT"
    cmake --build "$out/$op" --parallel 4
done
