#!/usr/bin/env bash
set -eo pipefail
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh --cxx_abi=1

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
OUT_DIR="${1:-$SCRIPT_DIR/build}"
mkdir -p "$OUT_DIR"

ASCEND_INC=/usr/local/Ascend/ascend-toolkit/latest/include
ASCEND_LIB=/usr/local/Ascend/ascend-toolkit/latest/lib64
PY_INC=$(python3 -c 'import sysconfig; print(sysconfig.get_path("include"))')
TORCH_DIR=$(python3 -c 'import torch, os; print(os.path.dirname(torch.__file__))')
TORCH_NPU_DIR=$(python3 -c 'import torch_npu, os; print(os.path.dirname(torch_npu.__file__))')

echo "[1/2] Compiling pack_qsa_indices_v14.cpp (dav-c220-vec)..."
bisheng -xcce -O2 -std=c++17 \
    --cce-aicore-arch=dav-c220-vec \
    -mllvm -cce-aicore-stack-size=0x8000 \
    -mllvm -cce-aicore-function-stack-size=0x8000 \
    -mllvm -cce-aicore-record-overflow=true \
    -mllvm -cce-aicore-addr-transform \
    -I"$ASCEND_INC" -I"$ASCEND_INC/tikcpp" \
    -I"$ASCEND_INC/tikcpp/tikcfw" \
    -I"$ASCEND_INC/tikcpp/tikcfw/impl" \
    -I"$ASCEND_INC/tikcpp/tikcfw/interface" \
    -I"$ASCEND_INC/tikcpp/tikcfw/inner_interface" \
    -fPIC -shared \
    "$SCRIPT_DIR/pack_qsa_indices_v14.cpp" \
    -L"$ASCEND_LIB" -lruntime -lascendcl \
    -o "$OUT_DIR/libpack_qsa_indices_v14.so"

echo "[2/2] Compiling PyBind11 wrapper qsa_v14_ext.so..."
g++ -O3 -std=c++17 -fPIC -shared \
    -DTORCH_EXTENSION_NAME=qsa_v14_ext \
    -D_GLIBCXX_USE_CXX11_ABI=1 \
    -I"$PY_INC" \
    -I"$TORCH_DIR/include" \
    -I"$TORCH_DIR/include/torch/csrc/api/include" \
    -I"$TORCH_NPU_DIR/include" \
    -I"$ASCEND_INC" \
    "$SCRIPT_DIR/qsa_v14_ops.cpp" \
    -L"$OUT_DIR" -lpack_qsa_indices_v14 \
    -L"$TORCH_DIR/lib" -ltorch -ltorch_cpu -lc10 -ltorch_python \
    -L"$TORCH_NPU_DIR/lib" -ltorch_npu \
    -L"$ASCEND_LIB" -lruntime -lascendcl \
    -Wl,-rpath,'$ORIGIN' \
    -o "$OUT_DIR/qsa_v14_ext.so"

echo "[OK] Built $OUT_DIR/qsa_v14_ext.so"
