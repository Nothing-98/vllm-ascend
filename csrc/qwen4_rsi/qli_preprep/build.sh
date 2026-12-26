#!/bin/bash
set -eo pipefail

SRC_DIR="$(cd "$(dirname "$0")" && pwd)"
OUT_DIR=/workspace/build_w5/qli_preprep
mkdir -p "$OUT_DIR"

CANN=$(ls -d /usr/local/Ascend/cann-9.3*/aarch64-linux | head -n 1)
echo "[build] CANN=$CANN"

bisheng --cce-aicore-arch=dav-c220-vec -x cce -O3 -std=c++17 -shared -fPIC \
    -I"$CANN/include" \
    -I"$CANN/tikcpp/tikcfw" \
    -I"$CANN/tikcpp/tikcfw/impl" \
    -I"$CANN/tikcpp/tikcfw/interface" \
    "$SRC_DIR/mega_qli_preprep.cpp" \
    -L"$CANN/lib64" -lruntime -lascendcl \
    -o "$OUT_DIR/libmega_qli_preprep.so"

PY_INC=$(python3 -c "import sysconfig; print(sysconfig.get_path('include'))")
TORCH_DIR=$(python3 -c "import torch, os; print(os.path.dirname(torch.__file__))")
NPU_DIR=$(python3 -c "import torch_npu, os; print(os.path.dirname(torch_npu.__file__))")
ABI=$(python3 -c "import torch; print(int(torch._C._GLIBCXX_USE_CXX11_ABI))")

g++ -O3 -std=c++17 -shared -fPIC \
    -DTORCH_EXTENSION_NAME=mega_qli_preprep_ext \
    -D_GLIBCXX_USE_CXX11_ABI=$ABI \
    -I"$PY_INC" \
    -I"$TORCH_DIR/include" \
    -I"$TORCH_DIR/include/torch/csrc/api/include" \
    -I"$NPU_DIR/include" \
    "$SRC_DIR/mega_qli_preprep_ops.cpp" \
    -L"$OUT_DIR" -lmega_qli_preprep \
    -L"$TORCH_DIR/lib" -ltorch -ltorch_cpu -ltorch_python -lc10 \
    -L"$NPU_DIR/lib" -ltorch_npu \
    -Wl,-rpath,"$OUT_DIR" \
    -Wl,-rpath,"$TORCH_DIR/lib" \
    -Wl,-rpath,"$NPU_DIR/lib" \
    -o "$OUT_DIR/mega_qli_preprep_ext.so"

ls -lh "$OUT_DIR"
echo "[build] mega_qli_preprep OK"
