#!/usr/bin/env bash
set -eo pipefail
source /usr/local/Ascend/cann/set_env.sh 2>/dev/null || source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || true
CANN=$(ls -d /usr/local/Ascend/cann-9.3*/aarch64-linux | head -n 1)
SRC_DIR="$(cd "$(dirname "$0")" && pwd)"
OUT_DIR=/workspace/build_w5/qsa_prewrite
mkdir -p "$OUT_DIR"

PYINC=$(python3 -c 'import sysconfig; print(sysconfig.get_path("include"))')
TORCH_DIR=$(python3 -c 'import torch, os; print(os.path.dirname(torch.__file__))')
NPU_DIR=$(python3 -c 'import torch_npu, os; print(os.path.dirname(torch_npu.__file__))')

echo "=== [qsa_prewrite] bisheng (dav-c220-vec) CANN=$CANN ==="
bisheng --cce-aicore-arch=dav-c220-vec -x cce -O3 -std=c++17 -shared -fPIC \
  -I"$CANN/include" \
  -I"$CANN/include/ascendc/basic_api" \
  -I"$CANN/include/ascendc/basic_api/interface" \
  -I"$CANN/include/ascendc/basic_api/impl" \
  -I"$CANN/include/ascendc/highlevel_api" \
  -I"$CANN/tikcpp/tikcfw" \
  -I"$CANN/tikcpp/tikcfw/interface" \
  -I"$CANN/tikcpp/tikcfw/impl" \
  -L"$CANN/lib64" -lruntime -lascendcl \
  "$SRC_DIR/mega_qsa_prewrite_nz.cpp" \
  -o "$OUT_DIR/libmega_qsa_prewrite_nz.so"

echo "=== [qsa_prewrite] g++ (mega_qsa_prewrite_nz_ext) ==="
g++ -O3 -std=c++17 -shared -fPIC -D_GLIBCXX_USE_CXX11_ABI=1 \
  -DTORCH_EXTENSION_NAME=mega_qsa_prewrite_nz_ext \
  -I"$PYINC" -I"$TORCH_DIR/include" -I"$TORCH_DIR/include/torch/csrc/api/include" \
  -I"$NPU_DIR/include" -I"$CANN/include" \
  "$SRC_DIR/mega_qsa_prewrite_nz_ops.cpp" \
  -L"$TORCH_DIR/lib" -L"$NPU_DIR/lib" -L"$OUT_DIR" \
  -Wl,-rpath,'$ORIGIN' -Wl,-rpath,"$TORCH_DIR/lib" -Wl,-rpath,"$NPU_DIR/lib" \
  -lmega_qsa_prewrite_nz -ltorch -ltorch_python -ltorch_npu -lc10 \
  -o "$OUT_DIR/mega_qsa_prewrite_nz_ext.so"

ls -lh "$OUT_DIR"
echo "BUILD_QSA_PREWRITE_OK"
