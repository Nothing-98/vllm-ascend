#!/usr/bin/env bash
set -eo pipefail
source /usr/local/Ascend/cann/set_env.sh 2>/dev/null || source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || true
CANN=$(ls -d /usr/local/Ascend/cann-9.3*/aarch64-linux | head -n 1)
SRC="$(cd "$(dirname "$0")" && pwd)"
OUT=/workspace/build_r369/fused_unpermute
mkdir -p "$OUT"

bisheng --cce-aicore-arch=dav-c220-vec -x cce -O3 -std=c++17 -shared -fPIC \
  -I"$CANN/include" \
  -I"$CANN/include/ascendc/basic_api" \
  -I"$CANN/include/ascendc/basic_api/interface" \
  -I"$CANN/include/ascendc/basic_api/impl" \
  -I"$CANN/include/ascendc/highlevel_api" \
  -I"$CANN/tikcpp/tikcfw" \
  -I"$CANN/tikcpp/tikcfw/interface" \
  -I"$CANN/tikcpp/tikcfw/impl" \
  "$SRC/fused_moe_unpermute_kernel.cpp" -o "$OUT/libfused_moe_unpermute_kernel.so" \
  -L"$CANN/lib64" -lruntime -lascendcl

PYINC=$(python3 -c 'import sysconfig; print(sysconfig.get_path("include"))')
TORCH_DIR=$(python3 -c 'import torch, os; print(os.path.dirname(torch.__file__))')
NPU_DIR=$(python3 -c 'import torch_npu, os; print(os.path.dirname(torch_npu.__file__))')

g++ -O3 -std=c++17 -shared -fPIC -D_GLIBCXX_USE_CXX11_ABI=1 \
  -DTORCH_EXTENSION_NAME=fused_moe_unpermute_ext \
  -I"$PYINC" -I"$TORCH_DIR/include" -I"$TORCH_DIR/include/torch/csrc/api/include" \
  -I"$NPU_DIR/include" -I"$CANN/include" \
  "$SRC/fused_moe_unpermute_ops.cpp" \
  -L"$TORCH_DIR/lib" -L"$NPU_DIR/lib" -L"$OUT" \
  -Wl,-rpath,"$OUT" -Wl,-rpath,"$TORCH_DIR/lib" -Wl,-rpath,"$NPU_DIR/lib" \
  -lfused_moe_unpermute_kernel -ltorch -ltorch_python -ltorch_npu -lc10 \
  -o "$OUT/fused_moe_unpermute_ext.so"

ls -lh "$OUT/"
echo "[BUILD_UNPERMUTE] ALL_OK"
