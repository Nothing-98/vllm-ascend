#!/usr/bin/env bash
set -eo pipefail
source /usr/local/Ascend/cann/set_env.sh 2>/dev/null || source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || true
CANN=$(ls -d /usr/local/Ascend/cann-9.3*/aarch64-linux | head -n 1)
PYINC=$(python3 -c 'import sysconfig; print(sysconfig.get_path("include"))')
TORCH_DIR=$(python3 -c 'import torch, os; print(os.path.dirname(torch.__file__))')
NPU_DIR=$(python3 -c 'import torch_npu, os; print(os.path.dirname(torch_npu.__file__))')

# Build Mega-GDN-Verify V3.1 (Native Strided + Lazy Commit)
SRC2="$(cd "$(dirname "$0")" && pwd)"
OUT2="${VLLM_ASCEND_W9_BUILD_DIR:-/workspace/build_w9}/gdn_verify"
mkdir -p "$OUT2"
bisheng --npu-arch=dav-2201 -x asc -O3 -std=c++17 -shared -fPIC \
  -I"$CANN/include" \
  -I"$CANN/include/ascendc/basic_api" \
  -I"$CANN/include/ascendc/basic_api/interface" \
  -I"$CANN/include/ascendc/basic_api/impl" \
  -I"$CANN/include/ascendc/highlevel_api" \
  -I"$CANN/tikcpp/tikcfw" \
  -I"$CANN/tikcpp/tikcfw/interface" \
  -I"$CANN/tikcpp/tikcfw/impl" \
  "$SRC2/gdn_mega_verify.cpp" -o "$OUT2/libgdn_mega_verify_kernel.so" \
  -L"$CANN/lib64" -lruntime -lascendcl

g++ -O3 -std=c++17 -shared -fPIC -D_GLIBCXX_USE_CXX11_ABI=1 \
  -DTORCH_EXTENSION_NAME=gdn_verify_ext \
  -I"$PYINC" -I"$TORCH_DIR/include" -I"$TORCH_DIR/include/torch/csrc/api/include" \
  -I"$NPU_DIR/include" -I"$CANN/include" \
  "$SRC2/gdn_mega_verify_bind.cpp" \
  -L"$TORCH_DIR/lib" -L"$NPU_DIR/lib" -L"$OUT2" \
  -Wl,-rpath,"$OUT2" -Wl,-rpath,"$TORCH_DIR/lib" -Wl,-rpath,"$NPU_DIR/lib" \
  -lgdn_mega_verify_kernel -ltorch -ltorch_python -ltorch_npu -lc10 \
  -o "$OUT2/gdn_verify_ext.so"
echo "[BUILD_GDN_VERIFY_V31] OK"
