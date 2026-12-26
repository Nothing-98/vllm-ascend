#!/usr/bin/env bash
set -eo pipefail
source /usr/local/Ascend/cann/set_env.sh 2>/dev/null || source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || true
CANN=$(ls -d /usr/local/Ascend/cann-9.3*/aarch64-linux | head -n 1)
SRC_DIR="$(cd "$(dirname "$0")" && pwd)"
OUT_DIR=/workspace/build_w5/gdn_v62
mkdir -p "$OUT_DIR"

PYINC=$(python3 -c 'import sysconfig; print(sysconfig.get_path("include"))')
TORCH_DIR=$(python3 -c 'import torch, os; print(os.path.dirname(torch.__file__))')
NPU_DIR=$(python3 -c 'import torch_npu, os; print(os.path.dirname(torch_npu.__file__))')

echo "=== [gdn_v62] bisheng (dav-c220) CANN=$CANN ==="
bisheng --cce-aicore-arch=dav-c220 -x cce -O3 -std=c++17 -shared -fPIC \
  -I"$CANN/include" \
  -I"$CANN/include/ascendc/basic_api" \
  -I"$CANN/include/ascendc/basic_api/interface" \
  -I"$CANN/include/ascendc/basic_api/impl" \
  -I"$CANN/include/ascendc/highlevel_api" \
  -I"$CANN/tikcpp/tikcfw" \
  -I"$CANN/tikcpp/tikcfw/interface" \
  -I"$CANN/tikcpp/tikcfw/impl" \
  -L"$CANN/lib64" -lruntime -lascendcl \
  "$SRC_DIR/gdn_mega_prefill_v62.cpp" \
  -o "$OUT_DIR/libgdn_mega_prefill_v62.so"

echo "=== [gdn_v62] g++ (gdn_mega_prefill_v62_ext) ==="
g++ -O3 -std=c++17 -shared -fPIC -D_GLIBCXX_USE_CXX11_ABI=1 \
  -DTORCH_EXTENSION_NAME=gdn_mega_prefill_v62_ext \
  -I"$PYINC" -I"$TORCH_DIR/include" -I"$TORCH_DIR/include/torch/csrc/api/include" \
  -I"$NPU_DIR/include" -I"$CANN/include" \
  "$SRC_DIR/gdn_mega_prefill_v62_ops.cpp" \
  -L"$TORCH_DIR/lib" -L"$NPU_DIR/lib" -L"$OUT_DIR" \
  -Wl,-rpath,'$ORIGIN' -Wl,-rpath,"$TORCH_DIR/lib" -Wl,-rpath,"$NPU_DIR/lib" \
  -lgdn_mega_prefill_v62 -ltorch -ltorch_python -ltorch_npu -lc10 \
  -o "$OUT_DIR/gdn_mega_prefill_v62_ext.so"

ls -lh "$OUT_DIR"
echo "BUILD_GDN_V62_OK"
