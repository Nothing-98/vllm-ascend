#!/usr/bin/env bash
set -eo pipefail
source /usr/local/Ascend/cann/set_env.sh 2>/dev/null || source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || true
CANN=$(ls -d /usr/local/Ascend/cann-9.3*/aarch64-linux | head -n 1)
echo "[BUILD_V13] CANN=${CANN}"

SRC="$(cd "$(dirname "$0")" && pwd)"
OUT=/workspace/build_r369/qsa_v13
mkdir -p "$OUT"

COMMON_FLAGS="--cce-aicore-arch=dav-c220 -x cce -O3 -std=c++17 -shared -fPIC \
  -I$CANN/include \
  -I$CANN/include/ascendc/basic_api \
  -I$CANN/include/ascendc/basic_api/interface \
  -I$CANN/include/ascendc/basic_api/impl \
  -I$CANN/include/ascendc/highlevel_api \
  -I$CANN/tikcpp/tikcfw \
  -I$CANN/tikcpp/tikcfw/interface \
  -I$CANN/tikcpp/tikcfw/impl \
  -L$CANN/lib64 -lruntime -lascendcl"

bisheng $COMMON_FLAGS "$SRC/qsa_mega_prep_v13.cpp" -o "$OUT/libqsa_prep_v13.so" &
P1=$!
bisheng $COMMON_FLAGS "$SRC/qsa_mega_attn_v13.cpp" -o "$OUT/libqsa_attn_v13.so" &
P2=$!
bisheng $COMMON_FLAGS "$SRC/store_qsa_c8_kv_rows_nz.cpp" -o "$OUT/libqsa_kvwrite_v13.so" &
P3=$!
wait $P1 $P2 $P3

PYINC=$(python3 -c 'import sysconfig; print(sysconfig.get_path("include"))')
TORCH_DIR=$(python3 -c 'import torch, os; print(os.path.dirname(torch.__file__))')
NPU_DIR=$(python3 -c 'import torch_npu, os; print(os.path.dirname(torch_npu.__file__))')

g++ -O3 -std=c++17 -shared -fPIC -D_GLIBCXX_USE_CXX11_ABI=1 \
  -DTORCH_EXTENSION_NAME=qsa_v13_ext \
  -I"$PYINC" -I"$TORCH_DIR/include" -I"$TORCH_DIR/include/torch/csrc/api/include" \
  -I"$NPU_DIR/include" -I"$CANN/include" \
  "$SRC/qsa_v13_ops.cpp" \
  -L"$TORCH_DIR/lib" -L"$NPU_DIR/lib" -L"$OUT" \
  -Wl,-rpath,"$OUT" -Wl,-rpath,"$TORCH_DIR/lib" -Wl,-rpath,"$NPU_DIR/lib" \
  -lqsa_prep_v13 -lqsa_attn_v13 -lqsa_kvwrite_v13 -ltorch -ltorch_python -ltorch_npu -lc10 \
  -o "$OUT/qsa_v13_ext.so"

ls -lh "$OUT/"
echo "[BUILD_V13] ALL_OK"
