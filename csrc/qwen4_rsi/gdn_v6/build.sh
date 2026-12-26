#!/usr/bin/env bash
set -eo pipefail
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh --cxx_abi=1

SRC_DIR="$(cd "$(dirname "$0")" && pwd)"
OUT_DIR=/workspace/build_w4/gdn_v6
mkdir -p "$OUT_DIR"

ASCEND_HOME=/usr/local/Ascend/ascend-toolkit/latest
PY_INC=$(python3 -c 'import sysconfig; print(sysconfig.get_paths()["include"])')
SITE=$(python3 -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
TORCH_INC="$SITE/torch/include"
TORCH_API_INC="$SITE/torch/include/torch/csrc/api/include"
TORCH_NPU_INC="$SITE/torch_npu/include"
TORCH_LIB="$SITE/torch/lib"
TORCH_NPU_LIB="$SITE/torch_npu/lib"

echo "=== Compiling gdn_mega_prefill_v6.cpp (MIX_AIC_1_2, dav-c220) ==="
bisheng --npu-arch=dav-c220 -x asc -O3 -std=c++17 -fPIC -shared \
  -I"$ASCEND_HOME/include" \
  -I"$ASCEND_HOME/aarch64-linux/ascendc/include/basic_api/impl" \
  -I"$ASCEND_HOME/aarch64-linux/ascendc/include/basic_api/interface" \
  -I"$ASCEND_HOME/aarch64-linux/ascendc/include/highlevel_api" \
  -L"$ASCEND_HOME/lib64" -lruntime -lascendcl \
  "$SRC_DIR/gdn_mega_prefill_v6.cpp" \
  -o "$OUT_DIR/libgdn_mega_prefill_v6.so"

echo "=== Compiling gdn_mega_prefill_v6_ops.cpp ==="
g++ -O3 -std=c++17 -fPIC -shared -D_GLIBCXX_USE_CXX11_ABI=1 \
  -I"$PY_INC" -I"$TORCH_INC" -I"$TORCH_API_INC" -I"$TORCH_NPU_INC" \
  -I"$ASCEND_HOME/include" \
  "$SRC_DIR/gdn_mega_prefill_v6_ops.cpp" \
  -L"$OUT_DIR" -lgdn_mega_prefill_v6 \
  -L"$TORCH_LIB" -ltorch -ltorch_cpu -ltorch_python -lc10 \
  -L"$TORCH_NPU_LIB" -ltorch_npu \
  -L"$ASCEND_HOME/lib64" -lruntime -lascendcl \
  -Wl,-rpath,"$OUT_DIR:$TORCH_LIB:$TORCH_NPU_LIB:$ASCEND_HOME/lib64" \
  -o "$OUT_DIR/gdn_mega_prefill_v6_ext.so"

ls -lh "$OUT_DIR"
echo "BUILD_GDN_V6_OK"
