#!/usr/bin/env bash
set -eo pipefail
export ASCEND_HOME_PATH="${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}"
source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || source /usr/local/Ascend/cann/set_env.sh 2>/dev/null || true
CANN=$(ls -d /usr/local/Ascend/cann-9.3*/aarch64-linux | head -n 1)
TORCH_INC=$(python3 -c 'import torch, os; print(os.path.join(os.path.dirname(torch.__file__), "include"))')
TORCH_LIB=$(python3 -c 'import torch, os; print(os.path.join(os.path.dirname(torch.__file__), "lib"))')
NPU_INC=$(python3 -c 'import torch_npu, os; print(os.path.join(os.path.dirname(torch_npu.__file__), "include"))')
NPU_LIB=$(python3 -c 'import torch_npu, os; print(os.path.join(os.path.dirname(torch_npu.__file__), "lib"))')
PY_INC=$(python3 -c 'import sysconfig; print(sysconfig.get_path("include"))')

SRC="$(cd "$(dirname "$0")" && pwd)"
OUT="${VLLM_ASCEND_W9_BUILD_DIR:-/workspace/build_w9}/mega_p_qsa"
mkdir -p "$OUT"

echo "=== [mega_p_qsa_v16] bisheng prep (dav-c220-vec) ==="
bisheng --cce-aicore-arch=dav-c220-vec -x cce -O3 -std=c++17 -shared -fPIC \
    -I"$CANN/include" -I"$CANN/tikcpp/tikcfw" -I"$CANN/tikcpp/tikcfw/impl" -I"$CANN/tikcpp/tikcfw/interface" \
    "$SRC/mega_p_qsa_v16_prep.cpp" -o "$OUT/libmega_p_qsa_v16_prep.so" \
    -L"$CANN/lib64" -lruntime -lascendcl

echo "=== [mega_p_qsa_v16] bisheng attn (dav-c220 MIX) ==="
bisheng --cce-aicore-arch=dav-c220 -x cce -O3 -std=c++17 -shared -fPIC \
    -I"$CANN/include" -I"$CANN/tikcpp/tikcfw" -I"$CANN/tikcpp/tikcfw/impl" -I"$CANN/tikcpp/tikcfw/interface" \
    "$SRC/mega_p_qsa_v16_attn.cpp" -o "$OUT/libmega_p_qsa_v16_attn.so" \
    -L"$CANN/lib64" -lruntime -lascendcl

echo "=== [mega_p_qsa_v16] g++ pybind ext ==="
g++ -O3 -std=c++17 -shared -fPIC -D_GLIBCXX_USE_CXX11_ABI=1 \
    -DTORCH_EXTENSION_NAME=mega_p_qsa_v16_ext \
    -I"$TORCH_INC" -I"$TORCH_INC/torch/csrc/api/include" \
    -I"$NPU_INC" -I"$PY_INC" -I"$CANN/include" \
    "$SRC/mega_p_qsa_v16_ops.cpp" -o "$OUT/mega_p_qsa_v16_ext.so" \
    -L"$OUT" -lmega_p_qsa_v16_prep -lmega_p_qsa_v16_attn \
    -L"$TORCH_LIB" -ltorch -ltorch_cpu -lc10 -ltorch_python \
    -L"$NPU_LIB" -ltorch_npu -L"$CANN/lib64" -lruntime -lascendcl \
    -Wl,-rpath,"$OUT" -Wl,-rpath,"$TORCH_LIB" -Wl,-rpath,"$NPU_LIB" -Wl,-rpath,"$CANN/lib64"

ls -lh "$OUT"
echo "[BUILD_MEGA_P_QSA_V16_OK]"
