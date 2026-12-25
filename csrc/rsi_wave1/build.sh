#!/usr/bin/env bash
# Build the archived A3 kernels inside an r369 environment with CANN loaded.
set -eo pipefail
cd "$(dirname "$0")"
CANN=${ASCEND_HOME_PATH:?source CANN set_env.sh first}
ROOT=${VLLM_ASCEND_MEGA_BUILD_DIR:-/workspace/build_r369}
[[ $ROOT == /* ]] || { echo "Use an absolute build directory" >&2; exit 2; }
PYINC=$(python3 -c 'import sysconfig; print(sysconfig.get_path("include"))')
TORCH=$(python3 -c 'import torch,os; print(os.path.dirname(torch.__file__))')
NPU=$(python3 -c 'import torch_npu,os; print(os.path.dirname(torch_npu.__file__))')
kernel() {
    local arch=$1 src=$2 name=$3
    shift 3
    mkdir -p "$B"
    bisheng --cce-aicore-arch="$arch" -x cce -O3 -std=c++17 -shared -fPIC \
        -I"$CANN/include" -I"$CANN/include/ascendc/basic_api" \
        -I"$CANN/include/ascendc/basic_api/interface" -I"$CANN/include/ascendc/basic_api/impl" \
        -I"$CANN/include/ascendc/highlevel_api" -I"$CANN/tikcpp/tikcfw" \
        -I"$CANN/tikcpp/tikcfw/interface" -I"$CANN/tikcpp/tikcfw/impl" \
        -L"$CANN/lib64" -lruntime -lascendcl "$@" "$src.cpp" -o "$B/lib$name.so"
}
bind_ext() {
    local mod=$1 src=$2
    shift 2
    g++ -O3 -std=c++17 -shared -fPIC -D_GLIBCXX_USE_CXX11_ABI=1 \
        -DTORCH_EXTENSION_NAME="$mod" -I"$PYINC" -I"$TORCH/include" \
        -I"$TORCH/include/torch/csrc/api/include" -I"$NPU/include" -I"$CANN/include" \
        "$src.cpp" -L"$TORCH/lib" -L"$NPU/lib" -L"$B" \
        -Wl,-rpath,"$B" -Wl,-rpath,"$TORCH/lib" -Wl,-rpath,"$NPU/lib" \
        "$@" -ltorch -ltorch_python -ltorch_npu -lc10 -o "$B/$mod.so"
}
B="$ROOT/gdn_verify"
kernel dav-c220 gdn_mega_verify gdn_verify
bind_ext gdn_verify_ext gdn_mega_verify_bind -lgdn_verify
B="$ROOT/gdn_commit"
kernel dav-c220-vec gdn_mega_commit gdn_commit
bind_ext gdn_commit_ext gdn_mega_commit_bind -lgdn_commit
B="$ROOT/gdn_v5"
kernel dav-c220 gdn_mega_chunk_wy_v5 gdn_v5
bind_ext gdn_v5_ext gdn_mega_bind_v5 -lgdn_v5
B="$ROOT/qsa_v12"
kernel dav-c220-vec qsa_mega_prep_v12 qsa_prep
kernel dav-c220 qsa_mega_attn_v9 qsa_attn -DENABLE_L1_DBUF=1 -DENABLE_FAST_MASK=1
kernel dav-c220 store_qsa_c8_kv_rows_nz qsa_kvwrite
bind_ext qsa_c8_union_ext qsa_mega_bind_v1 -lqsa_prep -lqsa_attn -lqsa_kvwrite
B="$ROOT/qli_prep"
kernel dav-c220-vec qsa_qli_prep_mega qli_prep
bind_ext qli_prep_ext qsa_qli_prep_bind -lqli_prep
