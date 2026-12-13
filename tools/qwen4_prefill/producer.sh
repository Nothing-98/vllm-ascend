#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run only the isolated producer. Never install these operators system-wide.
set -euo pipefail
: "${ASCEND_HOME_PATH:?source the P253 environment}"
a=$(realpath "${1:?prepared Ascend tree}")
b=$(realpath "${2:?private build directory}")
shift 2
(( $# > 0 )) || exit 2
builtin_root="$ASCEND_HOME_PATH/opp/built-in/op_impl/ai_core/tbe/kernel/ascend910_93/ops_transformer"
vendor="$a/vllm_ascend/_cann_ops_custom/vendors/custom_transformer"
up=GroupedMatmulSwigluQuantV2_fa3d6d3de6e1f32e170e39d2ddd3a20e
down=GroupedMatmul_a0be48d01b162435398ed52e1b6182d4
export R6_UP_SRC="$b/opp/$up" R6_DOWN_SRC="$b/opp/$down"
if [[ ${QWEN4_MOE_EXPERT_MAJOR:-0} == 1 ]]; then
    export R6_DOWN_SRC="$b/opp/expert_major/$down"
    (
        cd "$b/opp/expert_major"
        sha256sum -c - <<EOF
8713922ffec684945046cb37e62ee1a8afd19ce7a1f19d1f4e627b407ce3af8d  $down.o
f640a5e91f410e3ed8a13c9a1a4edc63429f5b04464d0ca049ee667a558dec48  $down.json
EOF
    )
fi
export R6_UP_MOUNT="$vendor/op_impl/ai_core/tbe/kernel/ascend910_93/grouped_matmul_swiglu_quant_v2/$up"
export R6_DOWN_MOUNT="$builtin_root/grouped_matmul/$down"
export QWEN4_R6_TILE_DESC_DIR="$b"
export QWEN4_R4_CONV_SO="$b/exact.so" QWEN4_R4_GDN_KV=1 QWEN4_WP7_GATE_HC=1
export QWEN4_R4_C8_POOL_LIB="$b/r4compress/lib/libqsa_pool.so"
export QWEN4_R4_ROUTE=1 QWEN4_WP3_QLI=default
export QWEN4_MTP_CACHE_ONLY=1 QWEN4_WP4_TILE_PACK=1 QWEN4_WP4_LINEAR_ROPE=1
export QWEN4_WP5_CONV=1 QWEN4_WP7_PLE2D=1 QWEN4_WP7_PREFETCH=1 QWEN4_C8_SHARE=1
export QWEN4_R6_GDN_PERSISTENT_NORM="$b/v9/lib/libr6fla.so"
export QWEN4_R4_TEXTGR=1 QWEN4_R6_TEXTGR_FUSED_COMBINE=1 QWEN4_R6_FAST_STEP_META=1
export QWEN4_R6_COMPRESS_SO="$b/compress/lib/libqsa_pool.so"
export QWEN4_R6_GATE=1 QWEN4_R6_QSA_KV=1 QWEN4_R6_MOE_STREAM_SHIFT="${QWEN4_R6_MOE_STREAM_SHIFT:-1}"
export QWEN4_R6_UNPERMUTE_SO="$b/w2048.so" QWEN4_R6_UNPERMUTE_HC_SO="$b/f2048.so"
export QWEN4_R6_SHORT_CHUNK=0 QWEN4_R6_EXACT_FP32_TOPK=0 VLLM_PP_LAYER_PARTITION=20,20
export VLLM_KV_CACHE_LAYOUT=BLHNC
export PYTHONPATH="$a:$b${PYTHONPATH:+:$PYTHONPATH}"
export ASCEND_CUSTOM_OPP_PATH="$b/qli:$vendor${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
export LD_LIBRARY_PATH="$b/qli/op_api/lib:$vendor/op_api/lib:$a/vllm_ascend${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
for f in "$b"/{route4,r6safe,w2048,f2048,exact}.so "$b/qli/op_api/lib/libcust_opapi.so" \
    "$QWEN4_R4_C8_POOL_LIB" "$QWEN4_R6_GDN_PERSISTENT_NORM" "$QWEN4_R6_COMPRESS_SO"; do
    [[ -s "$f" ]] || { echo "Missing $f" >&2; exit 1; }
done
# Optional direct-input TextGR requires the matching private kernel pair.
if [[ ${QWEN4_HC_DIRECT_ABI:-0} == 1 ]]; then
    export QWEN4_HC_HEADER_LIBRARY="$b/hc_residual_header.so"
    test -s "$QWEN4_HC_HEADER_LIBRARY"
    obj="$b/opp/TextGatedResidual_ff641c55446781e709503cdf235f26be.o"
    expected=a229d47b04899c7bb04a8509d1bf2c8b34bd2c78cee75ead32040ae2873665b8
    [[ $(sha256sum "$obj" | cut -d' ' -f1) == "$expected" ]] || {
        echo "Incompatible TextGR binary for direct residual inputs" >&2
        exit 1
    }
fi
export PERF_BUILTIN="$builtin_root" PERF_OPP="$b/opp"
exec unshare -m --propagation private bash -eu -c '
    bind_pair() {
        for ext in o json; do
            test -s "$1.$ext"
            test -f "$2.$ext"
            mount --bind "$1.$ext" "$2.$ext"
            test "$1.$ext" -ef "$2.$ext"
        done
    }
    bind_pair "$R6_UP_SRC" "$R6_UP_MOUNT"
    bind_pair "$R6_DOWN_SRC" "$R6_DOWN_MOUNT"
    gb=GenericBlockSparseAttention_cccc6712e5c103d68691cd5c5348953b
    hc=TextGatedResidual_ff641c55446781e709503cdf235f26be
    bind_pair "$PERF_OPP/$gb" "$PERF_BUILTIN/generic_block_sparse_attention/$gb"
    bind_pair "$PERF_OPP/$hc" "$PERF_BUILTIN/text_gated_residual/$hc"
    exec "$@"
' _ "$@"
