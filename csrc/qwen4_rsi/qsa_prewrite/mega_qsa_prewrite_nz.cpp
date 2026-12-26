#include "kernel_operator.h"

namespace {
constexpr uint32_t Q_HEADS       = 16;
constexpr uint32_t KV_HEADS      = 2;
constexpr uint32_t HEAD_DIM      = 256;
constexpr uint32_t ROPE_DIM      = 64;
constexpr uint32_t HALF_ROPE     = 32;
constexpr uint32_t PAGE_SIZE     = 128;
constexpr uint32_t NUM_STRIPES   = 8;
constexpr uint32_t STRIPE_CH     = 32;
constexpr float    C8_SCALE_MIN  = 1.1920928955078125e-7f; // 2^-23
} // namespace

struct MegaQsaPreWriteParams {
    int32_t num_tokens;
    int32_t cache_rows;       // cos_sin_cache.shape[0]
    int32_t has_mrope;        // 0 = 1D positions [T], 1 = 3D positions [3, T]
    int32_t mrope_sec_h;      // 11
    int32_t mrope_sec_w;      // 10
    int32_t kv_layout_mode;   // 0 = HND [128, 256], 1 = 8-Stripe Fractal NZ [8, 128, 32]
    int32_t write_k_rot;      // 1 = also write rotated BF16 K to k_rot_out_gm
    int32_t emit_q_int8;      // 1 = also emit symmetric INT8 Q + q_scale*sm_scale
    int32_t q_gate_interleaved; // 1 = q_in is [T, 16, 2, 256] interleaved Q/Gate; also write gate_out_gm!
    int32_t q_in_tok_stride;  // in bf16 elements (normally 4096 or 9216)
    int32_t k_in_tok_stride;  // in bf16 elements (normally 512)
    int32_t v_in_tok_stride;  // in bf16 elements (normally 512)
    int32_t pos_axis_stride;  // in int64 elements (T when has_mrope)
    int64_t kv_page_stride;   // in int8 elements
    int64_t kv_head_stride;   // in int8 elements
    int64_t ks_page_stride;   // in fp32 elements
    int64_t ks_head_stride;   // in fp32 elements
    int64_t cache_capacity;   // num_pages * 128
    float   eps;              // 1e-6
    float   sm_scale;         // 1 / sqrt(256)
};

// Wave-5 Mega-QSA-PreWrite-NZ (48-AIV single kernel):
// Fuses in UB registers:
//   1. Q RMSNorm (weight + 1.0) + Interleaved MRoPE (rope_dim=64) -> q_out_bf16 (and optional q_int8/q_scale)
//   2. K RMSNorm (weight + 1.0) + Interleaved MRoPE (rope_dim=64) -> optional k_rot_out_bf16
//   3. Dynamic symmetric INT8 K quant + Static per-channel INT8 V quant
//      -> Direct scatter into key_cache, value_cache (mode=0 HND OR mode=1 8-Stripe Fractal NZ [8,128,32]) & key_scales!
extern "C" __global__ __aicore__ void mega_qsa_prewrite_nz_kernel(
    GM_ADDR q_in_gm,         // [T, 16, 256] bf16 (strided by q_in_tok_stride)
    GM_ADDR k_in_gm,         // [T, 2, 256]  bf16 (strided by k_in_tok_stride)
    GM_ADDR v_in_gm,         // [T, 2, 256]  bf16 (strided by v_in_tok_stride)
    GM_ADDR q_weight_gm,     // [256] bf16
    GM_ADDR k_weight_gm,     // [256] bf16
    GM_ADDR cos_sin_gm,      // [cache_rows, 64] bf16
    GM_ADDR positions_gm,    // [T] or [3, T] int64
    GM_ADDR slot_mapping_gm, // [T] int64
    GM_ADDR inv_v_scale_gm,  // [2, 256] fp32
    GM_ADDR q_out_gm,        // [T, 16, 256] bf16
    GM_ADDR k_rot_out_gm,    // [T, 2, 256]  bf16 (only written when write_k_rot == 1)
    GM_ADDR q_int8_out_gm,   // [T, 16, 256] int8 (only written when emit_q_int8 == 1)
    GM_ADDR q_scale_out_gm,  // [T, 16]      fp32 (only written when emit_q_int8 == 1)
    GM_ADDR key_cache_gm,    // [num_pages, 2, 128, 256] int8
    GM_ADDR value_cache_gm,  // [num_pages, 2, 128, 256] int8
    GM_ADDR key_scales_gm,   // [num_pages, 2, 128] fp32
    GM_ADDR gate_out_gm,     // [T, 4096] bf16 (only written when q_gate_interleaved == 1)
    MegaQsaPreWriteParams p)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    if (p.num_tokens <= 0) return;

    AscendC::TPipe pipe;
    // UB Budget (~102 KB << 192 KB, zero register spills!)
    // Process 1 token = 18 heads (16 Q + 2 K) + 2 V heads = 4608 + 512 elems cleanly vectorized!
    constexpr uint32_t QK_HEADS = Q_HEADS + KV_HEADS; // 18
    constexpr uint32_t QK_ELEMS = QK_HEADS * HEAD_DIM; // 4608
    constexpr uint32_t Q_ELEMS  = Q_HEADS * HEAD_DIM;  // 4096
    constexpr uint32_t KV_ELEMS = KV_HEADS * HEAD_DIM; // 512

    AscendC::TBuf<AscendC::TPosition::VECCALC> qkBf16Buf;   // 18 x 256 bf16 = 9 KB
    AscendC::TBuf<AscendC::TPosition::VECCALC> vBf16Buf;    // 2 x 256 bf16  = 1 KB
    AscendC::TBuf<AscendC::TPosition::VECCALC> qkF32Buf;    // 18 x 256 fp32 = 18 KB
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpF32Buf;   // 18 x 256 fp32 = 18 KB
    AscendC::TBuf<AscendC::TPosition::VECCALC> vF32Buf;     // 2 x 256 fp32  = 2 KB
    AscendC::TBuf<AscendC::TPosition::VECCALC> f16Buf;      // 18 x 256 fp16 = 9 KB
    AscendC::TBuf<AscendC::TPosition::VECCALC> i8Buf;       // 20 x 256 int8 = 5 KB ([Q(16), K(2), V(2)])
    AscendC::TBuf<AscendC::TPosition::VECCALC> wBuf;        // 2 x 256 fp32  = 2 KB ([qw+1, kw+1])
    AscendC::TBuf<AscendC::TPosition::VECCALC> invVsBuf;    // 2 x 256 fp32  = 2 KB
    AscendC::TBuf<AscendC::TPosition::VECCALC> csRawBuf;    // 3 x 64 bf16   = 384 B
    AscendC::TBuf<AscendC::TPosition::VECCALC> csF32Buf;    // 3 x 64 fp32 + merged 64 fp32 = 1 KB
    AscendC::TBuf<AscendC::TPosition::VECCALC> ropeTmpBuf;  // 4 x 18 x 32 fp32 = 9 KB (for exact BF16-rounded RoPE!)
    AscendC::TBuf<AscendC::TPosition::VECCALC> ropeBf16Buf; // 4 x 18 x 32 bf16 = 4.5 KB
    AscendC::TBuf<AscendC::TPosition::VECCALC> redBuf;      // 512 fp32 = 2 KB (rmsSum, brcb, scales)
    AscendC::TBuf<AscendC::TPosition::VECCALC> gateBf16Buf; // 16 x 256 bf16 = 8 KB (only used when q_gate_interleaved)

    pipe.InitBuffer(qkBf16Buf,   QK_ELEMS * 2);
    pipe.InitBuffer(vBf16Buf,    KV_ELEMS * 2);
    pipe.InitBuffer(qkF32Buf,    QK_ELEMS * 4);
    pipe.InitBuffer(tmpF32Buf,   QK_ELEMS * 4);
    pipe.InitBuffer(vF32Buf,     KV_ELEMS * 4);
    pipe.InitBuffer(f16Buf,      QK_ELEMS * 2);
    pipe.InitBuffer(i8Buf,       (QK_HEADS + KV_HEADS) * HEAD_DIM);
    pipe.InitBuffer(wBuf,        2 * HEAD_DIM * 4);
    pipe.InitBuffer(invVsBuf,    KV_ELEMS * 4);
    pipe.InitBuffer(csRawBuf,    3 * ROPE_DIM * 2);
    pipe.InitBuffer(csF32Buf,    4 * ROPE_DIM * 4);
    pipe.InitBuffer(ropeTmpBuf,  4 * QK_HEADS * HALF_ROPE * 4);
    pipe.InitBuffer(ropeBf16Buf, 4 * QK_HEADS * HALF_ROPE * 2);
    pipe.InitBuffer(redBuf,      512 * 4);
    pipe.InitBuffer(gateBf16Buf, Q_ELEMS * 2);

    auto qkBf16   = qkBf16Buf.Get<bfloat16_t>();
    auto gateBf16 = gateBf16Buf.Get<bfloat16_t>();
    auto vBf16    = vBf16Buf.Get<bfloat16_t>();
    auto qkF32    = qkF32Buf.Get<float>();
    auto tmpF32   = tmpF32Buf.Get<float>();
    auto vF32     = vF32Buf.Get<float>();
    auto f16Ub    = f16Buf.Get<half>();
    auto i8Ub     = i8Buf.Get<int8_t>();
    auto qI8Ub    = i8Ub[0];
    auto kI8Ub    = i8Ub[Q_ELEMS];
    auto vI8Ub    = i8Ub[QK_ELEMS];
    auto wF32     = wBuf.Get<float>();
    auto qwF32    = wF32[0];
    auto kwF32    = wF32[HEAD_DIM];
    auto invVsUb  = invVsBuf.Get<float>();
    auto csRaw    = csRawBuf.Get<bfloat16_t>();
    auto csF32    = csF32Buf.Get<float>();
    auto cosMerged = csF32[3 * ROPE_DIM];
    auto sinMerged = csF32[3 * ROPE_DIM + HALF_ROPE];
    auto ropeF32  = ropeTmpBuf.Get<float>();
    auto rFirst   = ropeF32[0 * QK_HEADS * HALF_ROPE];
    auto rSecond  = ropeF32[1 * QK_HEADS * HALF_ROPE];
    auto rProd0   = ropeF32[2 * QK_HEADS * HALF_ROPE];
    auto rProd1   = ropeF32[3 * QK_HEADS * HALF_ROPE];
    auto ropeBf16 = ropeBf16Buf.Get<bfloat16_t>();
    auto rB0      = ropeBf16[0 * QK_HEADS * HALF_ROPE];
    auto rB1      = ropeBf16[1 * QK_HEADS * HALF_ROPE];
    auto rOut0    = ropeBf16[2 * QK_HEADS * HALF_ROPE];
    auto rOut1    = ropeBf16[3 * QK_HEADS * HALF_ROPE];
    auto redAll   = redBuf.Get<float>();
    auto rmsSum   = redAll[0];    // [0..31]
    auto rmsBrcb  = redAll[32];   // [32..287] (32*8 = 256 floats)
    auto kScUb    = redAll[288];  // [288..303] (ks0 at 0, ks1 at 8 -> 32B aligned!)
    auto qScUb    = redAll[320];  // [320..335] (16 floats)

    AscendC::GlobalTensor<bfloat16_t> gQIn, gKIn, gVIn, gQW, gKW, gCosSin, gQOut, gKRotOut, gGateOut;
    AscendC::GlobalTensor<int64_t> gPos, gSlot;
    AscendC::GlobalTensor<float> gInvVs, gQScaleOut, gKeyScales;
    AscendC::GlobalTensor<int8_t> gQI8Out, gKCache, gVCache;

    gQIn.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(q_in_gm));
    gKIn.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(k_in_gm));
    gVIn.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(v_in_gm));
    gQW.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(q_weight_gm));
    gKW.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(k_weight_gm));
    gCosSin.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(cos_sin_gm));
    gPos.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(positions_gm));
    gSlot.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(slot_mapping_gm));
    gInvVs.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(inv_v_scale_gm));
    gQOut.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(q_out_gm));
    gKRotOut.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(k_rot_out_gm));
    gQI8Out.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(q_int8_out_gm));
    gQScaleOut.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(q_scale_out_gm));
    gKCache.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(key_cache_gm));
    gVCache.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(value_cache_gm));
    gKeyScales.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(key_scales_gm));
    gGateOut.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(gate_out_gm));

    // Preload weights (q_w + 1.0, k_w + 1.0) & inv_v_scale ONCE per core!
    AscendC::DataCopy(qkBf16[0],        gQW, HEAD_DIM);
    AscendC::DataCopy(qkBf16[HEAD_DIM], gKW, HEAD_DIM);
    AscendC::DataCopy(invVsUb,          gInvVs, KV_ELEMS);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::Cast(wF32, qkBf16, AscendC::RoundMode::CAST_NONE, 2 * HEAD_DIM);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(wF32, wF32, 1.0f, 2 * HEAD_DIM);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);

    AscendC::DataCopyParams nzWriteParams{NUM_STRIPES, 1, 0, 127};
    AscendC::DataCopyParams qGateSplitParams{Q_HEADS, 16, 16, 0}; // 16 heads x 512B (16 blks), skip 512B (16 blks) per head!
    AscendC::DataCopyExtParams ksWriteParams{1, 4, 0, 0, 0};

    // Unary/Binary repeat params for 256-dim rows (256 fp32 = 32 blocks, 256 bf16 = 16 blocks, 32 fp32 = 4 blocks)
    AscendC::BinaryRepeatParams fold256_128(1, 1, 1, 32, 32, 32);
    AscendC::BinaryRepeatParams brcb256(1, 1, 0, 32, 32, 1);
    AscendC::BinaryRepeatParams w256(1, 1, 1, 32, 32, 0);
    AscendC::UnaryRepeatParams  extr32_f32(1, 1, 4, 32);
    AscendC::BinaryRepeatParams mul32_f32(1, 1, 1, 4, 4, 0);
    AscendC::UnaryRepeatParams  ins32_bf16(1, 1, 16, 2);

    const int32_t coreIdx = static_cast<int32_t>(AscendC::GetBlockIdx());
    const int32_t coreNum = static_cast<int32_t>(AscendC::GetBlockNum());
    const int32_t max_pos = p.cache_rows - 1;

    for (int32_t t = coreIdx; t < p.num_tokens; t += coreNum) {
        // 1. DMA Load Q[t], K[t], V[t], and cos_sin[pos]
        int64_t pt = gPos.GetValue(t);
        if (pt < 0) pt = 0;
        if (pt > max_pos) pt = max_pos;
        int64_t ph = pt, pw = pt;
        if (p.has_mrope) {
            ph = gPos.GetValue(static_cast<int64_t>(p.pos_axis_stride) + t);
            pw = gPos.GetValue(static_cast<int64_t>(2) * p.pos_axis_stride + t);
            if (ph < 0) ph = 0; if (ph > max_pos) ph = max_pos;
            if (pw < 0) pw = 0; if (pw > max_pos) pw = max_pos;
        }
        int64_t slot = gSlot.GetValue(t);

        if (p.q_gate_interleaved) {
            int64_t qBase = static_cast<int64_t>(t) * p.q_in_tok_stride;
            AscendC::DataCopy(qkBf16[0], gQIn[qBase],            qGateSplitParams);
            AscendC::DataCopy(gateBf16,  gQIn[qBase + HEAD_DIM], qGateSplitParams);
        } else {
            AscendC::DataCopy(qkBf16[0], gQIn[static_cast<int64_t>(t) * p.q_in_tok_stride], Q_ELEMS);
        }
        AscendC::DataCopy(qkBf16[Q_ELEMS], gKIn[static_cast<int64_t>(t) * p.k_in_tok_stride], KV_ELEMS);
        AscendC::DataCopy(vBf16,           gVIn[static_cast<int64_t>(t) * p.v_in_tok_stride], KV_ELEMS);
        AscendC::DataCopy(csRaw[0],        gCosSin[pt * ROPE_DIM], ROPE_DIM);
        if (p.has_mrope && (ph != pt || pw != pt)) {
            AscendC::DataCopy(csRaw[ROPE_DIM],     gCosSin[ph * ROPE_DIM], ROPE_DIM);
            AscendC::DataCopy(csRaw[2 * ROPE_DIM], gCosSin[pw * ROPE_DIM], ROPE_DIM);
        }
        if (p.q_gate_interleaved) {
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID2);
            AscendC::DataCopy(gGateOut[static_cast<int64_t>(t) * Q_ELEMS], gateBf16, Q_ELEMS);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

        // 2. Cast Q+K (18x256) and V (2x256) and cos_sin -> FP32
        AscendC::Cast(qkF32, qkBf16, AscendC::RoundMode::CAST_NONE, QK_ELEMS);
        AscendC::Cast(vF32,  vBf16,  AscendC::RoundMode::CAST_NONE, KV_ELEMS);
        const bool need_mrope_merge = (p.has_mrope != 0) && (ph != pt || pw != pt);
        AscendC::Cast(csF32, csRaw, AscendC::RoundMode::CAST_NONE, need_mrope_merge ? (3 * ROPE_DIM) : ROPE_DIM);
        AscendC::PipeBarrier<PIPE_V>();

        if (!need_mrope_merge) {
            AscendC::Adds(cosMerged, csF32, 0.0f, ROPE_DIM);
        } else {
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            __ubuf__ float* pSrc = reinterpret_cast<__ubuf__ float*>(csF32.GetPhyAddr());
            __ubuf__ float* pCos = reinterpret_cast<__ubuf__ float*>(cosMerged.GetPhyAddr());
            __ubuf__ float* pSin = reinterpret_cast<__ubuf__ float*>(sinMerged.GetPhyAddr());
            const uint32_t limH = static_cast<uint32_t>(p.mrope_sec_h * 3);
            const uint32_t limW = static_cast<uint32_t>(p.mrope_sec_w * 3);
            for (uint32_t j = 0; j < HALF_ROPE; ++j) {
                uint32_t ax = 0;
                if ((j % 3u == 1u) && (j < limH)) ax = 1;
                else if ((j % 3u == 2u) && (j < limW)) ax = 2;
                pCos[j] = pSrc[ax * ROPE_DIM + j];
                pSin[j] = pSrc[ax * ROPE_DIM + HALF_ROPE + j];
            }
            AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        }

        // 3. Vectorized RMSNorm on ALL 18 heads (16 Q + 2 K) simultaneously!
        AscendC::Mul(tmpF32, qkF32, qkF32, QK_ELEMS);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(tmpF32[0],  tmpF32[0],  tmpF32[128], 64, static_cast<uint8_t>(QK_HEADS), fold256_128);
        AscendC::Add(tmpF32[64], tmpF32[64], tmpF32[192], 64, static_cast<uint8_t>(QK_HEADS), fold256_128);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(tmpF32[0],  tmpF32[0],  tmpF32[64],  64, static_cast<uint8_t>(QK_HEADS), fold256_128);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::WholeReduceSum<float>(rmsSum, tmpF32, 64, static_cast<uint8_t>(QK_HEADS), 1, 1, 32);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(rmsSum, rmsSum, 1.0f / static_cast<float>(HEAD_DIM), 24);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(rmsSum, rmsSum, p.eps, 24);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Sqrt(rmsSum, rmsSum, 24);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Reciprocal(tmpF32[0], rmsSum, 24);
        AscendC::PipeBarrier<PIPE_V>();
        // 1-step Newton-Raphson refinement for exact 24-bit IEEE FP32 rstd: y = y * (2 - x * y)
        AscendC::Mul(tmpF32[64], rmsSum, tmpF32[0], 24);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(tmpF32[64], tmpF32[64], -1.0f, 24);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(tmpF32[64], tmpF32[64], 2.0f, 24);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(rmsSum, tmpF32[0], tmpF32[64], 24);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Brcb(rmsBrcb, rmsSum, 3, AscendC::BrcbRepeatParams(1, 8)); // 3*8 = 24 >= 18
        AscendC::PipeBarrier<PIPE_V>();

        // qkF32 *= rstd (4x 64-elem stripes across all 18 heads)
        for (uint32_t s = 0; s < 4; ++s) {
            AscendC::Mul(qkF32[s * 64], qkF32[s * 64], rmsBrcb, 64, static_cast<uint8_t>(QK_HEADS), brcb256);
        }
        AscendC::PipeBarrier<PIPE_V>();
        // Apply (qw + 1.0) to Q heads 0..15 and (kw + 1.0) to K heads 16..17
        for (uint32_t s = 0; s < 4; ++s) {
            AscendC::Mul(qkF32[s * 64],           qkF32[s * 64],           qwF32[s * 64], 64, static_cast<uint8_t>(Q_HEADS),  w256);
            AscendC::Mul(qkF32[Q_ELEMS + s * 64], qkF32[Q_ELEMS + s * 64], kwF32[s * 64], 64, static_cast<uint8_t>(KV_HEADS), w256);
        }
        AscendC::PipeBarrier<PIPE_V>();

        // Match qsa_rmsnorm_mrope.py line 65: round normalized values to BF16 before RoPE!
        AscendC::Cast(qkBf16, qkF32, AscendC::RoundMode::CAST_RINT, QK_ELEMS);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(qkF32, qkBf16, AscendC::RoundMode::CAST_NONE, QK_ELEMS);
        AscendC::PipeBarrier<PIPE_V>();

        // 4. Exact BF16-rounded NeoX MRoPE on dims [0..63] for all 18 heads!
        // Extract first [18, 32] and second [18, 32]
        AscendC::Adds(rFirst,  qkF32[0],         0.0f, HALF_ROPE, static_cast<uint8_t>(QK_HEADS), extr32_f32);
        AscendC::Adds(rSecond, qkF32[HALF_ROPE], 0.0f, HALF_ROPE, static_cast<uint8_t>(QK_HEADS), extr32_f32);
        AscendC::PipeBarrier<PIPE_V>();

        // rotated_first = bf16(bf16(first * cos) - bf16(second * sin))
        AscendC::Mul(rProd0, rFirst,  cosMerged, HALF_ROPE, static_cast<uint8_t>(QK_HEADS), mul32_f32);
        AscendC::Mul(rProd1, rSecond, sinMerged, HALF_ROPE, static_cast<uint8_t>(QK_HEADS), mul32_f32);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(rB0, rProd0, AscendC::RoundMode::CAST_RINT, QK_HEADS * HALF_ROPE);
        AscendC::Cast(rB1, rProd1, AscendC::RoundMode::CAST_RINT, QK_HEADS * HALF_ROPE);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(rProd0, rB0, AscendC::RoundMode::CAST_NONE, QK_HEADS * HALF_ROPE);
        AscendC::Cast(rProd1, rB1, AscendC::RoundMode::CAST_NONE, QK_HEADS * HALF_ROPE);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Sub(rProd0, rProd0, rProd1, QK_HEADS * HALF_ROPE);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(rOut0, rProd0, AscendC::RoundMode::CAST_RINT, QK_HEADS * HALF_ROPE);

        // rotated_second = bf16(bf16(second * cos) + bf16(first * sin))
        AscendC::Mul(rProd0, rSecond, cosMerged, HALF_ROPE, static_cast<uint8_t>(QK_HEADS), mul32_f32);
        AscendC::Mul(rProd1, rFirst,  sinMerged, HALF_ROPE, static_cast<uint8_t>(QK_HEADS), mul32_f32);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(rB0, rProd0, AscendC::RoundMode::CAST_RINT, QK_HEADS * HALF_ROPE);
        AscendC::Cast(rB1, rProd1, AscendC::RoundMode::CAST_RINT, QK_HEADS * HALF_ROPE);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(rProd0, rB0, AscendC::RoundMode::CAST_NONE, QK_HEADS * HALF_ROPE);
        AscendC::Cast(rProd1, rB1, AscendC::RoundMode::CAST_NONE, QK_HEADS * HALF_ROPE);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(rProd0, rProd0, rProd1, QK_HEADS * HALF_ROPE);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(rOut1, rProd0, AscendC::RoundMode::CAST_RINT, QK_HEADS * HALF_ROPE);
        AscendC::PipeBarrier<PIPE_V>();

        // Splice rotated [0..31] and [32..63] into qkBf16 [18, 256] using uint16 copy!
        AscendC::Copy(qkBf16.ReinterpretCast<uint16_t>()[0],         rOut0.ReinterpretCast<uint16_t>(), HALF_ROPE, static_cast<uint8_t>(QK_HEADS), AscendC::CopyRepeatParams(1, 1, 16, 2));
        AscendC::Copy(qkBf16.ReinterpretCast<uint16_t>()[HALF_ROPE], rOut1.ReinterpretCast<uint16_t>(), HALF_ROPE, static_cast<uint8_t>(QK_HEADS), AscendC::CopyRepeatParams(1, 1, 16, 2));
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);

        // Write rotated BF16 Q out (and optional K_rot out) immediately while we quantize K & V!
        AscendC::DataCopy(gQOut[static_cast<int64_t>(t) * Q_ELEMS], qkBf16[0], Q_ELEMS);
        if (p.write_k_rot) {
            AscendC::DataCopy(gKRotOut[static_cast<int64_t>(t) * KV_ELEMS], qkBf16[Q_ELEMS], KV_ELEMS);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);

        // 5. Quantize rotated K (and optionally Q!) to symmetric INT8 + static per-channel INT8 V!
        const bool valid_slot = (slot >= 0) && (slot < p.cache_capacity);
        if (valid_slot || p.emit_q_int8) {
            // Re-cast rotated qkBf16 to qkF32 (only K [Q_ELEMS..QK_ELEMS] if !emit_q_int8!)
            if (p.emit_q_int8) {
                AscendC::Cast(qkF32, qkBf16, AscendC::RoundMode::CAST_NONE, QK_ELEMS);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Abs(tmpF32, qkF32, QK_ELEMS);
                AscendC::PipeBarrier<PIPE_V>();
                // Vectorized per-head ReduceMax across 256 dims for ALL 18 heads!
                AscendC::Max(tmpF32[0],  tmpF32[0],  tmpF32[128], 64, static_cast<uint8_t>(QK_HEADS), fold256_128);
                AscendC::Max(tmpF32[64], tmpF32[64], tmpF32[192], 64, static_cast<uint8_t>(QK_HEADS), fold256_128);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Max(tmpF32[0],  tmpF32[0],  tmpF32[64],  64, static_cast<uint8_t>(QK_HEADS), fold256_128);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::WholeReduceMax<float>(rmsSum, tmpF32, 64, static_cast<uint8_t>(QK_HEADS), 1, 1, 32, AscendC::ReduceOrder::ORDER_ONLY_VALUE);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Muls(rmsSum, rmsSum, 1.0f / 127.0f, 24);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Maxs(rmsSum, rmsSum, C8_SCALE_MIN, 24);
                AscendC::PipeBarrier<PIPE_V>();
                // Save q_scale * sm_scale -> qScUb[0..15] and k_scale -> kScUb[0], kScUb[8]
                AscendC::Muls(qScUb, rmsSum, p.sm_scale, Q_HEADS);
                AscendC::Reciprocal(tmpF32[0], rmsSum, 24);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
                AscendC::PipeBarrier<PIPE_V>();
                // 1-step Newton-Raphson refinement for exact 24-bit FP32 1/scale
                AscendC::Mul(tmpF32[64], rmsSum, tmpF32[0], 24);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Muls(tmpF32[64], tmpF32[64], -1.0f, 24);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Adds(tmpF32[64], tmpF32[64], 2.0f, 24);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(tmpF32[0], tmpF32[0], tmpF32[64], 24);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Brcb(rmsBrcb, tmpF32[0], 3, AscendC::BrcbRepeatParams(1, 8));
                AscendC::PipeBarrier<PIPE_V>();
                for (uint32_t s = 0; s < 4; ++s) {
                    AscendC::Mul(qkF32[s * 64], qkF32[s * 64], rmsBrcb, 64, static_cast<uint8_t>(QK_HEADS), brcb256);
                }
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mins(qkF32, qkF32,  127.0f, QK_ELEMS);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Maxs(qkF32, qkF32, -127.0f, QK_ELEMS);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(f16Ub, qkF32, AscendC::RoundMode::CAST_RINT, QK_ELEMS);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(qI8Ub, f16Ub, AscendC::RoundMode::CAST_RINT, QK_ELEMS);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
                kScUb.SetValue(0, rmsSum.GetValue(Q_HEADS + 0));
                kScUb.SetValue(8, rmsSum.GetValue(Q_HEADS + 1));
            } else {
                // Only K [2, 256]
                AscendC::Cast(qkF32[Q_ELEMS], qkBf16[Q_ELEMS], AscendC::RoundMode::CAST_NONE, KV_ELEMS);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Abs(tmpF32[0], qkF32[Q_ELEMS], KV_ELEMS);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::ReduceMax(rmsSum[0], tmpF32[0],        tmpF32[0],        HEAD_DIM, false);
                AscendC::ReduceMax(rmsSum[1], tmpF32[HEAD_DIM], tmpF32[HEAD_DIM], HEAD_DIM, false);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
                float ks0 = rmsSum.GetValue(0) * (1.0f / 127.0f);
                float ks1 = rmsSum.GetValue(1) * (1.0f / 127.0f);
                if (ks0 < C8_SCALE_MIN) ks0 = C8_SCALE_MIN;
                if (ks1 < C8_SCALE_MIN) ks1 = C8_SCALE_MIN;
                kScUb.SetValue(0, ks0);
                kScUb.SetValue(8, ks1);
                AscendC::Muls(qkF32[Q_ELEMS + 0],        qkF32[Q_ELEMS + 0],        1.0f / ks0, HEAD_DIM);
                AscendC::Muls(qkF32[Q_ELEMS + HEAD_DIM], qkF32[Q_ELEMS + HEAD_DIM], 1.0f / ks1, HEAD_DIM);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mins(qkF32[Q_ELEMS], qkF32[Q_ELEMS],  127.0f, KV_ELEMS);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Maxs(qkF32[Q_ELEMS], qkF32[Q_ELEMS], -127.0f, KV_ELEMS);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(f16Ub[0], qkF32[Q_ELEMS], AscendC::RoundMode::CAST_RINT, KV_ELEMS);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(kI8Ub, f16Ub[0], AscendC::RoundMode::CAST_RINT, KV_ELEMS);
            }

            if (valid_slot) {
                AscendC::Mul(vF32, vF32, invVsUb, KV_ELEMS);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mins(vF32, vF32,  127.0f, KV_ELEMS);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Maxs(vF32, vF32, -128.0f, KV_ELEMS);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(f16Ub[0], vF32, AscendC::RoundMode::CAST_RINT, KV_ELEMS);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(vI8Ub, f16Ub[0], AscendC::RoundMode::CAST_RINT, KV_ELEMS);
            }

            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);

            if (p.emit_q_int8 == 1) {
                AscendC::DataCopy(gQI8Out[static_cast<int64_t>(t) * Q_ELEMS],  qI8Ub, Q_ELEMS);
                AscendC::DataCopy(gQScaleOut[static_cast<int64_t>(t) * Q_HEADS], qScUb, Q_HEADS);
            } else if (p.emit_q_int8 == 2) {
                // [KV_HEADS=2, T, Q_PER_KV=8, HEAD_DIM=256] zero-copy contiguous layout for P-QSA!
                constexpr uint32_t HALF_Q_ELEMS = 8 * HEAD_DIM; // 2048
                const int64_t kvStrideQ  = static_cast<int64_t>(p.num_tokens) * HALF_Q_ELEMS;
                const int64_t kvStrideQs = static_cast<int64_t>(p.num_tokens) * 8;
                AscendC::DataCopy(gQI8Out[static_cast<int64_t>(t) * HALF_Q_ELEMS],              qI8Ub[0],            HALF_Q_ELEMS);
                AscendC::DataCopy(gQI8Out[kvStrideQ + static_cast<int64_t>(t) * HALF_Q_ELEMS],  qI8Ub[HALF_Q_ELEMS], HALF_Q_ELEMS);
                AscendC::DataCopy(gQScaleOut[static_cast<int64_t>(t) * 8],                      qScUb[0],            8);
                AscendC::DataCopy(gQScaleOut[kvStrideQs + static_cast<int64_t>(t) * 8],         qScUb[8],            8);
            }
            if (valid_slot) {
                int64_t page_id     = slot / static_cast<int64_t>(PAGE_SIZE);
                int64_t tok_in_page = slot % static_cast<int64_t>(PAGE_SIZE);
                for (int32_t h = 0; h < static_cast<int32_t>(KV_HEADS); ++h) {
                    if (p.kv_layout_mode == 0) {
                        int64_t kvDst = page_id * p.kv_page_stride +
                                        static_cast<int64_t>(h) * p.kv_head_stride +
                                        tok_in_page * HEAD_DIM;
                        AscendC::DataCopy(gKCache[kvDst], kI8Ub[h * HEAD_DIM], HEAD_DIM);
                        AscendC::DataCopy(gVCache[kvDst], vI8Ub[h * HEAD_DIM], HEAD_DIM);
                    } else {
                        int64_t kvDst = page_id * p.kv_page_stride +
                                        static_cast<int64_t>(h) * p.kv_head_stride +
                                        tok_in_page * STRIPE_CH;
                        AscendC::DataCopy(gKCache[kvDst], kI8Ub[h * HEAD_DIM], nzWriteParams);
                        AscendC::DataCopy(gVCache[kvDst], vI8Ub[h * HEAD_DIM], nzWriteParams);
                    }
                    int64_t ksDst = page_id * p.ks_page_stride +
                                    static_cast<int64_t>(h) * p.ks_head_stride +
                                    tok_in_page;
                    AscendC::DataCopyPad(gKeyScales[ksDst], kScUb[h * 8], ksWriteParams);
                }
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
        }
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        if (p.q_gate_interleaved) {
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID2);
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
#endif
}

void launch_mega_qsa_prewrite_nz(
    uint32_t blockDim, void* stream,
    void* q_in, void* k_in, void* v_in,
    void* q_weight, void* k_weight, void* cos_sin,
    void* positions, void* slot_mapping, void* inv_v_scale,
    void* q_out, void* k_rot_out, void* q_int8_out, void* q_scale_out,
    void* key_cache, void* value_cache, void* key_scales, void* gate_out,
    MegaQsaPreWriteParams p)
{
    mega_qsa_prewrite_nz_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(q_in),
        reinterpret_cast<uint8_t*>(k_in),
        reinterpret_cast<uint8_t*>(v_in),
        reinterpret_cast<uint8_t*>(q_weight),
        reinterpret_cast<uint8_t*>(k_weight),
        reinterpret_cast<uint8_t*>(cos_sin),
        reinterpret_cast<uint8_t*>(positions),
        reinterpret_cast<uint8_t*>(slot_mapping),
        reinterpret_cast<uint8_t*>(inv_v_scale),
        reinterpret_cast<uint8_t*>(q_out),
        reinterpret_cast<uint8_t*>(k_rot_out),
        reinterpret_cast<uint8_t*>(q_int8_out),
        reinterpret_cast<uint8_t*>(q_scale_out),
        reinterpret_cast<uint8_t*>(key_cache),
        reinterpret_cast<uint8_t*>(value_cache),
        reinterpret_cast<uint8_t*>(key_scales),
        reinterpret_cast<uint8_t*>(gate_out),
        p);
}
