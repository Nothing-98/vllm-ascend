#include "kernel_operator.h"

namespace {
constexpr uint32_t HEAD_DIM = 256;
constexpr uint32_t KV_HEADS = 2;
constexpr uint32_t PAGE_SIZE = 128;
constexpr uint32_t NUM_STRIPES = 8;    // 256 / 32 = 8 stripes
constexpr uint32_t STRIPE_CH = 32;     // 32 int8 = 32B cacheline unit
constexpr uint32_t STRIPE_STRIDE = PAGE_SIZE * STRIPE_CH; // 128 * 32 = 4096 B
constexpr float K_SCALE_EPS = 1.1920928955078125e-7f;
} // namespace

struct KvWriteNzParams {
    int32_t num_tokens;
    int32_t kv_layout_mode; // 0 = HND [128, 256], 1 = 8-stripe NZ [8, 128, 32]
    int64_t kv_page_stride; // in int8 elements (e.g. 135168)
    int64_t kv_head_stride; // in int8 elements (32768)
    int64_t ks_page_stride; // in fp32 elements (e.g. 33792)
    int64_t ks_head_stride; // in fp32 elements (128)
};

// In-place 8-stripe Fractal NZ INT8_C8 KV writer (100% Mooncake-compatible):
// For each token t with slot = slot_mapping[t] >= 0:
//   page_id = slot / 128, tok_in_page = slot % 128
//   Writes K_int8[s, tok_in_page, 0..31] (s=0..7) into key_cache[page_id, h_kv, s*4096 + tok_in_page*32]
//   Writes V_int8[s, tok_in_page, 0..31] (s=0..7) into value_cache[page_id, h_kv, s*4096 + tok_in_page*32]
//   Writes k_scale[tok_in_page] (fp32) into key_scales[page_id, h_kv, tok_in_page]
// Notice: Writing 8 x 32B stripes with dstStride = (4096 - 32)/32 = 127 is ONE SINGLE AscendC::DataCopy!!
extern "C" __global__ __aicore__ void store_qsa_c8_kv_rows_nz_kernel(
    GM_ADDR key_bf16_gm,     // [T, 2, 256] bfloat16
    GM_ADDR value_bf16_gm,   // [T, 2, 256] bfloat16
    GM_ADDR slot_mapping_gm, // [T] int64
    GM_ADDR inv_v_scale_gm,  // [2, 256] fp32 (precomputed 1.0 / v_scale)
    GM_ADDR key_cache_gm,    // [num_pages, 2, 128, 256] int8 (in-place 8-stripe NZ!)
    GM_ADDR value_cache_gm,  // [num_pages, 2, 128, 256] int8 (in-place 8-stripe NZ!)
    GM_ADDR key_scales_gm,   // [num_pages, 2, 128] fp32
    KvWriteNzParams p)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> kBf16Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> vBf16Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> kF32Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> vF32Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> kAbsBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> kF16Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> vF16Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> kI8Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> vI8Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> invVsBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> redBuf;

    pipe.InitBuffer(kBf16Buf, KV_HEADS * HEAD_DIM * 2); // 1 KB
    pipe.InitBuffer(vBf16Buf, KV_HEADS * HEAD_DIM * 2); // 1 KB
    pipe.InitBuffer(kF32Buf, KV_HEADS * HEAD_DIM * 4);  // 2 KB
    pipe.InitBuffer(vF32Buf, KV_HEADS * HEAD_DIM * 4);  // 2 KB
    pipe.InitBuffer(kAbsBuf, KV_HEADS * HEAD_DIM * 4);  // 2 KB
    pipe.InitBuffer(kF16Buf, KV_HEADS * HEAD_DIM * 2);  // 1 KB
    pipe.InitBuffer(vF16Buf, KV_HEADS * HEAD_DIM * 2);  // 1 KB
    pipe.InitBuffer(kI8Buf, KV_HEADS * HEAD_DIM);       // 512 B
    pipe.InitBuffer(vI8Buf, KV_HEADS * HEAD_DIM);       // 512 B
    pipe.InitBuffer(invVsBuf, KV_HEADS * HEAD_DIM * 4); // 2 KB
    pipe.InitBuffer(redBuf, 64);                        // 16 fp32

    auto kBf16Ub = kBf16Buf.Get<bfloat16_t>();
    auto vBf16Ub = vBf16Buf.Get<bfloat16_t>();
    auto kF32Ub = kF32Buf.Get<float>();
    auto vF32Ub = vF32Buf.Get<float>();
    auto kAbsUb = kAbsBuf.Get<float>();
    auto kF16Ub = kF16Buf.Get<half>();
    auto vF16Ub = vF16Buf.Get<half>();
    auto kI8Ub = kI8Buf.Get<int8_t>();
    auto vI8Ub = vI8Buf.Get<int8_t>();
    auto invVsUb = invVsBuf.Get<float>();
    auto redUb = redBuf.Get<float>();

    AscendC::GlobalTensor<bfloat16_t> gKIn;
    AscendC::GlobalTensor<bfloat16_t> gVIn;
    AscendC::GlobalTensor<int64_t> gSlot;
    AscendC::GlobalTensor<float> gInvVs;
    AscendC::GlobalTensor<int8_t> gKCache;
    AscendC::GlobalTensor<int8_t> gVCache;
    AscendC::GlobalTensor<float> gKeyScales;

    gKIn.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(key_bf16_gm));
    gVIn.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(value_bf16_gm));
    gSlot.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(slot_mapping_gm));
    gInvVs.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(inv_v_scale_gm));
    gKCache.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(key_cache_gm));
    gVCache.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(value_cache_gm));
    gKeyScales.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(key_scales_gm));

    // Load inv_v_scale [2, 256] once per core
    AscendC::DataCopy(invVsUb, gInvVs, KV_HEADS * HEAD_DIM);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

    const uint32_t coreIdx = AscendC::GetBlockIdx();
    const uint32_t coreNum = AscendC::GetBlockNum();

    // 8 stripes x 32B scatter into 4096B-strided stripes in ONE DataCopy!
    AscendC::DataCopyParams nzWriteParams;
    nzWriteParams.blockCount = NUM_STRIPES;  // 8
    nzWriteParams.blockLen = 1;              // 1 x 32B = 32 int8
    nzWriteParams.srcStride = 0;             // contiguous in UB [256]
    nzWriteParams.dstStride = 127;           // (4096 - 32) / 32 = 127 blocks

    AscendC::DataCopyExtParams ksWriteParams;
    ksWriteParams.blockCount = 1;
    ksWriteParams.blockLen = 4; // 1 fp32 = 4 bytes
    ksWriteParams.srcStride = 0;
    ksWriteParams.dstStride = 0;

    for (int32_t t = static_cast<int32_t>(coreIdx); t < p.num_tokens; t += static_cast<int32_t>(coreNum)) {
        int64_t slot = gSlot.GetValue(t);
        if (slot < 0) continue;
        int64_t page_id = slot / static_cast<int64_t>(PAGE_SIZE);
        int64_t tok_in_page = slot % static_cast<int64_t>(PAGE_SIZE);

        int64_t inOff = static_cast<int64_t>(t) * KV_HEADS * HEAD_DIM;
        AscendC::DataCopy(kBf16Ub, gKIn[inOff], KV_HEADS * HEAD_DIM);
        AscendC::DataCopy(vBf16Ub, gVIn[inOff], KV_HEADS * HEAD_DIM);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);

        // K dynamic symmetric INT8 quantization (both kv heads together)
        AscendC::Cast(kF32Ub, kBf16Ub, AscendC::RoundMode::CAST_NONE, KV_HEADS * HEAD_DIM);
        AscendC::Cast(vF32Ub, vBf16Ub, AscendC::RoundMode::CAST_NONE, KV_HEADS * HEAD_DIM);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Abs(kAbsUb, kF32Ub, KV_HEADS * HEAD_DIM);
        AscendC::Mul(vF32Ub, vF32Ub, invVsUb, KV_HEADS * HEAD_DIM);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::ReduceMax(redUb[0], kAbsUb[0], kAbsUb[0], HEAD_DIM, false);
        AscendC::ReduceMax(redUb[1], kAbsUb[HEAD_DIM], kAbsUb[HEAD_DIM], HEAD_DIM, false);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

        float ks0 = redUb.GetValue(0) * (1.0f / 127.0f);
        float ks1 = redUb.GetValue(1) * (1.0f / 127.0f);
        if (ks0 < K_SCALE_EPS) ks0 = K_SCALE_EPS;
        if (ks1 < K_SCALE_EPS) ks1 = K_SCALE_EPS;
        redUb.SetValue(0, ks0);
        redUb.SetValue(8, ks1); // 32B aligned offset for DataCopyPad

        AscendC::Muls(kF32Ub[0], kF32Ub[0], 1.0f / ks0, HEAD_DIM);
        AscendC::Muls(kF32Ub[HEAD_DIM], kF32Ub[HEAD_DIM], 1.0f / ks1, HEAD_DIM);
        // Clamp V to [-128, 127]
        AscendC::Mins(vF32Ub, vF32Ub, 127.0f, KV_HEADS * HEAD_DIM);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Maxs(vF32Ub, vF32Ub, -128.0f, KV_HEADS * HEAD_DIM);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Cast(kF16Ub, kF32Ub, AscendC::RoundMode::CAST_RINT, KV_HEADS * HEAD_DIM);
        AscendC::Cast(vF16Ub, vF32Ub, AscendC::RoundMode::CAST_RINT, KV_HEADS * HEAD_DIM);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(kI8Ub, kF16Ub, AscendC::RoundMode::CAST_RINT, KV_HEADS * HEAD_DIM);
        AscendC::Cast(vI8Ub, vF16Ub, AscendC::RoundMode::CAST_RINT, KV_HEADS * HEAD_DIM);

        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);

        for (int32_t h = 0; h < static_cast<int32_t>(KV_HEADS); ++h) {
            if (p.kv_layout_mode == 0) {
                int64_t kvDstOff = page_id * p.kv_page_stride +
                                   static_cast<int64_t>(h) * p.kv_head_stride +
                                   tok_in_page * HEAD_DIM;
                AscendC::DataCopy(gKCache[kvDstOff], kI8Ub[h * HEAD_DIM], HEAD_DIM);
                AscendC::DataCopy(gVCache[kvDstOff], vI8Ub[h * HEAD_DIM], HEAD_DIM);
            } else {
                int64_t kvDstOff = page_id * p.kv_page_stride +
                                   static_cast<int64_t>(h) * p.kv_head_stride +
                                   tok_in_page * STRIPE_CH;
                AscendC::DataCopy(gKCache[kvDstOff], kI8Ub[h * HEAD_DIM], nzWriteParams);
                AscendC::DataCopy(gVCache[kvDstOff], vI8Ub[h * HEAD_DIM], nzWriteParams);
            }

            int64_t ksDstOff = page_id * p.ks_page_stride +
                               static_cast<int64_t>(h) * p.ks_head_stride +
                               tok_in_page;
            AscendC::DataCopyPad(gKeyScales[ksDstOff], redUb[h * 8], ksWriteParams);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    }
#endif
}

void launch_store_qsa_c8_kv_rows_nz(
    uint32_t blockDim, void* stream,
    void* key_bf16, void* value_bf16, void* slot_mapping, void* inv_v_scale,
    void* key_cache, void* value_cache, void* key_scales,
    KvWriteNzParams p)
{
    store_qsa_c8_kv_rows_nz_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(key_bf16),
        reinterpret_cast<uint8_t*>(value_bf16),
        reinterpret_cast<uint8_t*>(slot_mapping),
        reinterpret_cast<uint8_t*>(inv_v_scale),
        reinterpret_cast<uint8_t*>(key_cache),
        reinterpret_cast<uint8_t*>(value_cache),
        reinterpret_cast<uint8_t*>(key_scales),
        p);
}
