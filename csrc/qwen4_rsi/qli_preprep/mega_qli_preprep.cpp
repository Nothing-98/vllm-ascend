#include "kernel_operator.h"

namespace {
constexpr uint32_t IDX_Q_HEADS    = 4;
constexpr uint32_t HEAD_DIM       = 128;
constexpr uint32_t ROPE_DIM       = 64;
constexpr uint32_t HALF_ROPE      = 32;
constexpr uint32_t Q_ELEMS        = IDX_Q_HEADS * HEAD_DIM; // 512
constexpr uint32_t BT_MAX         = 16;                     // 16 tokens = 64 Q heads = 8192 elems
constexpr uint32_t Q_TILE_HEADS   = BT_MAX * IDX_Q_HEADS;   // 64
constexpr uint32_t Q_TILE_ELEMS   = Q_TILE_HEADS * HEAD_DIM;// 8192
constexpr uint32_t META_CHUNK     = 64;
} // namespace

struct MegaQliPrePrepParams {
    int32_t num_tokens;
    int32_t num_reqs;
    int32_t cache_rows;
    int32_t has_mrope;
    int32_t mrope_sec_h;
    int32_t mrope_sec_w;
    int32_t has_rope_cache;
    int32_t q_already_normed;
    int32_t do_q;
    int32_t do_compress_and_raw;
    int32_t q_in_tok_stride;
    int32_t k_in_tok_stride;
    int32_t pos_axis_stride;
    int32_t raw_ring_size;
    int32_t num_raw_blocks;
    int32_t raw_bt_stride;
    int64_t raw_k_blk_stride;
    int64_t raw_k_tok_stride;
    int64_t rope_blk_stride;
    int64_t rope_tok_stride;
    int64_t raw_num_slots;
    int32_t cmp_page_size;
    int64_t cmp_page_stride;
    int64_t cmp_num_slots;
    float   q_eps;
    float   k_eps;
    float   scale_min;
    float   head_weight;
};

// Wave-5 Mega-QLI-PrePrep V2 (48-AIV 1-Launch Zero-WAR-Race, BT=16 / BK=16 Vector Batched):
//   - Zero GM scalar stalls in inner loops (batch-prefetched positions/cmp_slots/t2r/lpos)
//   - Zero scalar MRoPE merge (precomputed vector mT/mH/mW masks)
//   - Zero V->S scale repacking (direct contiguous 32B-aligned q_scales/q_weights bursts)
//   - Explicit compressed_cache pointer (100% compatible with QLISidePool!)
extern "C" __global__ __aicore__ void mega_qli_preprep_kernel(
    GM_ADDR idx_q_gm,
    GM_ADDR idx_k_gm,
    GM_ADDR q_weight_gm,
    GM_ADDR k_weight_gm,
    GM_ADDR cos_sin_gm,
    GM_ADDR positions_gm,
    GM_ADDR raw_key_cache_gm,
    GM_ADDR rope_pos_cache_gm,
    GM_ADDR raw_block_table_gm,
    GM_ADDR raw_slot_mapping_gm,
    GM_ADDR token_to_req_gm,
    GM_ADDR query_start_loc_gm,
    GM_ADDR logical_pos_gm,
    GM_ADDR cmp_slots_gm,
    GM_ADDR cmp_cache_gm,
    GM_ADDR q_codes_out_gm,
    GM_ADDR q_scales_out_gm,
    GM_ADDR q_weights_out_gm,
    MegaQliPrePrepParams p)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    if (p.num_tokens <= 0) return;

    AscendC::TPipe pipe;

    // Total UB ~140 KB << 192 KB
    AscendC::TBuf<AscendC::TPosition::VECCALC> wBuf;          // 2 x 128 fp32 = 1 KB
    AscendC::TBuf<AscendC::TPosition::VECCALC> maskBuf;       // 3 x 64 fp32  = 768 B
    AscendC::TBuf<AscendC::TPosition::VECCALC> qBf16Buf;      // 8192 bf16    = 16 KB (also kTapBf16 16x4x128)
    AscendC::TBuf<AscendC::TPosition::VECCALC> qF32Buf;       // 8192 fp32    = 32 KB (also kTapF32 16x4x128)
    AscendC::TBuf<AscendC::TPosition::VECCALC> qTmpBuf;       // 8192 fp32    = 32 KB (also rFirst/rSecond/rProd0/rProd1 4x64x32!)
    AscendC::TBuf<AscendC::TPosition::VECCALC> qF16Buf;       // 8192 fp16    = 16 KB (also rB0/rB1/rOut0/rOut1 4x64x32!)
    AscendC::TBuf<AscendC::TPosition::VECCALC> qI8Buf;        // 8192 int8    = 8 KB
    AscendC::TBuf<AscendC::TPosition::VECCALC> csRawBuf;      // 3 x 16 x 64 bf16 = 6 KB
    AscendC::TBuf<AscendC::TPosition::VECCALC> csF32Buf;      // 3 x 16 x 64 fp32 = 12 KB
    AscendC::TBuf<AscendC::TPosition::VECCALC> csMergedBuf;   // 16 x 64 fp32 = 4 KB
    AscendC::TBuf<AscendC::TPosition::VECCALC> redBuf;        // 1024 fp32    = 4 KB (redSum/nrY/nrT/redBrcb)
    AscendC::TBuf<AscendC::TPosition::VECCALC> scF16Buf;      // 512 fp16     = 1 KB (qScF16[64], qWgtF16[64], kScF16[64], kScPad[16*16])
    AscendC::TBuf<AscendC::TPosition::VECCALC> metaI64Buf;    // 256 int64    = 2 KB (posT[64], posH[64], posW[64], cmpSlots[64])
    AscendC::TBuf<AscendC::TPosition::VECCALC> metaI32Buf;    // 256 int32    = 1 KB (t2r[64], lpos[64], scratch[128])

    pipe.InitBuffer(wBuf,        2 * HEAD_DIM * 4);
    pipe.InitBuffer(maskBuf,     3 * ROPE_DIM * 4);
    pipe.InitBuffer(qBf16Buf,    Q_TILE_ELEMS * 2);
    pipe.InitBuffer(qF32Buf,     Q_TILE_ELEMS * 4);
    pipe.InitBuffer(qTmpBuf,     Q_TILE_ELEMS * 4);
    pipe.InitBuffer(qF16Buf,     Q_TILE_ELEMS * 2);
    pipe.InitBuffer(qI8Buf,      Q_TILE_ELEMS);
    pipe.InitBuffer(csRawBuf,    3 * BT_MAX * ROPE_DIM * 2);
    pipe.InitBuffer(csF32Buf,    3 * BT_MAX * ROPE_DIM * 4);
    pipe.InitBuffer(csMergedBuf, BT_MAX * ROPE_DIM * 4);
    pipe.InitBuffer(redBuf,      1024 * 4);
    pipe.InitBuffer(scF16Buf,    512 * 2);
    pipe.InitBuffer(metaI64Buf,  4 * META_CHUNK * 8);
    pipe.InitBuffer(metaI32Buf,  4 * META_CHUNK * 4);

    auto wF32      = wBuf.Get<float>();
    auto qwF32     = wF32[0];
    auto kwF32     = wF32[HEAD_DIM];
    auto maskAll   = maskBuf.Get<float>();
    auto maskT     = maskAll[0];
    auto maskH     = maskAll[ROPE_DIM];
    auto maskW     = maskAll[2 * ROPE_DIM];

    auto qBf16     = qBf16Buf.Get<bfloat16_t>();
    auto qF32      = qF32Buf.Get<float>();
    auto qTmp      = qTmpBuf.Get<float>();
    auto qF16      = qF16Buf.Get<half>();
    auto qI8       = qI8Buf.Get<int8_t>();

    // Reuse qTmp for batched RoPE FP32 (4 x 2048 = 8192 fp32) and qF16 for batched RoPE BF16 (4 x 2048 = 8192 bf16)
    auto rFirst    = qTmp[0];
    auto rSecond   = qTmp[Q_TILE_HEADS * HALF_ROPE];
    auto rProd0    = qTmp[2 * Q_TILE_HEADS * HALF_ROPE];
    auto rProd1    = qTmp[3 * Q_TILE_HEADS * HALF_ROPE];

    auto ropeBf16  = qF16Buf.Get<bfloat16_t>();
    auto rB0       = ropeBf16[0];
    auto rB1       = ropeBf16[Q_TILE_HEADS * HALF_ROPE];
    auto rOut0     = ropeBf16[2 * Q_TILE_HEADS * HALF_ROPE];
    auto rOut1     = ropeBf16[3 * Q_TILE_HEADS * HALF_ROPE];

    auto csRawAll  = csRawBuf.Get<bfloat16_t>();
    auto csRawT    = csRawAll[0];
    auto csRawH    = csRawAll[BT_MAX * ROPE_DIM];
    auto csRawW    = csRawAll[2 * BT_MAX * ROPE_DIM];

    auto csF32All  = csF32Buf.Get<float>();
    auto csF32T    = csF32All[0];
    auto csF32H    = csF32All[BT_MAX * ROPE_DIM];
    auto csF32W    = csF32All[2 * BT_MAX * ROPE_DIM];
    auto csMerged  = csMergedBuf.Get<float>();

    auto redAll    = redBuf.Get<float>();
    auto redSum    = redAll[0];    // [0..63]
    auto nrY       = redAll[64];   // [64..127]
    auto nrT       = redAll[128];  // [128..191]
    auto redBrcb   = redAll[256];  // [256..767] (64*8 = 512 floats)

    auto scAll     = scF16Buf.Get<half>();
    auto qScF16    = scAll[0];     // [0..63]
    auto qWgtF16   = scAll[64];    // [64..127]
    auto kScF16    = scAll[128];   // [128..191]
    auto kScPad    = scAll[256];   // [256..511] (16 groups x 16 halfs = 32B aligned per group!)

    auto metaI64   = metaI64Buf.Get<int64_t>();
    auto ubPosT    = metaI64[0];
    auto ubPosH    = metaI64[META_CHUNK];
    auto ubPosW    = metaI64[2 * META_CHUNK];
    auto ubCmpSl   = metaI64[3 * META_CHUNK];

    auto metaI32   = metaI32Buf.Get<int32_t>();
    auto ubT2r     = metaI32[0];
    auto ubLpos    = metaI32[META_CHUNK];

    AscendC::GlobalTensor<bfloat16_t> gQIn, gKIn, gQW, gKW, gCosSin, gRawKCache;
    AscendC::GlobalTensor<int64_t>    gPos, gRopeCache, gRawSlots, gCmpSlots;
    AscendC::GlobalTensor<int32_t>    gRawBt, gT2r, gQsl, gLogPos;
    AscendC::GlobalTensor<int8_t>     gCmpCache, gQCodesOut;
    AscendC::GlobalTensor<half>       gCmpScale, gQScalesOut, gQWeightsOut;

    gQIn.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(idx_q_gm));
    gKIn.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(idx_k_gm));
    gQW.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(q_weight_gm));
    gKW.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(k_weight_gm));
    gCosSin.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(cos_sin_gm));
    gPos.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(positions_gm));
    gRawKCache.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(raw_key_cache_gm));
    gRopeCache.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(rope_pos_cache_gm));
    gRawBt.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(raw_block_table_gm));
    gRawSlots.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(raw_slot_mapping_gm));
    gT2r.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(token_to_req_gm));
    gQsl.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(query_start_loc_gm));
    gLogPos.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(logical_pos_gm));
    gCmpSlots.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(cmp_slots_gm));
    gCmpCache.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(cmp_cache_gm));
    gCmpScale.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(cmp_cache_gm));
    gQCodesOut.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(q_codes_out_gm));
    gQScalesOut.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(q_scales_out_gm));
    gQWeightsOut.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(q_weights_out_gm));

    // Preload (q_w + 1.0, k_w + 1.0), constant qWgtF16[64], and constant MRoPE masks ONCE per core!
    AscendC::DataCopy(qBf16[0],        gQW, HEAD_DIM);
    AscendC::DataCopy(qBf16[HEAD_DIM], gKW, HEAD_DIM);
    {
        __ubuf__ float* pMT = reinterpret_cast<__ubuf__ float*>(maskT.GetPhyAddr());
        __ubuf__ float* pMH = reinterpret_cast<__ubuf__ float*>(maskH.GetPhyAddr());
        __ubuf__ float* pMW = reinterpret_cast<__ubuf__ float*>(maskW.GetPhyAddr());
        const uint32_t limH = static_cast<uint32_t>(p.mrope_sec_h * 3);
        const uint32_t limW = static_cast<uint32_t>(p.mrope_sec_w * 3);
        for (uint32_t j = 0; j < HALF_ROPE; ++j) {
            float t = 0.0f, h = 0.0f, w = 0.0f;
            if ((j % 3u == 1u) && (j < limH)) h = 1.0f;
            else if ((j % 3u == 2u) && (j < limW)) w = 1.0f;
            else t = 1.0f;
            pMT[j] = t; pMT[HALF_ROPE + j] = t;
            pMH[j] = h; pMH[HALF_ROPE + j] = h;
            pMW[j] = w; pMW[HALF_ROPE + j] = w;
        }
    }
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::Cast(wF32, qBf16, AscendC::RoundMode::CAST_NONE, 2 * HEAD_DIM);
    AscendC::Duplicate(redSum, p.head_weight, Q_TILE_HEADS);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(wF32, wF32, 1.0f, 2 * HEAD_DIM);
    AscendC::Cast(qWgtF16, redSum, AscendC::RoundMode::CAST_RINT, Q_TILE_HEADS);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);

    const int32_t coreIdx = static_cast<int32_t>(AscendC::GetBlockIdx());
    const int32_t coreNum = static_cast<int32_t>(AscendC::GetBlockNum());
    const int64_t max_pos = static_cast<int64_t>(p.cache_rows - 1);
    const int64_t cmp_scale_page_stride = p.cmp_page_stride >> 1;
    const int64_t cmp_scale_base_offset = static_cast<int64_t>(p.cmp_page_size) * 64;

    AscendC::DataCopyExtParams cmpScaleExt{1, 2, 0, 0, 0};
    AscendC::DataCopyExtParams ropePosExt{1, 24, 0, 0, 0};
    AscendC::BinaryRepeatParams fold128_64(1, 1, 1, 16, 16, 16);
    AscendC::BinaryRepeatParams brcb128(1, 1, 0, 16, 16, 1);
    AscendC::BinaryRepeatParams w128(1, 1, 1, 16, 16, 0);
    AscendC::UnaryRepeatParams  extr32_128(1, 1, 4, 16);
    AscendC::BinaryRepeatParams mask64_rep(1, 1, 1, 8, 8, 0);
    AscendC::BinaryRepeatParams mul32_q4(1, 1, 1, 16, 16, 8); // 4 heads/tok: 128 f32 = 16 blk; cosMerged 64 f32 = 8 blk
    AscendC::BinaryRepeatParams mul32_k1(1, 1, 1, 4, 4, 8);   // 1 head/grp:   32 f32 = 4 blk;  cosMerged 64 f32 = 8 blk

    // Helper: vectorize batched cos/sin merge for `n` entries already DMA-loaded in csRawT (and csRawH/W if any_3d)!
    auto merge_cos_sin_batch = [&](int32_t n, bool any_3d) __aicore__ {
        if (!any_3d) {
            AscendC::Cast(csMerged, csRawT, AscendC::RoundMode::CAST_NONE, n * ROPE_DIM);
            AscendC::PipeBarrier<PIPE_V>();
        } else {
            AscendC::Cast(csF32T, csRawT, AscendC::RoundMode::CAST_NONE, n * ROPE_DIM);
            AscendC::Cast(csF32H, csRawH, AscendC::RoundMode::CAST_NONE, n * ROPE_DIM);
            AscendC::Cast(csF32W, csRawW, AscendC::RoundMode::CAST_NONE, n * ROPE_DIM);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(csMerged, csF32T, maskT, ROPE_DIM, static_cast<uint8_t>(n), mask64_rep);
            AscendC::Mul(csF32H,   csF32H, maskH, ROPE_DIM, static_cast<uint8_t>(n), mask64_rep);
            AscendC::Mul(csF32W,   csF32W, maskW, ROPE_DIM, static_cast<uint8_t>(n), mask64_rep);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(csMerged, csMerged, csF32H, n * ROPE_DIM);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(csMerged, csMerged, csF32W, n * ROPE_DIM);
            AscendC::PipeBarrier<PIPE_V>();
        }
    };

    // Helper: batch-compress `bk` groups (1 <= bk <= 16):
    //   - `qBf16[g * 512 .. g * 512 + 511]` holds 4 BF16 taps for group `g` (4 * 128)
    //   - `csRawT/H/W[g * 64]` holds cos/sin for group `g`
    //   - `cslots[g]` & `valids[g]` are scalar arrays in stack
    auto run_compress_k_batch = [&](int32_t bk, const int64_t* cslots, const uint8_t* valids, bool any_3d) __aicore__ {
        if (bk <= 0) return;
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

        merge_cos_sin_batch(bk, any_3d);

        // Cast all bk * 4 * 128 taps -> FP32
        AscendC::Cast(qF32, qBf16, AscendC::RoundMode::CAST_NONE, bk * 4 * HEAD_DIM);
        AscendC::PipeBarrier<PIPE_V>();

        // Mean-pool 4 taps -> compact [bk, 128] in qF32[0 .. bk*128-1]!
        // Step 1: fold tap0+tap1 and tap2+tap3 across all bk groups
        // 512 f32 = 64 blocks. Two 64-elem stripes per tap -> 4 vector ops for ALL bk groups!
        AscendC::BinaryRepeatParams tap512(1, 1, 1, 64, 64, 64);
        for (uint32_t s = 0; s < 2; ++s) {
            AscendC::Add(qF32[s * 64],           qF32[s * 64],           qF32[HEAD_DIM + s * 64],     64, static_cast<uint8_t>(bk), tap512);
            AscendC::Add(qF32[2 * HEAD_DIM + s * 64], qF32[2 * HEAD_DIM + s * 64], qF32[3 * HEAD_DIM + s * 64], 64, static_cast<uint8_t>(bk), tap512);
        }
        AscendC::PipeBarrier<PIPE_V>();
        // Step 2: add (tap0+tap1) + (tap2+tap3) and compact directly into qTmp[g * 128] (stride 16 blk)!
        AscendC::BinaryRepeatParams tap_to_128(1, 1, 1, 16, 64, 64);
        for (uint32_t s = 0; s < 2; ++s) {
            AscendC::Add(qTmp[s * 64], qF32[s * 64], qF32[2 * HEAD_DIM + s * 64], 64, static_cast<uint8_t>(bk), tap_to_128);
        }
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(qF32, qTmp, 0.25f, bk * HEAD_DIM);
        AscendC::PipeBarrier<PIPE_V>();
        // Match triton_qsa.py:333: BF16 round after mean-pool
        AscendC::Cast(qBf16, qF32, AscendC::RoundMode::CAST_RINT, bk * HEAD_DIM);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(qF32, qBf16, AscendC::RoundMode::CAST_NONE, bk * HEAD_DIM);
        AscendC::PipeBarrier<PIPE_V>();

        // Vectorized RMSNorm across all bk groups simultaneously!
        const int32_t bk8 = ((bk + 7) / 8) * 8;
        AscendC::Mul(qTmp, qF32, qF32, bk * HEAD_DIM);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(qTmp[0], qTmp[0], qTmp[64], 64, static_cast<uint8_t>(bk), fold128_64);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::WholeReduceSum<float>(redSum, qTmp, 64, static_cast<uint8_t>(bk), 1, 1, 16);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(redSum, redSum, 1.0f / static_cast<float>(HEAD_DIM), bk8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(redSum, redSum, p.k_eps, bk8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Sqrt(redSum, redSum, bk8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Reciprocal(nrY, redSum, bk8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(nrT, redSum, nrY, bk8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(nrT, nrT, -1.0f, bk8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(nrT, nrT, 2.0f, bk8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(redSum, nrY, nrT, bk8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Brcb(redBrcb, redSum, static_cast<uint8_t>(bk8 / 8), AscendC::BrcbRepeatParams(1, 8));
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(qF32[0],  qF32[0],  redBrcb, 64, static_cast<uint8_t>(bk), brcb128);
        AscendC::Mul(qF32[64], qF32[64], redBrcb, 64, static_cast<uint8_t>(bk), brcb128);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(qF32[0],  qF32[0],  kwF32[0],  64, static_cast<uint8_t>(bk), w128);
        AscendC::Mul(qF32[64], qF32[64], kwF32[64], 64, static_cast<uint8_t>(bk), w128);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(qBf16, qF32, AscendC::RoundMode::CAST_RINT, bk * HEAD_DIM);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(qF32, qBf16, AscendC::RoundMode::CAST_NONE, bk * HEAD_DIM);
        AscendC::PipeBarrier<PIPE_V>();

        // Exact BF16-rounded NeoX MRoPE across all bk groups simultaneously!
        AscendC::Adds(rFirst,  qF32[0],         0.0f, HALF_ROPE, static_cast<uint8_t>(bk), extr32_128);
        AscendC::Adds(rSecond, qF32[HALF_ROPE], 0.0f, HALF_ROPE, static_cast<uint8_t>(bk), extr32_128);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Mul(rProd0, rFirst,  csMerged[0],         HALF_ROPE, static_cast<uint8_t>(bk), mul32_k1);
        AscendC::Mul(rProd1, rSecond, csMerged[HALF_ROPE], HALF_ROPE, static_cast<uint8_t>(bk), mul32_k1);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(rB0, rProd0, AscendC::RoundMode::CAST_RINT, bk * HALF_ROPE);
        AscendC::Cast(rB1, rProd1, AscendC::RoundMode::CAST_RINT, bk * HALF_ROPE);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(rProd0, rB0, AscendC::RoundMode::CAST_NONE, bk * HALF_ROPE);
        AscendC::Cast(rProd1, rB1, AscendC::RoundMode::CAST_NONE, bk * HALF_ROPE);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Sub(rProd0, rProd0, rProd1, bk * HALF_ROPE);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(rOut0, rProd0, AscendC::RoundMode::CAST_RINT, bk * HALF_ROPE);

        AscendC::Mul(rProd0, rSecond, csMerged[0],         HALF_ROPE, static_cast<uint8_t>(bk), mul32_k1);
        AscendC::Mul(rProd1, rFirst,  csMerged[HALF_ROPE], HALF_ROPE, static_cast<uint8_t>(bk), mul32_k1);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(rB0, rProd0, AscendC::RoundMode::CAST_RINT, bk * HALF_ROPE);
        AscendC::Cast(rB1, rProd1, AscendC::RoundMode::CAST_RINT, bk * HALF_ROPE);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(rProd0, rB0, AscendC::RoundMode::CAST_NONE, bk * HALF_ROPE);
        AscendC::Cast(rProd1, rB1, AscendC::RoundMode::CAST_NONE, bk * HALF_ROPE);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(rProd0, rProd0, rProd1, bk * HALF_ROPE);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(rOut1, rProd0, AscendC::RoundMode::CAST_RINT, bk * HALF_ROPE);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Copy(qBf16.ReinterpretCast<uint16_t>()[0],         rOut0.ReinterpretCast<uint16_t>(), HALF_ROPE, static_cast<uint8_t>(bk), AscendC::CopyRepeatParams(1, 1, 8, 2));
        AscendC::Copy(qBf16.ReinterpretCast<uint16_t>()[HALF_ROPE], rOut1.ReinterpretCast<uint16_t>(), HALF_ROPE, static_cast<uint8_t>(bk), AscendC::CopyRepeatParams(1, 1, 8, 2));
        AscendC::PipeBarrier<PIPE_V>();

        // Dynamic symmetric INT8 quant across all bk groups simultaneously!
        AscendC::Cast(qF32, qBf16, AscendC::RoundMode::CAST_NONE, bk * HEAD_DIM);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Abs(qTmp, qF32, bk * HEAD_DIM);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Max(qTmp[0], qTmp[0], qTmp[64], 64, static_cast<uint8_t>(bk), fold128_64);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::WholeReduceMax<float>(redSum, qTmp, 64, static_cast<uint8_t>(bk), 1, 1, 16, AscendC::ReduceOrder::ORDER_ONLY_VALUE);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(redSum, redSum, 1.0f / 127.0f, bk8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Maxs(redSum, redSum, p.scale_min, bk8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(kScF16, redSum, AscendC::RoundMode::CAST_RINT, bk8);
        AscendC::Reciprocal(nrY, redSum, bk8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(nrT, redSum, nrY, bk8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(nrT, nrT, -1.0f, bk8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(nrT, nrT, 2.0f, bk8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(redSum, nrY, nrT, bk8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Brcb(redBrcb, redSum, static_cast<uint8_t>(bk8 / 8), AscendC::BrcbRepeatParams(1, 8));
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(qF32[0],  qF32[0],  redBrcb, 64, static_cast<uint8_t>(bk), brcb128);
        AscendC::Mul(qF32[64], qF32[64], redBrcb, 64, static_cast<uint8_t>(bk), brcb128);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mins(qF32, qF32,  127.0f, bk * HEAD_DIM);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Maxs(qF32, qF32, -127.0f, bk * HEAD_DIM);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(qF16, qF32, AscendC::RoundMode::CAST_RINT, bk * HEAD_DIM);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(qI8,  qF16, AscendC::RoundMode::CAST_RINT, bk * HEAD_DIM);

        // Scatter each group's FP16 scale into 32B-aligned kScPad[g * 16] (only 16 half writes in UB!)
        // and zero invalid rows if any
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        __ubuf__ half* pKSc    = reinterpret_cast<__ubuf__ half*>(kScF16.GetPhyAddr());
        __ubuf__ half* pKScPad = reinterpret_cast<__ubuf__ half*>(kScPad.GetPhyAddr());
        for (int32_t g = 0; g < bk; ++g) {
            if (!valids[g]) {
                __ubuf__ uint32_t* pRow = reinterpret_cast<__ubuf__ uint32_t*>(qI8[g * HEAD_DIM].GetPhyAddr());
                for (uint32_t j = 0; j < HEAD_DIM / 4; ++j) pRow[j] = 0;
                pKScPad[g * 16] = static_cast<half>(p.scale_min);
            } else {
                pKScPad[g * 16] = pKSc[g];
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);

        // Issue ALL bk stores back-to-back!
        for (int32_t g = 0; g < bk; ++g) {
            int64_t cslot = cslots[g];
            int64_t page  = cslot / p.cmp_page_size;
            int64_t tok   = cslot % p.cmp_page_size;
            AscendC::DataCopy(gCmpCache[page * p.cmp_page_stride + tok * HEAD_DIM], qI8[g * HEAD_DIM], HEAD_DIM);
            AscendC::DataCopyPad(
                gCmpScale[page * cmp_scale_page_stride + cmp_scale_base_offset + tok],
                kScPad[g * 16],
                cmpScaleExt);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
    };

    // =========================================================================
    // PART 1 (Zero-WAR-Race Request Owner):
    //   1A. Boundary group compression for t in [qs, min(qe, qs + 3))
    //   1B. Raw ring buffer writeback for t in [max(qs, qe - S), qe)
    // =========================================================================
    if (p.do_compress_and_raw) {
        for (int32_t r = coreIdx; r < p.num_reqs; r += coreNum) {
            int32_t qs = gQsl.GetValue(r);
            int32_t qe = gQsl.GetValue(r + 1);
            if (qs < 0) qs = 0;
            if (qe > p.num_tokens) qe = p.num_tokens;
            if (qs >= qe) continue;

            int32_t state_blk = gRawBt.GetValue(static_cast<int64_t>(r) * p.raw_bt_stride);
            bool state_valid = (state_blk >= 0) && (state_blk < p.num_raw_blocks);

            // 1A: Boundary tokens t in [qs, min(qe, qs + 3)) (at most 3 tokens -> batch in 1 call!)
            int32_t b_end = qs + 3;
            if (b_end > qe) b_end = qe;
            int64_t b_cslots[4];
            uint8_t b_valids[4];
            int32_t bk = 0;
            bool any_3d = false;

            for (int32_t t = qs; t < b_end; ++t) {
                int64_t cslot = gCmpSlots.GetValue(t);
                if (cslot < 0 || cslot >= p.cmp_num_slots) continue;

                int32_t req_t = gT2r.GetValue(t);
                int32_t end_pos = gLogPos.GetValue(t);
                bool valid_row = (req_t == r) && (end_pos >= 3);
                b_cslots[bk] = cslot;
                b_valids[bk] = valid_row ? 1 : 0;

                int64_t pt = 0, ph = 0, pw = 0;
                if (valid_row) {
                    int64_t chunk_start = static_cast<int64_t>(end_pos) - static_cast<int64_t>(t - qs);
                    int64_t first = static_cast<int64_t>(end_pos) - 3;
                    for (int32_t tap = 0; tap < 4; ++tap) {
                        int64_t pos = first + tap;
                        if (pos >= chunk_start) {
                            int32_t raw_row = qs + static_cast<int32_t>(pos - chunk_start);
                            if (raw_row >= qs && raw_row < qe) {
                                AscendC::DataCopy(
                                    qBf16[(bk * 4 + tap) * HEAD_DIM],
                                    gKIn[static_cast<int64_t>(raw_row) * p.k_in_tok_stride],
                                    HEAD_DIM);
                            } else {
                                AscendC::Duplicate(qBf16.ReinterpretCast<uint16_t>()[(bk * 4 + tap) * HEAD_DIM], static_cast<uint16_t>(0), HEAD_DIM);
                            }
                        } else if (state_valid) {
                            int64_t ring_tok = pos % p.raw_ring_size;
                            if (ring_tok < 0) ring_tok += p.raw_ring_size;
                            AscendC::DataCopy(
                                qBf16[(bk * 4 + tap) * HEAD_DIM],
                                gRawKCache[static_cast<int64_t>(state_blk) * p.raw_k_blk_stride + ring_tok * p.raw_k_tok_stride],
                                HEAD_DIM);
                        } else {
                            AscendC::Duplicate(qBf16.ReinterpretCast<uint16_t>()[(bk * 4 + tap) * HEAD_DIM], static_cast<uint16_t>(0), HEAD_DIM);
                        }
                    }

                    if (p.has_rope_cache) {
                        if (first >= chunk_start) {
                            int32_t raw_first = qs + static_cast<int32_t>(first - chunk_start);
                            if (raw_first >= qs && raw_first < qe) {
                                pt = gPos.GetValue(raw_first);
                                if (p.has_mrope) {
                                    ph = gPos.GetValue(static_cast<int64_t>(p.pos_axis_stride) + raw_first);
                                    pw = gPos.GetValue(static_cast<int64_t>(2) * p.pos_axis_stride + raw_first);
                                } else { ph = pt; pw = pt; }
                            }
                        } else if (state_valid) {
                            int64_t ring_tok = first % p.raw_ring_size;
                            if (ring_tok < 0) ring_tok += p.raw_ring_size;
                            int64_t base = static_cast<int64_t>(state_blk) * p.rope_blk_stride + ring_tok * p.rope_tok_stride;
                            pt = gRopeCache.GetValue(base + 0);
                            ph = gRopeCache.GetValue(base + 1);
                            pw = gRopeCache.GetValue(base + 2);
                        }
                    } else { pt = first; ph = first; pw = first; }
                }
                if (pt < 0) pt = 0; else if (pt > max_pos) pt = max_pos;
                if (ph < 0) ph = 0; else if (ph > max_pos) ph = max_pos;
                if (pw < 0) pw = 0; else if (pw > max_pos) pw = max_pos;
                AscendC::DataCopy(csRawT[bk * ROPE_DIM], gCosSin[pt * ROPE_DIM], ROPE_DIM);
                if (ph != pt || pw != pt) any_3d = true;
                AscendC::DataCopy(csRawH[bk * ROPE_DIM], gCosSin[ph * ROPE_DIM], ROPE_DIM);
                AscendC::DataCopy(csRawW[bk * ROPE_DIM], gCosSin[pw * ROPE_DIM], ROPE_DIM);
                bk++;
            }
            if (bk > 0) {
                run_compress_k_batch(bk, b_cslots, b_valids, any_3d);
            }

            // 1B: Raw ring writeback for t in [max(qs, qe - raw_ring_size), qe)
            int32_t w_start = qe - p.raw_ring_size;
            if (w_start < qs) w_start = qs;
            int32_t w_cnt = qe - w_start;
            // Fast batched writeback in chunks of up to 16 tokens (16 * 128 bf16 = 4 KB!)
            __ubuf__ int64_t* pPosUb = reinterpret_cast<__ubuf__ int64_t*>(metaI64.GetPhyAddr());
            for (int32_t off = 0; off < w_cnt; off += 16) {
                int32_t n = w_cnt - off;
                if (n > 16) n = 16;
                int64_t rslots[16];
                int32_t valid_n = 0;
                for (int32_t i = 0; i < n; ++i) {
                    int32_t t = w_start + off + i;
                    int64_t rslot = gRawSlots.GetValue(t);
                    rslots[i] = rslot;
                    if (rslot >= 0 && rslot < p.raw_num_slots) {
                        AscendC::DataCopy(qBf16[i * HEAD_DIM], gKIn[static_cast<int64_t>(t) * p.k_in_tok_stride], HEAD_DIM);
                        if (p.has_rope_cache) {
                            int64_t pt = gPos.GetValue(t);
                            int64_t ph = pt, pw = pt;
                            if (p.has_mrope) {
                                ph = gPos.GetValue(static_cast<int64_t>(p.pos_axis_stride) + t);
                                pw = gPos.GetValue(static_cast<int64_t>(2) * p.pos_axis_stride + t);
                            }
                            pPosUb[i * 4 + 0] = pt;
                            pPosUb[i * 4 + 1] = ph;
                            pPosUb[i * 4 + 2] = pw;
                        }
                        valid_n++;
                    }
                }
                if (valid_n > 0) {
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
                    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
                    for (int32_t i = 0; i < n; ++i) {
                        int64_t rslot = rslots[i];
                        if (rslot < 0 || rslot >= p.raw_num_slots) continue;
                        int64_t rblk = rslot / p.raw_ring_size;
                        int64_t rtok = rslot % p.raw_ring_size;
                        AscendC::DataCopy(
                            gRawKCache[rblk * p.raw_k_blk_stride + rtok * p.raw_k_tok_stride],
                            qBf16[i * HEAD_DIM],
                            HEAD_DIM);
                        if (p.has_rope_cache) {
                            AscendC::DataCopyPad(
                                gRopeCache[rblk * p.rope_blk_stride + rtok * p.rope_tok_stride],
                                metaI64[i * 4],
                                ropePosExt);
                        }
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
                }
            }
        }
    }

    // =========================================================================
    // PART 2 (All 48 Cores in Parallel — 16-Token Vector Batched!):
    // =========================================================================
    int32_t raw_chunk = (p.num_tokens + coreNum - 1) / coreNum;
    int32_t chunk = (p.num_tokens >= 4) ? (((raw_chunk + 3) / 4) * 4) : raw_chunk;
    int32_t t_start = coreIdx * chunk;
    int32_t t_end   = t_start + chunk;
    if (t_end > p.num_tokens) t_end = p.num_tokens;
    if (t_start >= t_end) return;

    __ubuf__ int64_t* pPosT  = reinterpret_cast<__ubuf__ int64_t*>(ubPosT.GetPhyAddr());
    __ubuf__ int64_t* pPosH  = reinterpret_cast<__ubuf__ int64_t*>(ubPosH.GetPhyAddr());
    __ubuf__ int64_t* pPosW  = reinterpret_cast<__ubuf__ int64_t*>(ubPosW.GetPhyAddr());
    __ubuf__ int64_t* pCmpSl = reinterpret_cast<__ubuf__ int64_t*>(ubCmpSl.GetPhyAddr());
    __ubuf__ int32_t* pT2r   = reinterpret_cast<__ubuf__ int32_t*>(ubT2r.GetPhyAddr());
    __ubuf__ int32_t* pLpos  = reinterpret_cast<__ubuf__ int32_t*>(ubLpos.GetPhyAddr());

    // 2A: Idx Q [t_start .. t_end) in tiles of BT = 16 tokens (64 Q heads simultaneously!)
    if (p.do_q) {
        for (int32_t t0 = t_start; t0 < t_end; t0 += static_cast<int32_t>(BT_MAX)) {
            int32_t bt = t_end - t0;
            if (bt > static_cast<int32_t>(BT_MAX)) bt = static_cast<int32_t>(BT_MAX);
            const int32_t n_heads = bt * static_cast<int32_t>(IDX_Q_HEADS);
            const int32_t n_elems = n_heads * static_cast<int32_t>(HEAD_DIM);
            const int32_t nh8     = ((n_heads + 7) / 8) * 8;

            // Load Q input for all bt tokens (single burst if contiguous!)
            if (p.q_in_tok_stride == static_cast<int32_t>(Q_ELEMS)) {
                AscendC::DataCopy(qBf16, gQIn[static_cast<int64_t>(t0) * Q_ELEMS], n_elems);
            } else {
                for (int32_t k = 0; k < bt; ++k) {
                    AscendC::DataCopy(qBf16[k * Q_ELEMS], gQIn[static_cast<int64_t>(t0 + k) * p.q_in_tok_stride], Q_ELEMS);
                }
            }

            bool any_3d = false;
            if (!p.q_already_normed) {
                // Batch-prefetch positions[t0 .. t0+bt-1] into UB (ZERO GM scalar stalls!)
                if (bt % 4 == 0) {
                    AscendC::DataCopy(ubPosT, gPos[t0], bt);
                    if (p.has_mrope) {
                        AscendC::DataCopy(ubPosH, gPos[static_cast<int64_t>(p.pos_axis_stride) + t0], bt);
                        AscendC::DataCopy(ubPosW, gPos[static_cast<int64_t>(2) * p.pos_axis_stride + t0], bt);
                    }
                } else {
                    AscendC::DataCopyExtParams posExt{1, static_cast<uint32_t>(bt * 8), 0, 0, 0};
                    AscendC::DataCopyPadExtParams<int64_t> posPad{false, 0, 0, 0};
                    AscendC::DataCopyPad(ubPosT, gPos[t0], posExt, posPad);
                    if (p.has_mrope) {
                        AscendC::DataCopyPad(ubPosH, gPos[static_cast<int64_t>(p.pos_axis_stride) + t0], posExt, posPad);
                        AscendC::DataCopyPad(ubPosW, gPos[static_cast<int64_t>(2) * p.pos_axis_stride + t0], posExt, posPad);
                    }
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);

                // Check if any token in this 16-token tile actually has 3D distinct T/H/W!
                if (p.has_mrope) {
                    for (int32_t k = 0; k < bt; ++k) {
                        if (pPosH[k] != pPosT[k] || pPosW[k] != pPosT[k]) {
                            any_3d = true;
                            break;
                        }
                    }
                }
                // Issue all cos_sin loads back-to-back!
                for (int32_t k = 0; k < bt; ++k) {
                    int64_t pt = pPosT[k];
                    if (pt < 0) pt = 0; else if (pt > max_pos) pt = max_pos;
                    AscendC::DataCopy(csRawT[k * ROPE_DIM], gCosSin[pt * ROPE_DIM], ROPE_DIM);
                    if (any_3d) {
                        int64_t ph = pPosH[k], pw = pPosW[k];
                        if (ph < 0) ph = 0; else if (ph > max_pos) ph = max_pos;
                        if (pw < 0) pw = 0; else if (pw > max_pos) pw = max_pos;
                        AscendC::DataCopy(csRawH[k * ROPE_DIM], gCosSin[ph * ROPE_DIM], ROPE_DIM);
                        AscendC::DataCopy(csRawW[k * ROPE_DIM], gCosSin[pw * ROPE_DIM], ROPE_DIM);
                    }
                }
            }

            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

            if (!p.q_already_normed) {
                merge_cos_sin_batch(bt, any_3d);

                // Vectorized RMSNorm across ALL n_heads (up to 64) simultaneously!
                AscendC::Cast(qF32, qBf16, AscendC::RoundMode::CAST_NONE, n_elems);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(qTmp, qF32, qF32, n_elems);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(qTmp[0], qTmp[0], qTmp[64], 64, static_cast<uint8_t>(n_heads), fold128_64);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::WholeReduceSum<float>(redSum, qTmp, 64, static_cast<uint8_t>(n_heads), 1, 1, 16);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Muls(redSum, redSum, 1.0f / static_cast<float>(HEAD_DIM), nh8);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Adds(redSum, redSum, p.q_eps, nh8);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Sqrt(redSum, redSum, nh8);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Reciprocal(nrY, redSum, nh8);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(nrT, redSum, nrY, nh8);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Muls(nrT, nrT, -1.0f, nh8);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Adds(nrT, nrT, 2.0f, nh8);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(redSum, nrY, nrT, nh8);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Brcb(redBrcb, redSum, static_cast<uint8_t>(nh8 / 8), AscendC::BrcbRepeatParams(1, 8));
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(qF32[0],  qF32[0],  redBrcb, 64, static_cast<uint8_t>(n_heads), brcb128);
                AscendC::Mul(qF32[64], qF32[64], redBrcb, 64, static_cast<uint8_t>(n_heads), brcb128);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(qF32[0],  qF32[0],  qwF32[0],  64, static_cast<uint8_t>(n_heads), w128);
                AscendC::Mul(qF32[64], qF32[64], qwF32[64], 64, static_cast<uint8_t>(n_heads), w128);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(qBf16, qF32, AscendC::RoundMode::CAST_RINT, n_elems);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(qF32, qBf16, AscendC::RoundMode::CAST_NONE, n_elems);
                AscendC::PipeBarrier<PIPE_V>();

                // Exact BF16-rounded NeoX MRoPE across ALL n_heads (up to 64) simultaneously!
                AscendC::Adds(rFirst,  qF32[0],         0.0f, HALF_ROPE, static_cast<uint8_t>(n_heads), extr32_128);
                AscendC::Adds(rSecond, qF32[HALF_ROPE], 0.0f, HALF_ROPE, static_cast<uint8_t>(n_heads), extr32_128);
                AscendC::PipeBarrier<PIPE_V>();

                // Multiply by per-token cosMerged/sinMerged in only 4 vector calls (h=0..3)!
                for (uint32_t h = 0; h < IDX_Q_HEADS; ++h) {
                    AscendC::Mul(rProd0[h * HALF_ROPE], rFirst[h * HALF_ROPE],  csMerged[0],         HALF_ROPE, static_cast<uint8_t>(bt), mul32_q4);
                    AscendC::Mul(rProd1[h * HALF_ROPE], rSecond[h * HALF_ROPE], csMerged[HALF_ROPE], HALF_ROPE, static_cast<uint8_t>(bt), mul32_q4);
                }
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(rB0, rProd0, AscendC::RoundMode::CAST_RINT, n_heads * HALF_ROPE);
                AscendC::Cast(rB1, rProd1, AscendC::RoundMode::CAST_RINT, n_heads * HALF_ROPE);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(rProd0, rB0, AscendC::RoundMode::CAST_NONE, n_heads * HALF_ROPE);
                AscendC::Cast(rProd1, rB1, AscendC::RoundMode::CAST_NONE, n_heads * HALF_ROPE);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Sub(rProd0, rProd0, rProd1, n_heads * HALF_ROPE);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(rOut0, rProd0, AscendC::RoundMode::CAST_RINT, n_heads * HALF_ROPE);

                for (uint32_t h = 0; h < IDX_Q_HEADS; ++h) {
                    AscendC::Mul(rProd0[h * HALF_ROPE], rSecond[h * HALF_ROPE], csMerged[0],         HALF_ROPE, static_cast<uint8_t>(bt), mul32_q4);
                    AscendC::Mul(rProd1[h * HALF_ROPE], rFirst[h * HALF_ROPE],  csMerged[HALF_ROPE], HALF_ROPE, static_cast<uint8_t>(bt), mul32_q4);
                }
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(rB0, rProd0, AscendC::RoundMode::CAST_RINT, n_heads * HALF_ROPE);
                AscendC::Cast(rB1, rProd1, AscendC::RoundMode::CAST_RINT, n_heads * HALF_ROPE);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(rProd0, rB0, AscendC::RoundMode::CAST_NONE, n_heads * HALF_ROPE);
                AscendC::Cast(rProd1, rB1, AscendC::RoundMode::CAST_NONE, n_heads * HALF_ROPE);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(rProd0, rProd0, rProd1, n_heads * HALF_ROPE);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(rOut1, rProd0, AscendC::RoundMode::CAST_RINT, n_heads * HALF_ROPE);
                AscendC::PipeBarrier<PIPE_V>();

                AscendC::Copy(qBf16.ReinterpretCast<uint16_t>()[0],         rOut0.ReinterpretCast<uint16_t>(), HALF_ROPE, static_cast<uint8_t>(n_heads), AscendC::CopyRepeatParams(1, 1, 8, 2));
                AscendC::Copy(qBf16.ReinterpretCast<uint16_t>()[HALF_ROPE], rOut1.ReinterpretCast<uint16_t>(), HALF_ROPE, static_cast<uint8_t>(n_heads), AscendC::CopyRepeatParams(1, 1, 8, 2));
                AscendC::PipeBarrier<PIPE_V>();
            }

            // Dynamic symmetric INT8 quant across ALL n_heads (up to 64) simultaneously!
            AscendC::Cast(qF32, qBf16, AscendC::RoundMode::CAST_NONE, n_elems);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Abs(qTmp, qF32, n_elems);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Max(qTmp[0], qTmp[0], qTmp[64], 64, static_cast<uint8_t>(n_heads), fold128_64);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::WholeReduceMax<float>(redSum, qTmp, 64, static_cast<uint8_t>(n_heads), 1, 1, 16, AscendC::ReduceOrder::ORDER_ONLY_VALUE);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(redSum, redSum, 1.0f / 127.0f, nh8);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Maxs(redSum, redSum, p.scale_min, nh8);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(qScF16, redSum, AscendC::RoundMode::CAST_RINT, nh8);
            AscendC::Reciprocal(nrY, redSum, nh8);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(nrT, redSum, nrY, nh8);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(nrT, nrT, -1.0f, nh8);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Adds(nrT, nrT, 2.0f, nh8);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(redSum, nrY, nrT, nh8);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Brcb(redBrcb, redSum, static_cast<uint8_t>(nh8 / 8), AscendC::BrcbRepeatParams(1, 8));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(qF32[0],  qF32[0],  redBrcb, 64, static_cast<uint8_t>(n_heads), brcb128);
            AscendC::Mul(qF32[64], qF32[64], redBrcb, 64, static_cast<uint8_t>(n_heads), brcb128);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mins(qF32, qF32,  127.0f, n_elems);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Maxs(qF32, qF32, -127.0f, n_elems);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(qF16, qF32, AscendC::RoundMode::CAST_RINT, n_elems);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(qI8,  qF16, AscendC::RoundMode::CAST_RINT, n_elems);

            // Burst write q_codes, q_scales, q_weights — ZERO scalar loop!
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::DataCopy(gQCodesOut[static_cast<int64_t>(t0) * Q_ELEMS], qI8, n_elems);
            if (bt % 4 == 0) {
                AscendC::DataCopy(gQScalesOut[static_cast<int64_t>(t0) * IDX_Q_HEADS],  qScF16,  n_heads);
                AscendC::DataCopy(gQWeightsOut[static_cast<int64_t>(t0) * IDX_Q_HEADS], qWgtF16, n_heads);
            } else {
                AscendC::DataCopyExtParams scExt{1, static_cast<uint32_t>(n_heads * 2), 0, 0, 0};
                AscendC::DataCopyPad(gQScalesOut[static_cast<int64_t>(t0) * IDX_Q_HEADS],  qScF16,  scExt);
                AscendC::DataCopyPad(gQWeightsOut[static_cast<int64_t>(t0) * IDX_Q_HEADS], qWgtF16, scExt);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
    }

    // 2B: Interior Compressed K — Batch-prefetch metadata (64 tokens/burst) & batch-compute 16 groups/shot!
    if (p.do_compress_and_raw) {
        int32_t cached_req = -1, cached_qs = 0, cached_qe = 0;

        for (int32_t m0 = t_start; m0 < t_end; m0 += static_cast<int32_t>(META_CHUNK)) {
            int32_t mn = t_end - m0;
            if (mn > static_cast<int32_t>(META_CHUNK)) mn = static_cast<int32_t>(META_CHUNK);

            // Batch DMA prefetch cmp_slots[mn], t2r[mn], lpos[mn] into UB!
            if (mn % 8 == 0) {
                AscendC::DataCopy(ubCmpSl, gCmpSlots[m0], mn);
                AscendC::DataCopy(ubT2r,   gT2r[m0],      mn);
                AscendC::DataCopy(ubLpos,  gLogPos[m0],   mn);
            } else {
                AscendC::DataCopyExtParams e64{1, static_cast<uint32_t>(mn * 8), 0, 0, 0};
                AscendC::DataCopyExtParams e32{1, static_cast<uint32_t>(mn * 4), 0, 0, 0};
                AscendC::DataCopyPadExtParams<int64_t> p64{false, 0, 0, 0};
                AscendC::DataCopyPadExtParams<int32_t> p32{false, 0, 0, 0};
                AscendC::DataCopyPad(ubCmpSl, gCmpSlots[m0], e64, p64);
                AscendC::DataCopyPad(ubT2r,   gT2r[m0],      e32, p32);
                AscendC::DataCopyPad(ubLpos,  gLogPos[m0],   e32, p32);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);

            int64_t g_cslots[BT_MAX];
            uint8_t g_valids[BT_MAX];
            int32_t bk = 0;
            bool any_3d = false;

            for (int32_t i = 0; i < mn; ++i) {
                int64_t cslot = pCmpSl[i];
                if (cslot < 0 || cslot >= p.cmp_num_slots) continue;

                int32_t t = m0 + i;
                int32_t req = pT2r[i];
                bool req_valid = (req >= 0) && (req < p.num_reqs);
                if (req_valid && req != cached_req) {
                    cached_req = req;
                    cached_qs = gQsl.GetValue(req);
                    cached_qe = gQsl.GetValue(req + 1);
                }
                int32_t qs = req_valid ? cached_qs : 0;
                int32_t qe = req_valid ? cached_qe : 0;
                if (req_valid && t >= qs && t < qs + 3) {
                    // Already handled by request owner in Part 1A!
                    continue;
                }
                int32_t end_pos = pLpos[i];
                bool valid_row = req_valid && (t >= qs + 3) && (t < qe) && (end_pos >= 3);

                g_cslots[bk] = cslot;
                g_valids[bk] = valid_row ? 1 : 0;
                int64_t pt = 0, ph = 0, pw = 0;

                if (valid_row) {
                    if (p.k_in_tok_stride == static_cast<int32_t>(HEAD_DIM)) {
                        AscendC::DataCopy(qBf16[bk * 4 * HEAD_DIM], gKIn[static_cast<int64_t>(t - 3) * HEAD_DIM], 4 * HEAD_DIM);
                    } else {
                        for (int32_t tap = 0; tap < 4; ++tap) {
                            AscendC::DataCopy(
                                qBf16[(bk * 4 + tap) * HEAD_DIM],
                                gKIn[static_cast<int64_t>(t - 3 + tap) * p.k_in_tok_stride],
                                HEAD_DIM);
                        }
                    }
                    if (p.has_rope_cache) {
                        int32_t raw_first = t - 3;
                        pt = gPos.GetValue(raw_first);
                        if (p.has_mrope) {
                            ph = gPos.GetValue(static_cast<int64_t>(p.pos_axis_stride) + raw_first);
                            pw = gPos.GetValue(static_cast<int64_t>(2) * p.pos_axis_stride + raw_first);
                        } else { ph = pt; pw = pt; }
                    } else {
                        int64_t first = static_cast<int64_t>(end_pos) - 3;
                        pt = first; ph = first; pw = first;
                    }
                }
                if (pt < 0) pt = 0; else if (pt > max_pos) pt = max_pos;
                if (ph < 0) ph = 0; else if (ph > max_pos) ph = max_pos;
                if (pw < 0) pw = 0; else if (pw > max_pos) pw = max_pos;
                AscendC::DataCopy(csRawT[bk * ROPE_DIM], gCosSin[pt * ROPE_DIM], ROPE_DIM);
                if (ph != pt || pw != pt) any_3d = true;
                if (p.has_mrope) {
                    AscendC::DataCopy(csRawH[bk * ROPE_DIM], gCosSin[ph * ROPE_DIM], ROPE_DIM);
                    AscendC::DataCopy(csRawW[bk * ROPE_DIM], gCosSin[pw * ROPE_DIM], ROPE_DIM);
                }

                bk++;
                if (bk == static_cast<int32_t>(BT_MAX)) {
                    run_compress_k_batch(bk, g_cslots, g_valids, any_3d);
                    bk = 0;
                    any_3d = false;
                }
            }
            if (bk > 0) {
                run_compress_k_batch(bk, g_cslots, g_valids, any_3d);
            }
        }
    }
#endif
}

extern "C" void launch_mega_qli_preprep(
    void* idx_q, void* idx_k, void* q_weight, void* k_weight,
    void* cos_sin, void* positions,
    void* raw_key_cache, void* rope_pos_cache,
    void* raw_block_table, void* raw_slot_mapping,
    void* token_to_req, void* query_start_loc, void* logical_pos,
    void* cmp_slots, void* cmp_cache,
    void* q_codes_out, void* q_scales_out, void* q_weights_out,
    const MegaQliPrePrepParams& p,
    uint32_t block_dim,
    void* stream)
{
    mega_qli_preprep_kernel<<<block_dim, nullptr, stream>>>(
        (GM_ADDR)idx_q,
        (GM_ADDR)idx_k,
        (GM_ADDR)q_weight,
        (GM_ADDR)k_weight,
        (GM_ADDR)cos_sin,
        (GM_ADDR)positions,
        (GM_ADDR)raw_key_cache,
        (GM_ADDR)rope_pos_cache,
        (GM_ADDR)raw_block_table,
        (GM_ADDR)raw_slot_mapping,
        (GM_ADDR)token_to_req,
        (GM_ADDR)query_start_loc,
        (GM_ADDR)logical_pos,
        (GM_ADDR)cmp_slots,
        (GM_ADDR)cmp_cache,
        (GM_ADDR)q_codes_out,
        (GM_ADDR)q_scales_out,
        (GM_ADDR)q_weights_out,
        p);
}
