#include "kernel_operator.h"

namespace {
constexpr uint32_t CHUNK_T   = 64;
constexpr uint32_t KD        = 128;
constexpr uint32_t VD        = 128;
constexpr uint32_t HALF_V    = 64;
constexpr uint32_t HALF_BT   = 32;
constexpr uint32_t K_CONV    = 4;
constexpr uint32_t CONV_HIST = 3;
constexpr int32_t  MAX_B     = 256;
constexpr int32_t  MAX_GQA   = 2;

// Stage-1 CrossCore flags (0..4)
constexpr uint16_t S1_FLAG_KQ_READY  = 0;
constexpr uint16_t S1_FLAG_KKT_READY = 1;
constexpr uint16_t S1_FLAG_KKT_DONE  = 2;
constexpr uint16_t S1_FLAG_A32_READY = 3;
constexpr uint16_t S1_FLAG_SLOT_FREE = 4;

constexpr int64_t S1_WS_KKT_ELEMS  = 2 * CHUNK_T * CHUNK_T; // 32 KB
constexpr int64_t S1_WS_KVB_ELEMS  = 2 * CHUNK_T * VD;      // 32 KB per gq slot
constexpr int64_t S1_WS_A64_ELEMS  = CHUNK_T * CHUNK_T;     // 8 KB per gq slot
constexpr int64_t S1_WS_S32_ELEMS  = 32 * 32;               // 2 KB

constexpr int64_t S1_OFF_KKT = 0;
constexpr int64_t S1_OFF_KVB = S1_OFF_KKT + S1_WS_KKT_ELEMS * 4;
constexpr int64_t S1_OFF_A64 = S1_OFF_KVB + MAX_GQA * S1_WS_KVB_ELEMS * 2;
constexpr int64_t S1_OFF_S32 = S1_OFF_A64 + MAX_GQA * S1_WS_A64_ELEMS * 2;
constexpr int64_t S1_WS_AIC_BYTES = 128 * 1024;

// Stage-2 (2-Launch Fused Recurrence + Overlapped O_intra + RMSNormGated! Scratch = 320 KB/AIC <= 384 KB!)
constexpr uint16_t S2_FLAG_H_READY      = 0;
constexpr uint16_t S2_FLAG_WQH_READY    = 1;
constexpr uint16_t S2_FLAG_VNEW_S_READY = 2;
constexpr uint16_t S2_FLAG_HD_READY     = 3;
constexpr uint16_t S2_FLAG_OI_READY     = 4;

constexpr int64_t S2_WS_H_ELEMS      = KD * VD;          // 16384 bf16 (32 KB)
constexpr int64_t S2_WS_WQH_ELEMS    = 2 * CHUNK_T * VD; // 16384 fp32 (64 KB/slot x 2 = 128 KB)
constexpr int64_t S2_WS_VNEW_S_ELEMS = CHUNK_T * VD;     // 8192 bf16 (16 KB)
constexpr int64_t S2_WS_VNEW_ELEMS   = CHUNK_T * VD;     // 8192 bf16 (16 KB)
constexpr int64_t S2_WS_HD_ELEMS     = KD * VD;          // 16384 fp32 (64 KB)
constexpr int64_t S2_WS_OI_ELEMS     = CHUNK_T * VD;     // 8192 fp32 (32 KB/slot x 2 = 64 KB)

constexpr int64_t S2_OFF_H      = 0;
constexpr int64_t S2_OFF_WQH    = S2_OFF_H      + S2_WS_H_ELEMS * 2;
constexpr int64_t S2_OFF_VNEW_S = S2_OFF_WQH    + 2 * S2_WS_WQH_ELEMS * 4;
constexpr int64_t S2_OFF_VNEW   = S2_OFF_VNEW_S + S2_WS_VNEW_S_ELEMS * 2;
constexpr int64_t S2_OFF_HD     = S2_OFF_VNEW   + S2_WS_VNEW_ELEMS * 2;
constexpr int64_t S2_OFF_OI     = S2_OFF_HD     + S2_WS_HD_ELEMS * 4;
constexpr int64_t S2_WS_AIC_BYTES = 320 * 1024;
} // namespace

struct GdnMegaPrefillV62Params {
    int32_t B;
    int32_t T_total;
    int32_t H_k;
    int32_t H_v;
    int32_t C_stride;
    int32_t qkvz_stride;
    int32_t ba_stride;
    int32_t qkv_width;
    int32_t null_block_id;
    int32_t has_conv_bias;
    int32_t use_gated_norm;
    int32_t norm_w_per_head;
    int32_t update_states;
    int32_t ssm_is_bf16;
    int32_t ssm_is_vk;
    int32_t conv_in_by_seq;
    float scale;
    float l2_eps;
    float norm_eps;
    int64_t conv_state_in_slot_stride;
    int64_t conv_state_out_slot_stride;
    int64_t ssm_state_slot_stride;
    int64_t off_K;
    int64_t off_Q;
    int64_t off_W;
    int64_t off_U;
    int64_t off_Amask;
    int64_t off_Gmeta;
    int64_t off_scratch;
    uint64_t ws_addr;
    uint64_t ffts_addr;
};

static inline void compute_v62_layout(GdnMegaPrefillV62Params& p, int64_t n_aic) {
    int64_t C = p.C_stride;
    int64_t hk_c = static_cast<int64_t>(p.H_k) * C;
    int64_t hv_c = static_cast<int64_t>(p.H_v) * C;
    auto align512 = [](int64_t x) -> int64_t { return (x + 511) & ~511LL; };
    p.off_K       = 0;
    p.off_Q       = align512(p.off_K     + hk_c * CHUNK_T * KD * 2);
    p.off_W       = align512(p.off_Q     + hk_c * CHUNK_T * KD * 2); // reused in-place for Q@H!
    p.off_U       = align512(p.off_W     + hv_c * CHUNK_T * KD * 2); // reused in-place for V_new!
    p.off_Amask   = align512(p.off_U     + hv_c * CHUNK_T * VD * 2);
    p.off_Gmeta   = align512(p.off_Amask + hv_c * CHUNK_T * CHUNK_T * 2);
    p.off_scratch = align512(p.off_Gmeta + hv_c * 2 * CHUNK_T * 4);
    (void)n_aic;
}

// =========================================================================
// KERNEL 1: Stage-1 Chunk-Parallel Prep + Conv1d + Gating + L2Norm + WY (24 AIC)
// =========================================================================
extern "C" __global__ __aicore__ void gdn_v62_stage1_prep_wy_kernel(
    GM_ADDR mixed_qkvz_gm,
    GM_ADDR mixed_ba_gm,
    GM_ADDR conv_w_t_gm,
    GM_ADDR conv_bias_gm,
    GM_ADDR a_log_gm,
    GM_ADDR dt_bias_gm,
    GM_ADDR conv_state_in_gm,
    GM_ADDR cu_seqlens_gm,
    GM_ADDR state_indices_gm,
    GM_ADDR has_init_state_gm,
    GdnMegaPrefillV62Params p)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    if (p.ffts_addr != 0) {
        AscendC::SetSyncBaseAddr(p.ffts_addr);
    }

    AscendC::GlobalTensor<int32_t> gCuSeq, gSidx, gHasInit;
    gCuSeq.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(cu_seqlens_gm));
    gSidx.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(state_indices_gm));
    gHasInit.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(has_init_state_gm));

    int32_t seq_chunk_off[MAX_B + 1];
    int32_t seq_bos[MAX_B];
    int32_t seq_len[MAX_B];
    int32_t total_chunks = 0;
    seq_chunk_off[0] = 0;
    for (int32_t b = 0; b < p.B; ++b) {
        int32_t bos = gCuSeq.GetValue(b);
        int32_t eos = gCuSeq.GetValue(b + 1);
        int32_t len = eos - bos;
        seq_bos[b] = bos;
        seq_len[b] = len;
        int32_t nc = (len > 0) ? ((len + static_cast<int32_t>(CHUNK_T) - 1) / static_cast<int32_t>(CHUNK_T)) : 0;
        total_chunks += nc;
        seq_chunk_off[b + 1] = total_chunks;
    }
    if (total_chunks <= 0) return;

    const int32_t gqa = p.H_v / p.H_k;
    const int32_t total_tasks = p.H_k * total_chunks;

    __gm__ uint8_t* mainBase = reinterpret_cast<__gm__ uint8_t*>(p.ws_addr);
    AscendC::GlobalTensor<bfloat16_t> gKbuf, gQbuf, gWbuf, gUbuf, gAmaskBuf;
    AscendC::GlobalTensor<float> gGmetaBuf;
    gKbuf.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(mainBase + p.off_K));
    gQbuf.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(mainBase + p.off_Q));
    gWbuf.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(mainBase + p.off_W));
    gUbuf.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(mainBase + p.off_U));
    gAmaskBuf.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(mainBase + p.off_Amask));
    gGmetaBuf.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(mainBase + p.off_Gmeta));

#ifdef __DAV_C220_CUBE__
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::A1> l1ABuf;
    AscendC::TBuf<AscendC::TPosition::B1> l1BBuf;
    AscendC::TBuf<AscendC::TPosition::A1> l1A2Buf;
    AscendC::TBuf<AscendC::TPosition::B1> l1B2Buf;
    AscendC::TBuf<AscendC::TPosition::A2> l0ABuf;
    AscendC::TBuf<AscendC::TPosition::B2> l0BBuf;
    AscendC::TBuf<AscendC::TPosition::CO1> l0CBuf;

    pipe.InitBuffer(l1ABuf, 128 * KD * 2);
    pipe.InitBuffer(l1BBuf, CHUNK_T * VD * 2);
    pipe.InitBuffer(l1A2Buf, CHUNK_T * KD * 2);
    pipe.InitBuffer(l1B2Buf, CHUNK_T * KD * 2);
    pipe.InitBuffer(l0ABuf, 128 * KD * 2);
    pipe.InitBuffer(l0BBuf, 128 * VD * 2);
    pipe.InitBuffer(l0CBuf, 128 * VD * 4);

    auto l1A  = l1ABuf.Get<bfloat16_t>();
    auto l1B  = l1BBuf.Get<bfloat16_t>();
    auto l1A2 = l1A2Buf.Get<bfloat16_t>();
    auto l1B2 = l1B2Buf.Get<bfloat16_t>();
    auto l0A  = l0ABuf.Get<bfloat16_t>();
    auto l0B  = l0BBuf.Get<bfloat16_t>();
    auto l0C  = l0CBuf.Get<float>();

    const uint32_t aicId  = AscendC::GetBlockIdx();
    const uint32_t aicNum = AscendC::GetBlockNum();
    __gm__ uint8_t* scBase = mainBase + p.off_scratch + static_cast<int64_t>(aicId) * S1_WS_AIC_BYTES;

    AscendC::GlobalTensor<float> gWsKkt;
    AscendC::GlobalTensor<bfloat16_t> gWsKvb, gWsA64, gWsS32;
    gWsKkt.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scBase + S1_OFF_KKT));
    gWsKvb.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(scBase + S1_OFF_KVB));
    gWsA64.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(scBase + S1_OFF_A64));
    gWsS32.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(scBase + S1_OFF_S32));

    auto run_mmad = [&](uint32_t M, uint32_t N, uint32_t K,
                        AscendC::LocalTensor<bfloat16_t>& srcA, uint32_t l1AStrideM,
                        AscendC::LocalTensor<bfloat16_t>& srcB, uint32_t l1BStrideM, bool transB) __aicore__ {
        AscendC::LoadData2DParams ldA{0, static_cast<uint8_t>(K / 16), static_cast<uint16_t>(l1AStrideM / 16), 0, 0, false, 0};
        for (uint32_t mi = 0; mi < M / 16; ++mi) {
            AscendC::LoadData(l0A[mi * 16 * K], srcA[mi * 16 * 16], ldA);
        }
        if (transB) {
            AscendC::LoadData2DParams ldBt{0, static_cast<uint8_t>(N / 16), 1, 0, 0, false, 0};
            for (uint32_t ki = 0; ki < K / 16; ++ki) {
                AscendC::LoadData(l0B[ki * 16 * N], srcB[ki * l1BStrideM * 16], ldBt);
            }
        } else {
            AscendC::LoadData2DParams ldB{0, static_cast<uint8_t>(N / 16), static_cast<uint16_t>(l1BStrideM / 16), 0, 0, true, 0};
            for (uint32_t ki = 0; ki < K / 16; ++ki) {
                AscendC::LoadData(l0B[ki * 16 * N], srcB[ki * 16 * 16], ldB);
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);
        AscendC::MmadParams mm;
        mm.m = M; mm.n = N; mm.k = K; mm.cmatrixInitVal = true;
        AscendC::Mmad(l0C, l0A, l0B, mm);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
        AscendC::PipeBarrier<PIPE_ALL>();
    };

    const int32_t t_start = (total_tasks * static_cast<int32_t>(aicId)) / static_cast<int32_t>(aicNum);
    const int32_t t_end   = (total_tasks * static_cast<int32_t>(aicId + 1)) / static_cast<int32_t>(aicNum);
    const int32_t n_my    = t_end - t_start;

    for (int32_t ti = 0; ti < n_my; ++ti) {
        const int32_t task = t_start + ti;
        const int32_t i_k  = task / total_chunks;
        const int32_t c    = task % total_chunks;
        const int64_t kqIdx = (static_cast<int64_t>(i_k) * p.C_stride + c) * CHUNK_T * KD;

        if (ti > 0) {
            AscendC::CrossCoreWaitFlag(S1_FLAG_KKT_DONE);
        }
        AscendC::CrossCoreWaitFlag(S1_FLAG_KQ_READY);
        {
            AscendC::Nd2NzParams ndK_A{1, CHUNK_T, KD, 0, KD, 128, 1, 0};
            AscendC::DataCopy(l1A[0],              gKbuf[kqIdx], ndK_A);
            AscendC::DataCopy(l1A[CHUNK_T * 16],   gQbuf[kqIdx], ndK_A);
            AscendC::Nd2NzParams ndK_B{1, CHUNK_T, KD, 0, KD, CHUNK_T, 1, 0};
            AscendC::DataCopy(l1B2,                gKbuf[kqIdx], ndK_B);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID0);

        run_mmad(128, CHUNK_T, KD, l1A, 128, l1B2, CHUNK_T, true);
        {
            AscendC::FixpipeParamsV220 fp;
            fp.mSize = 128; fp.nSize = CHUNK_T;
            fp.srcStride = 128; fp.dstStride = CHUNK_T;
            fp.quantPre = QuantMode_t::NoQuant; fp.reluEn = false; fp.unitFlag = 0;
            AscendC::Fixpipe<float, float, AscendC::CFG_ROW_MAJOR>(gWsKkt, l0C, fp);
        }
        AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(S1_FLAG_KKT_READY);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID0);

        for (int32_t gq = 0; gq < gqa; ++gq) {
            const int32_t i_h = i_k * gqa + gq;
            const int64_t hvIdx  = (static_cast<int64_t>(i_h) * p.C_stride + c) * CHUNK_T * KD;
            const int64_t a64Off = static_cast<int64_t>(gq) * S1_WS_A64_ELEMS;
            const int64_t kvbOff = static_cast<int64_t>(gq) * S1_WS_KVB_ELEMS;

            AscendC::CrossCoreWaitFlag(S1_FLAG_A32_READY);
            {
                AscendC::Nd2NzParams nd32_from_64{1, 32, 32, 0, CHUNK_T, 32, 1, 0};
                AscendC::Nd2NzParams nd32_contig{1, 32, 32, 0, 32, 32, 1, 0};

                AscendC::FixpipeParamsV220 fp32_c;
                fp32_c.mSize = 32; fp32_c.nSize = 32;
                fp32_c.srcStride = 32; fp32_c.dstStride = 32;
                fp32_c.quantPre = QuantMode_t::F322BF16; fp32_c.reluEn = false; fp32_c.unitFlag = 0;

                AscendC::FixpipeParamsV220 fp32_64 = fp32_c;
                fp32_64.dstStride = CHUNK_T;

                AscendC::DataCopy(l1A2, gWsA64[a64Off + 32 * CHUNK_T], nd32_from_64);
                AscendC::DataCopy(l1B2, gWsA64[a64Off + 0],            nd32_from_64);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID0);
                run_mmad(32, 32, 32, l1A2, 32, l1B2, 32, false);
                AscendC::Fixpipe<bfloat16_t, float, AscendC::CFG_ROW_MAJOR>(gWsS32, l0C, fp32_c);
                AscendC::SetFlag<AscendC::HardEvent::FIX_MTE2>(EVENT_ID0);
                AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE2>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);

                AscendC::DataCopy(l1A2, gWsA64[a64Off + 32 * CHUNK_T + 32], nd32_from_64);
                AscendC::DataCopy(l1B2, gWsS32,                              nd32_contig);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID0);
                run_mmad(32, 32, 32, l1A2, 32, l1B2, 32, false);
                AscendC::Fixpipe<bfloat16_t, float, AscendC::CFG_ROW_MAJOR>(gWsA64[a64Off + 32 * CHUNK_T], l0C, fp32_64);
                AscendC::SetFlag<AscendC::HardEvent::FIX_MTE2>(EVENT_ID0);
                AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE2>(EVENT_ID0);
            }
            {
                AscendC::Nd2NzParams ndA64{1, CHUNK_T, CHUNK_T, 0, CHUNK_T, CHUNK_T, 1, 0};
                AscendC::DataCopy(l1A2, gWsA64[a64Off], ndA64);
                AscendC::Nd2NzParams ndKV{1, CHUNK_T, KD, 0, KD, CHUNK_T, 1, 0};
                AscendC::DataCopy(l1B,  gWsKvb[kvbOff],                ndKV);
                AscendC::DataCopy(l1B2, gWsKvb[kvbOff + CHUNK_T * VD], ndKV);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);

            if (ti + 1 < n_my) {
                AscendC::CrossCoreSetFlag<0x2, PIPE_MTE2>(S1_FLAG_SLOT_FREE);
            }

            run_mmad(CHUNK_T, KD, CHUNK_T, l1A2, CHUNK_T, l1B, CHUNK_T, false);
            {
                AscendC::FixpipeParamsV220 fp;
                fp.mSize = CHUNK_T; fp.nSize = KD;
                fp.srcStride = CHUNK_T; fp.dstStride = KD;
                fp.quantPre = QuantMode_t::F322BF16; fp.reluEn = false; fp.unitFlag = 0;
                AscendC::Fixpipe<bfloat16_t, float, AscendC::CFG_ROW_MAJOR>(gWbuf[hvIdx], l0C, fp);
            }
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);

            run_mmad(CHUNK_T, VD, CHUNK_T, l1A2, CHUNK_T, l1B2, CHUNK_T, false);
            {
                AscendC::FixpipeParamsV220 fp;
                fp.mSize = CHUNK_T; fp.nSize = VD;
                fp.srcStride = CHUNK_T; fp.dstStride = VD;
                fp.quantPre = QuantMode_t::F322BF16; fp.reluEn = false; fp.unitFlag = 0;
                AscendC::Fixpipe<bfloat16_t, float, AscendC::CFG_ROW_MAJOR>(gUbuf[hvIdx], l0C, fp);
            }
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID0);
        }
    }
    AscendC::PipeBarrier<PIPE_ALL>();
#endif

#ifdef __DAV_C220_VEC__
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> kF32Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpABuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpBBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpCBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpBf16Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> rawBf16Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> qkF32Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> qkMaskBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> causalMaskBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> strictMaskBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tril64Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> eye32Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> convWBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> baRawBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> baIdxBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> gBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> rmsBuf;

    pipe.InitBuffer(kF32Buf, HALF_BT * KD * 4);
    pipe.InitBuffer(tmpABuf, HALF_BT * VD * 4);
    pipe.InitBuffer(tmpBBuf, HALF_BT * VD * 4);
    pipe.InitBuffer(tmpCBuf, 36 * VD * 4);
    pipe.InitBuffer(tmpBf16Buf, CHUNK_T * VD * 2);
    pipe.InitBuffer(rawBf16Buf, 36 * VD * 2);
    pipe.InitBuffer(qkF32Buf, HALF_BT * CHUNK_T * 4);
    pipe.InitBuffer(qkMaskBuf, HALF_BT * CHUNK_T * 4);
    pipe.InitBuffer(causalMaskBuf, HALF_BT * CHUNK_T * 4);
    pipe.InitBuffer(strictMaskBuf, HALF_BT * CHUNK_T * 4);
    pipe.InitBuffer(tril64Buf, CHUNK_T * CHUNK_T * 4);
    pipe.InitBuffer(eye32Buf, HALF_BT * HALF_BT * 4);
    pipe.InitBuffer(convWBuf, 20 * VD * 4);
    pipe.InitBuffer(baRawBuf, CHUNK_T * 64 * 2);
    pipe.InitBuffer(baIdxBuf, (MAX_GQA * 2 * CHUNK_T + HALF_BT) * 4);
    pipe.InitBuffer(gBuf, 1536 * 4);
    pipe.InitBuffer(rmsBuf, 512 * 4);

    auto kF32       = kF32Buf.Get<float>();
    auto tmpA       = tmpABuf.Get<float>();
    auto tmpB       = tmpBBuf.Get<float>();
    auto tmpC       = tmpCBuf.Get<float>();
    auto tmpBf16    = tmpBf16Buf.Get<bfloat16_t>();
    auto tmpBf16Hi  = tmpBf16[HALF_BT * VD];
    auto rawBf16    = rawBf16Buf.Get<bfloat16_t>();
    auto qkF32      = qkF32Buf.Get<float>();
    auto qkMask     = qkMaskBuf.Get<float>();
    auto causalMask = causalMaskBuf.Get<float>();
    auto strictMask = strictMaskBuf.Get<float>();
    auto tril64     = tril64Buf.Get<float>();
    auto eye32      = eye32Buf.Get<float>();
    auto convWAll   = convWBuf.Get<float>();
    auto baRaw      = baRawBuf.Get<bfloat16_t>();
    auto baIdx      = baIdxBuf.Get<uint32_t>();
    auto colIdx32   = baIdx[MAX_GQA * 2 * CHUNK_T];
    auto gAll       = gBuf.Get<float>();
    auto brcbBuf    = gAll[1024];
    auto rmsAll     = rmsBuf.Get<float>();
    auto rmsSum     = rmsAll[0];
    auto rmsBrcb    = rmsAll[32];

    const uint32_t aivIdx = AscendC::GetBlockIdx();
    const uint32_t aicId  = aivIdx / 2;
    const uint32_t subId  = AscendC::GetSubBlockIdx();
    const uint32_t aicNum = AscendC::GetBlockNum();
    const uint32_t rowOff = subId * HALF_BT;

    __gm__ uint8_t* scBase = mainBase + p.off_scratch + static_cast<int64_t>(aicId) * S1_WS_AIC_BYTES;

    AscendC::GlobalTensor<bfloat16_t> gQkvz, gBa, gConvW, gConvBias, gConvStateIn;
    AscendC::GlobalTensor<float> gALog, gDtBias, gWsKkt;
    AscendC::GlobalTensor<bfloat16_t> gWsKvb, gWsA64;

    gQkvz.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(mixed_qkvz_gm));
    gBa.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(mixed_ba_gm));
    gConvW.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(conv_w_t_gm));
    gConvBias.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(conv_bias_gm));
    gALog.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(a_log_gm));
    gDtBias.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dt_bias_gm));
    gConvStateIn.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(conv_state_in_gm));
    gWsKkt.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scBase + S1_OFF_KKT));
    gWsKvb.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(scBase + S1_OFF_KVB));
    gWsA64.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(scBase + S1_OFF_A64));

    AscendC::Duplicate(causalMask, 0.0f, HALF_BT * CHUNK_T);
    AscendC::Duplicate(strictMask, 0.0f, HALF_BT * CHUNK_T);
    AscendC::Duplicate(tril64, 0.0f, CHUNK_T * CHUNK_T);
    AscendC::Duplicate(eye32, 0.0f, HALF_BT * HALF_BT);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    {
        __ubuf__ float* pCm = reinterpret_cast<__ubuf__ float*>(causalMask.GetPhyAddr());
        __ubuf__ float* pSm = reinterpret_cast<__ubuf__ float*>(strictMask.GetPhyAddr());
        __ubuf__ float* pTr = reinterpret_cast<__ubuf__ float*>(tril64.GetPhyAddr());
        __ubuf__ float* pE3 = reinterpret_cast<__ubuf__ float*>(eye32.GetPhyAddr());
        __ubuf__ uint32_t* pC32 = reinterpret_cast<__ubuf__ uint32_t*>(colIdx32.GetPhyAddr());
        for (uint32_t lr = 0; lr < HALF_BT; ++lr) {
            uint32_t lim = rowOff + lr;
            __ubuf__ float* rC = pCm + lr * CHUNK_T;
            __ubuf__ float* rS = pSm + lr * CHUNK_T;
            for (uint32_t j = 0; j <= lim; ++j) rC[j] = 1.0f;
            for (uint32_t j = 0; j < lim; ++j)  rS[j] = 1.0f;
            pE3[lr * HALF_BT + lr] = 1.0f;
            pC32[lr] = lr * HALF_BT * 4u;
        }
        for (uint32_t r = 0; r < CHUNK_T; ++r) {
            __ubuf__ float* rT = pTr + r * CHUNK_T;
            for (uint32_t j = 0; j <= r; ++j) rT[j] = 1.0f;
        }
    }
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);

    float neg_exp_alog_all[32];
    float dt_b_all[32];
    {
        AscendC::DataCopy(gAll[0],  gALog,   32);
        AscendC::DataCopy(gAll[32], gDtBias, 32);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::Exp(gAll[0], gAll[0], 32);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        for (int32_t h = 0; h < p.H_v; ++h) {
            neg_exp_alog_all[h] = -gAll.GetValue(h);
            dt_b_all[h]         =  gAll.GetValue(32 + h);
        }
    }

    const int64_t qColBase = 0;
    const int64_t kColBase = static_cast<int64_t>(p.H_k) * KD;
    const int64_t vColBase = static_cast<int64_t>(2 * p.H_k) * KD;

    auto run_conv1d_silu_head = [&](int32_t seg_idx, int64_t col_off, int32_t bos,
                                    int32_t g_t0, int32_t valid_rows, int32_t slot,
                                    int32_t cs_in_idx, bool has_init) __aicore__ {
        int32_t my_rows = valid_rows - static_cast<int32_t>(rowOff);
        if (my_rows < 0) my_rows = 0;
        if (my_rows > static_cast<int32_t>(HALF_BT)) my_rows = static_cast<int32_t>(HALF_BT);
        if (my_rows == 0) {
            AscendC::Duplicate(tmpA, 0.0f, HALF_BT * VD);
            AscendC::PipeBarrier<PIPE_V>();
            return;
        }
        int32_t my_t0 = g_t0 + static_cast<int32_t>(rowOff);
        int32_t need_rows = my_rows + static_cast<int32_t>(CONV_HIST);

        int32_t first_src = my_t0 - static_cast<int32_t>(CONV_HIST);
        if (first_src >= bos) {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::DataCopyParams cpRaw;
            cpRaw.blockCount = static_cast<uint16_t>(need_rows);
            cpRaw.blockLen = (VD * 2) / 32;
            cpRaw.srcStride = static_cast<uint16_t>(((p.qkvz_stride - VD) * 2) / 32);
            cpRaw.dstStride = 0;
            AscendC::DataCopy(rawBf16, gQkvz[static_cast<int64_t>(first_src) * p.qkvz_stride + col_off], cpRaw);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::Cast(tmpC, rawBf16, AscendC::RoundMode::CAST_NONE, static_cast<uint32_t>(need_rows) * VD);
            AscendC::PipeBarrier<PIPE_V>();
        } else {
            AscendC::Duplicate(tmpC, 0.0f, static_cast<uint32_t>(need_rows) * VD);
            AscendC::PipeBarrier<PIPE_V>();
            int32_t n_hist = bos - first_src;
            if (has_init && slot > p.null_block_id) {
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                int32_t hist_start = static_cast<int32_t>(CONV_HIST) - n_hist;
                AscendC::DataCopyParams cpH;
                cpH.blockCount = static_cast<uint16_t>(n_hist);
                cpH.blockLen = (VD * 2) / 32;
                cpH.srcStride = static_cast<uint16_t>(((p.qkv_width - VD) * 2) / 32);
                cpH.dstStride = 0;
                int64_t csOff = static_cast<int64_t>(cs_in_idx) * p.conv_state_in_slot_stride +
                                static_cast<int64_t>(hist_start) * p.qkv_width + col_off;
                AscendC::DataCopy(rawBf16[0], gConvStateIn[csOff], cpH);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                AscendC::Cast(tmpC[0], rawBf16[0], AscendC::RoundMode::CAST_NONE, static_cast<uint32_t>(n_hist) * VD);
            }
            int32_t n_cur = need_rows - n_hist;
            if (n_cur > 0) {
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                AscendC::DataCopyParams cpCur;
                cpCur.blockCount = static_cast<uint16_t>(n_cur);
                cpCur.blockLen = (VD * 2) / 32;
                cpCur.srcStride = static_cast<uint16_t>(((p.qkvz_stride - VD) * 2) / 32);
                cpCur.dstStride = 0;
                AscendC::DataCopy(rawBf16[0], gQkvz[static_cast<int64_t>(bos) * p.qkvz_stride + col_off], cpCur);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                AscendC::Cast(tmpC[static_cast<uint32_t>(n_hist) * VD], rawBf16[0], AscendC::RoundMode::CAST_NONE, static_cast<uint32_t>(n_cur) * VD);
            }
            AscendC::PipeBarrier<PIPE_V>();
        }

        const uint32_t wBase = static_cast<uint32_t>(seg_idx) * 5 * VD;
        AscendC::BinaryRepeatParams w128(1, 1, 1, 16, 16, 0);
        AscendC::Mul(tmpA[0],  tmpC[0],  convWAll[wBase + 0],  64, static_cast<uint8_t>(my_rows), w128);
        AscendC::Mul(tmpA[64], tmpC[64], convWAll[wBase + 64], 64, static_cast<uint8_t>(my_rows), w128);
        AscendC::PipeBarrier<PIPE_V>();
        for (uint32_t tap = 1; tap < K_CONV; ++tap) {
            AscendC::Mul(tmpB[0],  tmpC[tap * VD + 0],  convWAll[wBase + tap * VD + 0],  64, static_cast<uint8_t>(my_rows), w128);
            AscendC::Mul(tmpB[64], tmpC[tap * VD + 64], convWAll[wBase + tap * VD + 64], 64, static_cast<uint8_t>(my_rows), w128);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(tmpA, tmpA, tmpB, static_cast<uint32_t>(my_rows) * VD);
            AscendC::PipeBarrier<PIPE_V>();
        }
        if (p.has_conv_bias) {
            AscendC::Add(tmpA[0],  tmpA[0],  convWAll[wBase + 4 * VD + 0],  64, static_cast<uint8_t>(my_rows), w128);
            AscendC::Add(tmpA[64], tmpA[64], convWAll[wBase + 4 * VD + 64], 64, static_cast<uint8_t>(my_rows), w128);
            AscendC::PipeBarrier<PIPE_V>();
        }
        const uint32_t elems = static_cast<uint32_t>(my_rows) * VD;
        AscendC::Muls(tmpB, tmpA, -1.0f, elems);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mins(tmpB, tmpB, 80.0f, elems);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Exp(tmpB, tmpB, elems);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(tmpB, tmpB, 1.0f, elems);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Reciprocal(tmpB, tmpB, elems);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(tmpA, tmpA, tmpB, elems);
        if (my_rows < static_cast<int32_t>(HALF_BT)) {
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Duplicate(tmpA[elems], 0.0f, (HALF_BT - static_cast<uint32_t>(my_rows)) * VD);
        }
        AscendC::PipeBarrier<PIPE_V>();
    };

    auto run_l2norm_32x128 = [&](int32_t my_rows) __aicore__ {
        if (my_rows <= 0) return;
        const uint32_t elems = static_cast<uint32_t>(my_rows) * VD;
        AscendC::Mul(tmpB, tmpA, tmpA, elems);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(tmpB[0], tmpB[0], tmpB[64], 64, static_cast<uint8_t>(my_rows),
                     AscendC::BinaryRepeatParams(1, 1, 1, 16, 16, 16));
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::WholeReduceSum<float>(rmsSum, tmpB, 64, static_cast<uint8_t>(my_rows), 1, 1, 16);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(rmsSum, rmsSum, p.l2_eps, HALF_BT);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Sqrt(rmsSum, rmsSum, HALF_BT);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Reciprocal(rmsSum, rmsSum, HALF_BT);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Brcb(rmsBrcb, rmsSum, 4, AscendC::BrcbRepeatParams(1, 8));
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::BinaryRepeatParams brcb128(1, 1, 0, 16, 16, 1);
        AscendC::Mul(tmpA[0],  tmpA[0],  rmsBrcb, 64, static_cast<uint8_t>(my_rows), brcb128);
        AscendC::Mul(tmpA[64], tmpA[64], rmsBrcb, 64, static_cast<uint8_t>(my_rows), brcb128);
        AscendC::PipeBarrier<PIPE_V>();
    };

    const int32_t t_start = (total_tasks * static_cast<int32_t>(aicId)) / static_cast<int32_t>(aicNum);
    const int32_t t_end   = (total_tasks * static_cast<int32_t>(aicId + 1)) / static_cast<int32_t>(aicNum);
    const int32_t n_my    = t_end - t_start;

    int32_t prev_ik = -1;
    for (int32_t ti = 0; ti < n_my; ++ti) {
        const int32_t task = t_start + ti;
        const int32_t i_k  = task / total_chunks;
        const int32_t c    = task % total_chunks;

        int32_t lo = 0, hi = p.B;
        while (lo + 1 < hi) {
            int32_t mid = (lo + hi) >> 1;
            if (seq_chunk_off[mid] <= c) lo = mid; else hi = mid;
        }
        const int32_t i_n = lo;
        const int32_t it  = c - seq_chunk_off[i_n];
        const int32_t bos = seq_bos[i_n];
        const int32_t st  = seq_len[i_n];
        const int32_t t0  = it * static_cast<int32_t>(CHUNK_T);
        const int32_t rem = st - t0;
        const int32_t valid_rows = (rem >= static_cast<int32_t>(CHUNK_T)) ? static_cast<int32_t>(CHUNK_T) : rem;
        const int32_t g_t0 = bos + t0;
        int32_t my_rows = valid_rows - static_cast<int32_t>(rowOff);
        if (my_rows < 0) my_rows = 0;
        if (my_rows > static_cast<int32_t>(HALF_BT)) my_rows = static_cast<int32_t>(HALF_BT);

        const int32_t slot = gSidx.GetValue(i_n);
        const bool has_init = (gHasInit.GetValue(i_n) != 0);
        const int32_t cs_in_idx = p.conv_in_by_seq ? i_n : slot;

        const int64_t qCol  = qColBase + static_cast<int64_t>(i_k) * KD;
        const int64_t kCol  = kColBase + static_cast<int64_t>(i_k) * KD;
        const int64_t vCol0 = vColBase + static_cast<int64_t>(i_k * gqa + 0) * VD;
        const int64_t vCol1 = vColBase + static_cast<int64_t>(i_k * gqa + (gqa > 1 ? 1 : 0)) * VD;

        if (i_k != prev_ik) {
            prev_ik = i_k;
            __ubuf__ uint32_t* pIdx = reinterpret_cast<__ubuf__ uint32_t*>(baIdx.GetPhyAddr());
            for (int32_t gq = 0; gq < gqa; ++gq) {
                uint32_t ih = static_cast<uint32_t>(i_k * gqa + gq);
                uint32_t base = static_cast<uint32_t>(gq) * 2 * CHUNK_T;
                for (uint32_t r = 0; r < CHUNK_T; ++r) {
                    pIdx[base + r]           = (r * static_cast<uint32_t>(p.ba_stride) + ih) * 4u;
                    pIdx[base + CHUNK_T + r] = (r * static_cast<uint32_t>(p.ba_stride) + static_cast<uint32_t>(p.H_v) + ih) * 4u;
                }
            }
            AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);

            const int64_t segCols[4] = {qCol, kCol, vCol0, vCol1};
            const int32_t nSegs = 2 + gqa;
            for (int32_t s = 0; s < nSegs; ++s) {
                for (uint32_t tap = 0; tap < K_CONV; ++tap) {
                    AscendC::DataCopy(rawBf16[tap * VD], gConvW[static_cast<int64_t>(tap) * p.qkv_width + segCols[s]], VD);
                }
                if (p.has_conv_bias) {
                    AscendC::DataCopy(rawBf16[K_CONV * VD], gConvBias[segCols[s]], VD);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                AscendC::Cast(convWAll[s * 5 * VD], rawBf16, AscendC::RoundMode::CAST_NONE,
                              static_cast<uint32_t>(p.has_conv_bias ? 5 : 4) * VD);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            }
        }

        const int64_t kqIdx = (static_cast<int64_t>(i_k) * p.C_stride + c) * CHUNK_T * KD;

        run_conv1d_silu_head(1, kCol, bos, g_t0, valid_rows, slot, cs_in_idx, has_init);
        run_l2norm_32x128(my_rows);
        AscendC::Adds(kF32, tmpA, 0.0f, HALF_BT * KD);
        AscendC::Cast(tmpBf16, tmpA, AscendC::RoundMode::CAST_RINT, HALF_BT * KD);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::DataCopy(gKbuf[kqIdx + rowOff * KD], tmpBf16, HALF_BT * KD);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);

        run_conv1d_silu_head(0, qCol, bos, g_t0, valid_rows, slot, cs_in_idx, has_init);
        run_l2norm_32x128(my_rows);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::Cast(tmpBf16, tmpA, AscendC::RoundMode::CAST_RINT, HALF_BT * KD);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::DataCopy(gQbuf[kqIdx + rowOff * KD], tmpBf16, HALF_BT * KD);
        AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(S1_FLAG_KQ_READY);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);

        // OVERLAP WITH AIC [K;Q]@K^T: Gating(0,1) + K_be[0] + V_b[0]!
        {
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::DataCopy(baRaw, gBa[static_cast<int64_t>(g_t0) * p.ba_stride],
                              static_cast<uint32_t>(valid_rows * p.ba_stride));
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::Cast(tmpC, baRaw, AscendC::RoundMode::CAST_NONE, static_cast<uint32_t>(valid_rows * p.ba_stride));
            AscendC::PipeBarrier<PIPE_V>();

            for (int32_t gq = 0; gq < gqa; ++gq) {
                const int32_t i_h = i_k * gqa + gq;
                const uint32_t gBase = static_cast<uint32_t>(gq) * 512;
                auto gCur     = gAll[gBase + 0];
                auto betaCur  = gAll[gBase + 64];
                auto expG     = gAll[gBase + 128];
                auto expDg    = gAll[gBase + 192];
                auto negG     = gAll[gBase + 256];
                auto betaExpG = gAll[gBase + 320];

                const uint32_t idxBase = static_cast<uint32_t>(gq) * 2 * CHUNK_T;
                AscendC::Gather(tmpA[0],  tmpC, baIdx[idxBase + 0],       0, CHUNK_T);
                AscendC::Gather(tmpA[64], tmpC, baIdx[idxBase + CHUNK_T], 0, CHUNK_T);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Adds(tmpA[64], tmpA[64], dt_b_all[i_h], CHUNK_T);
                AscendC::PipeBarrier<PIPE_V>();

                AscendC::Muls(betaCur, tmpA[0], -1.0f, CHUNK_T);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mins(betaCur, betaCur, 80.0f, CHUNK_T);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Exp(betaCur, betaCur, CHUNK_T);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Adds(betaCur, betaCur, 1.0f, CHUNK_T);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Reciprocal(betaCur, betaCur, CHUNK_T);

                AscendC::Abs(tmpB[0], tmpA[64], CHUNK_T);
                AscendC::Maxs(tmpA[128], tmpA[64], 0.0f, CHUNK_T);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Muls(tmpB[0], tmpB[0], -1.0f, CHUNK_T);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Exp(tmpB[0], tmpB[0], CHUNK_T);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Adds(tmpB[0], tmpB[0], 1.0f, CHUNK_T);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Ln(tmpB[0], tmpB[0], CHUNK_T);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(tmpB[0], tmpB[0], tmpA[128], CHUNK_T);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Muls(tmpB[0], tmpB[0], neg_exp_alog_all[i_h], CHUNK_T);
                AscendC::PipeBarrier<PIPE_V>();

                if (valid_rows < static_cast<int32_t>(CHUNK_T)) {
                    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                    __ubuf__ float* pGr = reinterpret_cast<__ubuf__ float*>(tmpB.GetPhyAddr());
                    __ubuf__ float* pBt = reinterpret_cast<__ubuf__ float*>(betaCur.GetPhyAddr());
                    for (int32_t r = valid_rows; r < static_cast<int32_t>(CHUNK_T); ++r) {
                        pGr[r] = 0.0f;
                        pBt[r] = 0.0f;
                    }
                    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
                }

                AscendC::Mul(tmpA, tril64, tmpB[0], CHUNK_T, CHUNK_T,
                             AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 0));
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::WholeReduceSum<float>(gCur, tmpA, CHUNK_T, CHUNK_T, 1, 1, 8);
                AscendC::PipeBarrier<PIPE_V>();

                AscendC::Exp(expG, gCur, CHUNK_T);
                AscendC::Muls(negG, gCur, -1.0f, CHUNK_T);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(betaExpG, betaCur, expG, CHUNK_T);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                float g_last = gCur.GetValue(valid_rows - 1);
                AscendC::Adds(expDg, negG, g_last, CHUNK_T);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mins(expDg, expDg, 0.0f, CHUNK_T);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Exp(expDg, expDg, CHUNK_T);
                AscendC::PipeBarrier<PIPE_V>();

                if (subId == 0) {
                    int64_t gmOff = (static_cast<int64_t>(i_h) * p.C_stride + c) * (2 * CHUNK_T);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
                    AscendC::DataCopy(gGmetaBuf[gmOff], expG, 2 * CHUNK_T);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
                }
            }
        }

        if (ti > 0) {
            AscendC::CrossCoreWaitFlag(S1_FLAG_SLOT_FREE);
        }
        {
            auto betaCur0  = gAll[64];
            auto betaExpG0 = gAll[320];
            AscendC::Brcb(rmsBrcb, betaExpG0[rowOff], 4, AscendC::BrcbRepeatParams(1, 8));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::BinaryRepeatParams brcb128(1, 1, 0, 16, 16, 1);
            AscendC::Mul(tmpA[0],  kF32[0],  rmsBrcb, 64, HALF_BT, brcb128);
            AscendC::Mul(tmpA[64], kF32[64], rmsBrcb, 64, HALF_BT, brcb128);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(tmpBf16, tmpA, AscendC::RoundMode::CAST_RINT, HALF_BT * KD);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::DataCopy(gWsKvb[rowOff * KD], tmpBf16, HALF_BT * KD);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);

            run_conv1d_silu_head(2, vCol0, bos, g_t0, valid_rows, slot, cs_in_idx, has_init);
            AscendC::Brcb(rmsBrcb, betaCur0[rowOff], 4, AscendC::BrcbRepeatParams(1, 8));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(tmpA[0],  tmpA[0],  rmsBrcb, 64, HALF_BT, brcb128);
            AscendC::Mul(tmpA[64], tmpA[64], rmsBrcb, 64, HALF_BT, brcb128);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::Cast(tmpBf16, tmpA, AscendC::RoundMode::CAST_RINT, HALF_BT * VD);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::DataCopy(gWsKvb[(CHUNK_T + rowOff) * VD], tmpBf16, HALF_BT * VD);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        }

        AscendC::CrossCoreWaitFlag(S1_FLAG_KKT_READY);

        for (int32_t gq = 0; gq < gqa; ++gq) {
            const int32_t i_h    = i_k * gqa + gq;
            const uint32_t gBase = static_cast<uint32_t>(gq) * 512;
            auto gCur     = gAll[gBase + 0];
            auto betaCur  = gAll[gBase + 64];
            auto negG     = gAll[gBase + 256];
            auto betaExpG = gAll[gBase + 320];
            const int64_t a64Off = static_cast<int64_t>(gq) * S1_WS_A64_ELEMS;
            const int64_t kvbOff = static_cast<int64_t>(gq) * S1_WS_KVB_ELEMS;
            const int64_t amIdx  = (static_cast<int64_t>(i_h) * p.C_stride + c) * CHUNK_T * CHUNK_T;

            AscendC::Brcb(brcbBuf, gCur[rowOff], 4, AscendC::BrcbRepeatParams(1, 8));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(qkMask, negG, brcbBuf, CHUNK_T, HALF_BT,
                         AscendC::BinaryRepeatParams(1, 1, 0, 8, 0, 1));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mins(qkMask, qkMask, 0.0f, HALF_BT * CHUNK_T);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Exp(qkMask, qkMask, HALF_BT * CHUNK_T);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(qkMask, qkMask, causalMask, HALF_BT * CHUNK_T);
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::DataCopy(qkF32, gWsKkt[(CHUNK_T + rowOff) * CHUNK_T], HALF_BT * CHUNK_T);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::Mul(qkF32, qkF32, qkMask, HALF_BT * CHUNK_T);
            if (my_rows < static_cast<int32_t>(HALF_BT)) {
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Duplicate(qkF32[my_rows * CHUNK_T], 0.0f, (HALF_BT - my_rows) * CHUNK_T);
            }
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(tmpBf16Hi, qkF32, AscendC::RoundMode::CAST_RINT, HALF_BT * CHUNK_T);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
            AscendC::DataCopy(gAmaskBuf[amIdx + rowOff * CHUNK_T], tmpBf16Hi, HALF_BT * CHUNK_T);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);

            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::DataCopy(qkF32, gWsKkt[rowOff * CHUNK_T], HALF_BT * CHUNK_T);
            if (gq == gqa - 1 && ti + 1 < n_my) {
                AscendC::CrossCoreSetFlag<0x2, PIPE_MTE2>(S1_FLAG_KKT_DONE);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

            AscendC::Mul(qkF32, qkF32, qkMask, HALF_BT * CHUNK_T);
            AscendC::Muls(tmpA[0], betaCur[rowOff], -1.0f, HALF_BT);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(qkF32, qkF32, strictMask, HALF_BT * CHUNK_T);
            AscendC::Brcb(rmsBrcb, tmpA[0], 4, AscendC::BrcbRepeatParams(1, 8));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(qkF32, qkF32, rmsBrcb, CHUNK_T, HALF_BT,
                         AscendC::BinaryRepeatParams(1, 1, 0, 8, 8, 1));
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::Adds(tmpA, qkF32[rowOff], 0.0f, HALF_BT, HALF_BT, AscendC::UnaryRepeatParams(1, 1, 4, 8));
            AscendC::PipeBarrier<PIPE_V>();
            for (uint32_t k = 1; k < HALF_BT - 1; ++k) {
                uint32_t nRows = (HALF_BT - 1) - k;
                AscendC::Gather(rmsSum, tmpA, colIdx32, k * 4, HALF_BT);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Brcb(rmsBrcb, rmsSum, 4, AscendC::BrcbRepeatParams(1, 8));
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(tmpB, tmpA[k * HALF_BT], rmsBrcb[(k + 1) * 8], HALF_BT, static_cast<uint8_t>(nRows),
                             AscendC::BinaryRepeatParams(1, 1, 0, 4, 0, 1));
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(tmpA[(k + 1) * HALF_BT], tmpA[(k + 1) * HALF_BT], tmpB, nRows * HALF_BT);
                AscendC::PipeBarrier<PIPE_V>();
            }
            AscendC::Add(tmpA, tmpA, eye32, HALF_BT * HALF_BT);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Adds(qkF32[rowOff], tmpA, 0.0f, HALF_BT, HALF_BT, AscendC::UnaryRepeatParams(1, 1, 8, 4));
            AscendC::PipeBarrier<PIPE_V>();

            if (gq > 0 && ti > 0) {
                AscendC::CrossCoreWaitFlag(S1_FLAG_SLOT_FREE);
            }
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
            AscendC::Cast(tmpBf16, qkF32, AscendC::RoundMode::CAST_RINT, HALF_BT * CHUNK_T);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::DataCopy(gWsA64[a64Off + rowOff * CHUNK_T], tmpBf16, HALF_BT * CHUNK_T);
            if (gq == 0) {
                AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(S1_FLAG_A32_READY);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            } else {
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                AscendC::Brcb(rmsBrcb, betaExpG[rowOff], 4, AscendC::BrcbRepeatParams(1, 8));
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::BinaryRepeatParams brcb128(1, 1, 0, 16, 16, 1);
                AscendC::Mul(tmpA[0],  kF32[0],  rmsBrcb, 64, HALF_BT, brcb128);
                AscendC::Mul(tmpA[64], kF32[64], rmsBrcb, 64, HALF_BT, brcb128);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                AscendC::Cast(tmpBf16, tmpA, AscendC::RoundMode::CAST_RINT, HALF_BT * KD);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::DataCopy(gWsKvb[kvbOff + rowOff * KD], tmpBf16, HALF_BT * KD);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);

                run_conv1d_silu_head(3, vCol1, bos, g_t0, valid_rows, slot, cs_in_idx, has_init);
                AscendC::Brcb(rmsBrcb, betaCur[rowOff], 4, AscendC::BrcbRepeatParams(1, 8));
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(tmpA[0],  tmpA[0],  rmsBrcb, 64, HALF_BT, brcb128);
                AscendC::Mul(tmpA[64], tmpA[64], rmsBrcb, 64, HALF_BT, brcb128);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                AscendC::Cast(tmpBf16, tmpA, AscendC::RoundMode::CAST_RINT, HALF_BT * VD);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::DataCopy(gWsKvb[kvbOff + (CHUNK_T + rowOff) * VD], tmpBf16, HALF_BT * VD);
                AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(S1_FLAG_A32_READY);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            }
        }
    }
    AscendC::PipeBarrier<PIPE_ALL>();
#endif
}

// =========================================================================
// KERNEL 2: Stage-2 FUSED H-RECURRENCE + OVERLAPPED O_INTRA + RMSNORMGATED (2-Launch V6.2!)
//   - AIC: 3 Mmads/chunk: [W;Q]@H -> K^T@V_new_s -> A_mask@V_new (double-buffered gWsWqh/gWsOi!)
//   - AIV: subId=0,1 split rows 0..31 / 32..63 for V/O/RMSNorm & K-rows 0..63 / 64..127 for H!
//          Zero extra 128MB HBM round-trip; RMSNormGated overlaps 100% with next chunk's [W;Q]@H!
// =========================================================================
extern "C" __global__ __aicore__ void gdn_v62_stage2_recurrence_kernel(
    GM_ADDR mixed_qkvz_gm,
    GM_ADDR norm_w_gm,
    GM_ADDR conv_state_in_gm,
    GM_ADDR conv_state_out_gm,
    GM_ADDR ssm_state_gm,
    GM_ADDR cu_seqlens_gm,
    GM_ADDR state_indices_gm,
    GM_ADDR has_init_state_gm,
    GM_ADDR out_gm,
    GdnMegaPrefillV62Params p)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    if (p.ffts_addr != 0) {
        AscendC::SetSyncBaseAddr(p.ffts_addr);
    }

    AscendC::GlobalTensor<int32_t> gCuSeq, gSidx, gHasInit;
    gCuSeq.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(cu_seqlens_gm));
    gSidx.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(state_indices_gm));
    gHasInit.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(has_init_state_gm));

    int32_t seq_chunk_off[MAX_B + 1];
    int32_t seq_bos[MAX_B];
    int32_t seq_len[MAX_B];
    int32_t total_chunks = 0;
    seq_chunk_off[0] = 0;
    for (int32_t b = 0; b < p.B; ++b) {
        int32_t bos = gCuSeq.GetValue(b);
        int32_t eos = gCuSeq.GetValue(b + 1);
        int32_t len = eos - bos;
        seq_bos[b] = bos;
        seq_len[b] = len;
        int32_t nc = (len > 0) ? ((len + static_cast<int32_t>(CHUNK_T) - 1) / static_cast<int32_t>(CHUNK_T)) : 0;
        total_chunks += nc;
        seq_chunk_off[b + 1] = total_chunks;
    }
    if (total_chunks <= 0) return;

    const int32_t gqa = p.H_v / p.H_k;
    const int32_t num_tasks = p.B * p.H_v;

    __gm__ uint8_t* mainBase = reinterpret_cast<__gm__ uint8_t*>(p.ws_addr);
    AscendC::GlobalTensor<bfloat16_t> gKbuf, gQbuf, gWbuf, gUbuf, gAmaskBuf;
    AscendC::GlobalTensor<float> gGmetaBuf;
    gKbuf.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(mainBase + p.off_K));
    gQbuf.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(mainBase + p.off_Q));
    gWbuf.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(mainBase + p.off_W));
    gUbuf.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(mainBase + p.off_U));
    gAmaskBuf.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(mainBase + p.off_Amask));
    gGmetaBuf.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(mainBase + p.off_Gmeta));

#ifdef __DAV_C220_CUBE__
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::A1> l1WQBuf;  // 128 x 128 bf16 = 32 KB ([W; Q])
    AscendC::TBuf<AscendC::TPosition::B1> l1HBuf;   // 128 x 128 bf16 = 32 KB
    AscendC::TBuf<AscendC::TPosition::A1> l1KBuf;   //  64 x 128 bf16 = 16 KB
    AscendC::TBuf<AscendC::TPosition::A1> l1AmBuf;  //  64 x  64 bf16 =  8 KB
    AscendC::TBuf<AscendC::TPosition::B1> l1VsBuf;  //  64 x 128 bf16 = 16 KB
    AscendC::TBuf<AscendC::TPosition::B1> l1VnBuf;  //  64 x 128 bf16 = 16 KB
    AscendC::TBuf<AscendC::TPosition::A2> l0ABuf;   // 128 x 128 bf16 = 32 KB
    AscendC::TBuf<AscendC::TPosition::B2> l0BBuf;   // 128 x 128 bf16 = 32 KB
    AscendC::TBuf<AscendC::TPosition::CO1> l0CBuf;  // 128 x 128 fp32 = 64 KB

    pipe.InitBuffer(l1WQBuf, 128 * KD * 2);
    pipe.InitBuffer(l1HBuf,  KD * VD * 2);
    pipe.InitBuffer(l1KBuf,  CHUNK_T * KD * 2);
    pipe.InitBuffer(l1AmBuf, CHUNK_T * CHUNK_T * 2);
    pipe.InitBuffer(l1VsBuf, CHUNK_T * VD * 2);
    pipe.InitBuffer(l1VnBuf, CHUNK_T * VD * 2);
    pipe.InitBuffer(l0ABuf,  128 * KD * 2);
    pipe.InitBuffer(l0BBuf,  128 * VD * 2);
    pipe.InitBuffer(l0CBuf,  128 * VD * 4);

    auto l1WQ = l1WQBuf.Get<bfloat16_t>();
    auto l1H  = l1HBuf.Get<bfloat16_t>();
    auto l1K  = l1KBuf.Get<bfloat16_t>();
    auto l1Am = l1AmBuf.Get<bfloat16_t>();
    auto l1Vs = l1VsBuf.Get<bfloat16_t>();
    auto l1Vn = l1VnBuf.Get<bfloat16_t>();
    auto l0A  = l0ABuf.Get<bfloat16_t>();
    auto l0B  = l0BBuf.Get<bfloat16_t>();
    auto l0C  = l0CBuf.Get<float>();

    const uint32_t aicId  = AscendC::GetBlockIdx();
    const uint32_t aicNum = AscendC::GetBlockNum();
    __gm__ uint8_t* scBase = mainBase + p.off_scratch + static_cast<int64_t>(aicId) * S2_WS_AIC_BYTES;

    AscendC::GlobalTensor<bfloat16_t> gWsH, gWsVnewS, gWsVnew;
    AscendC::GlobalTensor<float> gWsWqh, gWsHd, gWsOi;
    gWsH.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(scBase + S2_OFF_H));
    gWsWqh.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scBase + S2_OFF_WQH));
    gWsVnewS.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(scBase + S2_OFF_VNEW_S));
    gWsVnew.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(scBase + S2_OFF_VNEW));
    gWsHd.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scBase + S2_OFF_HD));
    gWsOi.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scBase + S2_OFF_OI));

    for (int32_t task = static_cast<int32_t>(aicId); task < num_tasks; task += static_cast<int32_t>(aicNum)) {
        const int32_t i_n = task / p.H_v;
        const int32_t i_h = task % p.H_v;
        const int32_t i_k = i_h / gqa;
        const int32_t st  = seq_len[i_n];
        if (st <= 0) continue;
        const int32_t NT = (st + static_cast<int32_t>(CHUNK_T) - 1) / static_cast<int32_t>(CHUNK_T);
        const int32_t c0 = seq_chunk_off[i_n];

        for (int32_t it = 0; it < NT; ++it) {
            const int32_t c     = c0 + it;
            const int64_t sl    = static_cast<int64_t>(it & 1);
            const int64_t kqIdx = (static_cast<int64_t>(i_k) * p.C_stride + c) * CHUNK_T * KD;
            const int64_t hvIdx = (static_cast<int64_t>(i_h) * p.C_stride + c) * CHUNK_T * KD;
            const int64_t amIdx = (static_cast<int64_t>(i_h) * p.C_stride + c) * CHUNK_T * CHUNK_T;

            // Preload W, Q, K, Amask while waiting for H_READY!
            {
                AscendC::Nd2NzParams ndWQ{1, CHUNK_T, KD, 0, KD, 128, 1, 0};
                AscendC::DataCopy(l1WQ[0],            gWbuf[hvIdx],   ndWQ);
                AscendC::DataCopy(l1WQ[CHUNK_T * 16], gQbuf[kqIdx],   ndWQ);
                AscendC::Nd2NzParams ndK{1, CHUNK_T, KD, 0, KD, CHUNK_T, 1, 0};
                AscendC::DataCopy(l1K,                gKbuf[kqIdx],   ndK);
                AscendC::Nd2NzParams ndAm{1, CHUNK_T, CHUNK_T, 0, CHUNK_T, CHUNK_T, 1, 0};
                AscendC::DataCopy(l1Am,               gAmaskBuf[amIdx], ndAm);
            }
            AscendC::CrossCoreWaitFlag(S2_FLAG_H_READY);
            {
                AscendC::Nd2NzParams ndH{1, KD, VD, 0, VD, KD, 1, 0};
                AscendC::DataCopy(l1H, gWsH, ndH);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID0);

            // 1) SINGLE MMAD: [W; Q] (128x128) @ H (128x128) -> gWsWqh[sl] -> WAKE AIV!
            {
                AscendC::LoadData2DParams ldA{0, KD / 16, 128 / 16, 0, 0, false, 0};
                for (uint32_t mi = 0; mi < 128 / 16; ++mi) {
                    AscendC::LoadData(l0A[mi * 16 * KD], l1WQ[mi * 16 * 16], ldA);
                }
                AscendC::LoadData2DParams ldB{0, VD / 16, KD / 16, 0, 0, true, 0};
                for (uint32_t ki = 0; ki < KD / 16; ++ki) {
                    AscendC::LoadData(l0B[ki * 16 * VD], l1H[ki * 16 * 16], ldB);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);
                AscendC::MmadParams mm;
                mm.m = 128; mm.n = VD; mm.k = KD; mm.cmatrixInitVal = true;
                AscendC::Mmad(l0C, l0A, l0B, mm);
                AscendC::SetFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
                AscendC::PipeBarrier<PIPE_ALL>();

                AscendC::FixpipeParamsV220 fp;
                fp.mSize = 128; fp.nSize = VD; fp.srcStride = 128; fp.dstStride = VD;
                fp.quantPre = QuantMode_t::NoQuant; fp.reluEn = false; fp.unitFlag = 0;
                AscendC::Fixpipe<float, float, AscendC::CFG_ROW_MAJOR>(gWsWqh[sl * S2_WS_WQH_ELEMS], l0C, fp);
                AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(S2_FLAG_WQH_READY);
                AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID0);
            }

            // 2) Preload K^T -> l0A, wait V_new_s & V_new -> H_delta = K^T @ V_new_s -> gWsHd!
            {
                AscendC::LoadData2DParams ldKtA{0, CHUNK_T / 16, 1, 0, 0, true, 0};
                for (uint32_t mi = 0; mi < KD / 16; ++mi) {
                    AscendC::LoadData(l0A[mi * 16 * CHUNK_T], l1K[mi * CHUNK_T * 16], ldKtA);
                }
            }
            AscendC::CrossCoreWaitFlag(S2_FLAG_VNEW_S_READY);
            {
                AscendC::Nd2NzParams ndV{1, CHUNK_T, VD, 0, VD, CHUNK_T, 1, 0};
                AscendC::DataCopy(l1Vs, gWsVnewS, ndV);
                AscendC::DataCopy(l1Vn, gWsVnew,  ndV);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID1);
            {
                AscendC::LoadData2DParams ldVs{0, VD / 16, CHUNK_T / 16, 0, 0, true, 0};
                for (uint32_t ki = 0; ki < CHUNK_T / 16; ++ki) {
                    AscendC::LoadData(l0B[ki * 16 * VD], l1Vs[ki * 16 * 16], ldVs);
                }
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
            {
                AscendC::MmadParams mm;
                mm.m = KD; mm.n = VD; mm.k = CHUNK_T; mm.cmatrixInitVal = true;
                AscendC::Mmad(l0C, l0A, l0B, mm);
            }
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
            AscendC::PipeBarrier<PIPE_ALL>();
            {
                AscendC::FixpipeParamsV220 fp;
                fp.mSize = KD; fp.nSize = VD; fp.srcStride = KD; fp.dstStride = VD;
                fp.quantPre = QuantMode_t::NoQuant; fp.reluEn = false; fp.unitFlag = 0;
                AscendC::Fixpipe<float, float, AscendC::CFG_ROW_MAJOR>(gWsHd, l0C, fp);
            }
            AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(S2_FLAG_HD_READY);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID0);

            // 3) IMMEDIATELY run O_intra = A_mask @ V_new -> gWsOi[sl] (overlaps AIV H update & publish!)
            {
                AscendC::LoadData2DParams ldAm{0, CHUNK_T / 16, CHUNK_T / 16, 0, 0, false, 0};
                for (uint32_t mi = 0; mi < CHUNK_T / 16; ++mi) {
                    AscendC::LoadData(l0A[mi * 16 * CHUNK_T], l1Am[mi * 16 * 16], ldAm);
                }
                AscendC::LoadData2DParams ldVn{0, VD / 16, CHUNK_T / 16, 0, 0, true, 0};
                for (uint32_t ki = 0; ki < CHUNK_T / 16; ++ki) {
                    AscendC::LoadData(l0B[ki * 16 * VD], l1Vn[ki * 16 * 16], ldVn);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
                AscendC::MmadParams mm;
                mm.m = CHUNK_T; mm.n = VD; mm.k = CHUNK_T; mm.cmatrixInitVal = true;
                AscendC::Mmad(l0C, l0A, l0B, mm);
                AscendC::SetFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
                AscendC::PipeBarrier<PIPE_ALL>();

                AscendC::FixpipeParamsV220 fp;
                fp.mSize = CHUNK_T; fp.nSize = VD; fp.srcStride = CHUNK_T; fp.dstStride = VD;
                fp.quantPre = QuantMode_t::NoQuant; fp.reluEn = false; fp.unitFlag = 0;
                AscendC::Fixpipe<float, float, AscendC::CFG_ROW_MAJOR>(gWsOi[sl * S2_WS_OI_ELEMS], l0C, fp);
                AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(S2_FLAG_OI_READY);
                AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID0);
            }
        }
    }
    AscendC::PipeBarrier<PIPE_ALL>();
#endif

#ifdef __DAV_C220_VEC__
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> hFp32Buf;   // 64 x 128 fp32 = 32 KB (K-rows 0..63 or 64..127!)
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpABuf;    // 32 x 128 fp32 = 16 KB
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpBBuf;    // 32 x 128 fp32 = 16 KB
    AscendC::TBuf<AscendC::TPosition::VECCALC> qhF32Buf;   // 32 x 128 fp32 = 16 KB
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpBf16Buf; // 64 x 128 bf16 = 16 KB
    AscendC::TBuf<AscendC::TPosition::VECCALC> zBf16Buf;   // 32 x 128 bf16 =  8 KB
    AscendC::TBuf<AscendC::TPosition::VECCALC> rawBf16Buf; // 32 x 128 bf16 =  8 KB
    AscendC::TBuf<AscendC::TPosition::VECCALC> gBuf;       // 640 fp32 = 2.5 KB
    AscendC::TBuf<AscendC::TPosition::VECCALC> normWBuf;   // 128 fp32 = 0.5 KB
    AscendC::TBuf<AscendC::TPosition::VECCALC> rmsBuf;     // 512 fp32 = 2.0 KB

    pipe.InitBuffer(hFp32Buf,   64 * VD * 4);
    pipe.InitBuffer(tmpABuf,    HALF_BT * VD * 4);
    pipe.InitBuffer(tmpBBuf,    HALF_BT * VD * 4);
    pipe.InitBuffer(qhF32Buf,   HALF_BT * VD * 4);
    pipe.InitBuffer(tmpBf16Buf, 64 * VD * 2);
    pipe.InitBuffer(zBf16Buf,   HALF_BT * VD * 2);
    pipe.InitBuffer(rawBf16Buf, HALF_BT * VD * 2);
    pipe.InitBuffer(gBuf,       640 * 4);
    pipe.InitBuffer(normWBuf,   VD * 4);
    pipe.InitBuffer(rmsBuf,     512 * 4);

    auto hFp32     = hFp32Buf.Get<float>();
    auto tmpA      = tmpABuf.Get<float>();
    auto tmpB      = tmpBBuf.Get<float>();
    auto qhF32     = qhF32Buf.Get<float>();
    auto tmpBf16   = tmpBf16Buf.Get<bfloat16_t>();
    auto tmpBf16Hi = tmpBf16[HALF_BT * VD];
    auto zBf16     = zBf16Buf.Get<bfloat16_t>();
    auto rawBf16   = rawBf16Buf.Get<bfloat16_t>();
    auto gAll      = gBuf.Get<float>();
    auto expG      = gAll[0];
    auto expDg     = gAll[64];
    auto brcbBuf   = gAll[128];
    auto normWF32  = normWBuf.Get<float>();
    auto rmsAll    = rmsBuf.Get<float>();
    auto rmsSum    = rmsAll[0];
    auto rmsBrcb   = rmsAll[32];

    const uint32_t aivIdx  = AscendC::GetBlockIdx();
    const uint32_t aicId   = aivIdx / 2;
    const uint32_t subId   = AscendC::GetSubBlockIdx();
    const uint32_t aicNum  = AscendC::GetBlockNum();
    const uint32_t rowOff  = subId * HALF_BT; // 0 or 32 (for 64-row chunks)
    const uint32_t hRowOff = subId * 64;      // 0 or 64 (for 128-row H!)

    __gm__ uint8_t* scBase = mainBase + p.off_scratch + static_cast<int64_t>(aicId) * S2_WS_AIC_BYTES;

    AscendC::GlobalTensor<bfloat16_t> gQkvz, gNormW, gConvStateIn, gConvStateOut, gSsmBf16, gOut;
    AscendC::GlobalTensor<float> gSsmFp32;
    AscendC::GlobalTensor<bfloat16_t> gWsH, gWsVnewS, gWsVnew;
    AscendC::GlobalTensor<float> gWsWqh, gWsHd, gWsOi;

    gQkvz.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(mixed_qkvz_gm));
    gNormW.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(norm_w_gm));
    gConvStateIn.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(conv_state_in_gm));
    gConvStateOut.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(conv_state_out_gm));
    gSsmBf16.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(ssm_state_gm));
    gSsmFp32.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ssm_state_gm));
    gOut.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out_gm));

    gWsH.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(scBase + S2_OFF_H));
    gWsWqh.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scBase + S2_OFF_WQH));
    gWsVnewS.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(scBase + S2_OFF_VNEW_S));
    gWsVnew.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(scBase + S2_OFF_VNEW));
    gWsHd.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scBase + S2_OFF_HD));
    gWsOi.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scBase + S2_OFF_OI));

    const int64_t qColBase   = 0;
    const int64_t kColBase   = static_cast<int64_t>(p.H_k) * KD;
    const int64_t vColBase   = static_cast<int64_t>(2 * p.H_k) * KD;
    const int64_t zColBase   = static_cast<int64_t>(p.qkv_width);
    const int64_t out_stride = static_cast<int64_t>(p.H_v) * VD;
    AscendC::BinaryRepeatParams brcb128(1, 1, 0, 16, 16, 1);
    AscendC::BinaryRepeatParams w128(1, 1, 1, 16, 16, 0);

    int32_t prev_ih = -1;
    for (int32_t task = static_cast<int32_t>(aicId); task < num_tasks; task += static_cast<int32_t>(aicNum)) {
        const int32_t i_n = task / p.H_v;
        const int32_t i_h = task % p.H_v;
        const int32_t i_k = i_h / gqa;
        const int32_t bos = seq_bos[i_n];
        const int32_t st  = seq_len[i_n];
        if (st <= 0) continue;
        const int32_t eos = bos + st;
        const int32_t NT  = (st + static_cast<int32_t>(CHUNK_T) - 1) / static_cast<int32_t>(CHUNK_T);
        const int32_t c0  = seq_chunk_off[i_n];
        const int32_t slot = gSidx.GetValue(i_n);
        const bool has_init = (gHasInit.GetValue(i_n) != 0);
        const int32_t cs_in_idx = p.conv_in_by_seq ? i_n : slot;

        if (p.use_gated_norm && (prev_ih < 0 || (p.norm_w_per_head && i_h != prev_ih))) {
            int64_t nwOff = p.norm_w_per_head ? (static_cast<int64_t>(i_h) * VD) : 0;
            AscendC::DataCopy(rawBf16, gNormW[nwOff], VD);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::Cast(normWF32, rawBf16, AscendC::RoundMode::CAST_NONE, VD);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        }
        prev_ih = i_h;

        // Init H [64 x 128] (K-rows hRowOff .. hRowOff+63)
        if (has_init && slot > p.null_block_id) {
            if (p.ssm_is_vk) {
                int64_t ssmVkOff = static_cast<int64_t>(slot) * p.ssm_state_slot_stride +
                                   static_cast<int64_t>(i_h) * VD * KD + hRowOff;
                if (p.ssm_is_bf16) {
                    AscendC::DataCopyParams cpVk{VD, (64 * 2) / 32, (64 * 2) / 32, 0};
                    AscendC::DataCopy(tmpBf16, gSsmBf16[ssmVkOff], cpVk);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
                    __ubuf__ uint16_t* pSrc = reinterpret_cast<__ubuf__ uint16_t*>(tmpBf16.GetPhyAddr());
                    __ubuf__ uint16_t* pDst = reinterpret_cast<__ubuf__ uint16_t*>(tmpA.GetPhyAddr());
                    for (uint32_t v = 0; v < VD; ++v) {
                        __ubuf__ uint16_t* rowSrc = pSrc + v * 64;
                        for (uint32_t k = 0; k < 64; ++k) pDst[k * VD + v] = rowSrc[k];
                    }
                    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
                    AscendC::Cast(hFp32, tmpA.ReinterpretCast<bfloat16_t>(), AscendC::RoundMode::CAST_NONE, 64 * VD);
                    AscendC::PipeBarrier<PIPE_V>();
                } else {
                    __ubuf__ float* pDst = reinterpret_cast<__ubuf__ float*>(hFp32.GetPhyAddr());
                    AscendC::DataCopyParams cpVk{64, (64 * 4) / 32, (64 * 4) / 32, 0};
                    for (uint32_t vh = 0; vh < 2; ++vh) {
                        AscendC::DataCopy(tmpA, gSsmFp32[ssmVkOff + static_cast<int64_t>(vh * 64) * KD], cpVk);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
                        __ubuf__ float* pSrc = reinterpret_cast<__ubuf__ float*>(tmpA.GetPhyAddr());
                        for (uint32_t lv = 0; lv < 64; ++lv) {
                            __ubuf__ float* rowSrc = pSrc + lv * 64;
                            uint32_t v = vh * 64 + lv;
                            for (uint32_t k = 0; k < 64; ++k) pDst[k * VD + v] = rowSrc[k];
                        }
                        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
                }
            } else {
                int64_t ssmOff = static_cast<int64_t>(slot) * p.ssm_state_slot_stride +
                                 static_cast<int64_t>(i_h) * KD * VD + static_cast<int64_t>(hRowOff) * VD;
                if (p.ssm_is_bf16) {
                    AscendC::DataCopy(tmpBf16, gSsmBf16[ssmOff], 64 * VD);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                    AscendC::Cast(hFp32, tmpBf16, AscendC::RoundMode::CAST_NONE, 64 * VD);
                    AscendC::PipeBarrier<PIPE_V>();
                } else {
                    AscendC::DataCopy(hFp32, gSsmFp32[ssmOff], 64 * VD);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                }
            }
        } else {
            AscendC::Duplicate(hFp32, 0.0f, 64 * VD);
            AscendC::PipeBarrier<PIPE_V>();
        }

        // Publish initial H immediately!
        AscendC::Cast(tmpBf16, hFp32, AscendC::RoundMode::CAST_RINT, 64 * VD);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::DataCopy(gWsH[static_cast<int64_t>(hRowOff) * VD], tmpBf16, 64 * VD);
        AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(S2_FLAG_H_READY);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);

        for (int32_t it = 0; it < NT; ++it) {
            const int32_t c     = c0 + it;
            const int64_t sl    = static_cast<int64_t>(it & 1);
            const int64_t hvIdx = (static_cast<int64_t>(i_h) * p.C_stride + c) * CHUNK_T * VD;
            const int64_t gmOff = (static_cast<int64_t>(i_h) * p.C_stride + c) * (2 * CHUNK_T);

            const int32_t t0 = it * static_cast<int32_t>(CHUNK_T);
            const int32_t rem = st - t0;
            const int32_t valid_rows = (rem >= static_cast<int32_t>(CHUNK_T)) ? static_cast<int32_t>(CHUNK_T) : rem;
            const int32_t g_t0 = bos + t0;
            int32_t my_rows = valid_rows - static_cast<int32_t>(rowOff);
            if (my_rows < 0) my_rows = 0;
            if (my_rows > static_cast<int32_t>(HALF_BT)) my_rows = static_cast<int32_t>(HALF_BT);

            // 1) While AIC runs [W;Q]@H: load Gmeta + U[rowOff] + Z[rowOff]!
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::DataCopy(expG,    gGmetaBuf[gmOff],           2 * CHUNK_T);
            AscendC::DataCopy(rawBf16, gUbuf[hvIdx + rowOff * VD], HALF_BT * VD);
            if (p.use_gated_norm && my_rows > 0) {
                AscendC::DataCopyParams cpZ;
                cpZ.blockCount = static_cast<uint16_t>(my_rows);
                cpZ.blockLen = (VD * 2) / 32;
                cpZ.srcStride = static_cast<uint16_t>(((p.qkvz_stride - VD) * 2) / 32);
                cpZ.dstStride = 0;
                int64_t zOff = static_cast<int64_t>(g_t0 + static_cast<int32_t>(rowOff)) * p.qkvz_stride +
                               zColBase + static_cast<int64_t>(i_h) * VD;
                AscendC::DataCopy(zBf16, gQkvz[zOff], cpZ);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

            AscendC::Cast(tmpB, rawBf16, AscendC::RoundMode::CAST_NONE, HALF_BT * VD);
            AscendC::Brcb(brcbBuf, expDg[rowOff], 4, AscendC::BrcbRepeatParams(1, 8));
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
            float exp_glast = expG.GetValue(valid_rows - 1);

            // 2) Wait [W;Q]@H -> compute V_new & V_new_s -> publish BOTH -> wake AIC for K^T@V_new_s + A_mask@V_new!
            AscendC::CrossCoreWaitFlag(S2_FLAG_WQH_READY);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::DataCopy(tmpA,  gWsWqh[sl * S2_WS_WQH_ELEMS + rowOff * VD],                 HALF_BT * VD);
            AscendC::DataCopy(qhF32, gWsWqh[sl * S2_WS_WQH_ELEMS + (CHUNK_T + rowOff) * VD],     HALF_BT * VD);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

            AscendC::Sub(tmpB, tmpB, tmpA, HALF_BT * VD); // V_new
            AscendC::PipeBarrier<PIPE_V>();
            if (my_rows < static_cast<int32_t>(HALF_BT)) {
                AscendC::Duplicate(tmpB[my_rows * VD], 0.0f, (HALF_BT - static_cast<uint32_t>(my_rows)) * VD);
                AscendC::PipeBarrier<PIPE_V>();
            }
            AscendC::Mul(tmpA[0],  tmpB[0],  brcbBuf, 64, HALF_BT, brcb128);
            AscendC::Mul(tmpA[64], tmpB[64], brcbBuf, 64, HALF_BT, brcb128);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(tmpBf16,   tmpA, AscendC::RoundMode::CAST_RINT, HALF_BT * VD);
            AscendC::Cast(tmpBf16Hi, tmpB, AscendC::RoundMode::CAST_RINT, HALF_BT * VD);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::DataCopy(gWsVnewS[rowOff * VD], tmpBf16,   HALF_BT * VD);
            AscendC::DataCopy(gWsVnew[rowOff * VD],  tmpBf16Hi, HALF_BT * VD);
            AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(S2_FLAG_VNEW_S_READY);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);

            // 3) While AIC runs K^T@V_new_s: scale hFp32 *= exp_glast AND scale qhF32 *= expG[rowOff]!
            AscendC::Muls(hFp32, hFp32, exp_glast, 64 * VD);
            AscendC::Brcb(brcbBuf, expG[rowOff], 4, AscendC::BrcbRepeatParams(1, 8));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(qhF32[0],  qhF32[0],  brcbBuf, 64, HALF_BT, brcb128);
            AscendC::Mul(qhF32[64], qhF32[64], brcbBuf, 64, HALF_BT, brcb128);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);

            // 4) Wait H_delta -> update H -> publish H_{it+1} IMMEDIATELY (overlaps AIC A_mask@V_new!)
            AscendC::CrossCoreWaitFlag(S2_FLAG_HD_READY);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::DataCopy(tmpA, gWsHd[static_cast<int64_t>(hRowOff) * VD],            HALF_BT * VD);
            AscendC::DataCopy(tmpB, gWsHd[static_cast<int64_t>(hRowOff + HALF_BT) * VD],  HALF_BT * VD);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::Add(hFp32[0],            hFp32[0],            tmpA, HALF_BT * VD);
            AscendC::Add(hFp32[HALF_BT * VD], hFp32[HALF_BT * VD], tmpB, HALF_BT * VD);
            AscendC::PipeBarrier<PIPE_V>();

            if (it + 1 < NT) {
                AscendC::Cast(tmpBf16, hFp32, AscendC::RoundMode::CAST_RINT, 64 * VD);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::DataCopy(gWsH[static_cast<int64_t>(hRowOff) * VD], tmpBf16, 64 * VD);
                AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(S2_FLAG_H_READY);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            }

            // 5) Wait O_intra -> O + SigmoidRMSNorm -> gOut (OVERLAPS AIC's it+1 [W;Q]@H!)
            AscendC::CrossCoreWaitFlag(S2_FLAG_OI_READY);
            if (my_rows > 0) {
                const uint32_t my_elems = static_cast<uint32_t>(my_rows) * VD;
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                AscendC::DataCopy(tmpB, gWsOi[sl * S2_WS_OI_ELEMS + rowOff * VD], my_elems);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

                AscendC::Add(tmpA, qhF32, tmpB, my_elems);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Muls(tmpA, tmpA, p.scale, my_elems);
                AscendC::PipeBarrier<PIPE_V>();

                if (p.use_gated_norm) {
                    AscendC::Mul(tmpB, tmpA, tmpA, my_elems);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Add(tmpB[0], tmpB[0], tmpB[64], 64, static_cast<uint8_t>(my_rows),
                                 AscendC::BinaryRepeatParams(1, 1, 1, 16, 16, 16));
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::WholeReduceSum<float>(rmsSum, tmpB, 64, static_cast<uint8_t>(my_rows), 1, 1, 16);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Muls(rmsSum, rmsSum, 1.0f / static_cast<float>(VD), HALF_BT);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Adds(rmsSum, rmsSum, p.norm_eps, HALF_BT);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Sqrt(rmsSum, rmsSum, HALF_BT);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Reciprocal(rmsSum, rmsSum, HALF_BT);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Brcb(rmsBrcb, rmsSum, 4, AscendC::BrcbRepeatParams(1, 8));
                    AscendC::PipeBarrier<PIPE_V>();

                    AscendC::Mul(tmpA[0],  tmpA[0],  rmsBrcb, 64, static_cast<uint8_t>(my_rows), brcb128);
                    AscendC::Mul(tmpA[64], tmpA[64], rmsBrcb, 64, static_cast<uint8_t>(my_rows), brcb128);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Mul(tmpA[0],  tmpA[0],  normWF32[0],  64, static_cast<uint8_t>(my_rows), w128);
                    AscendC::Mul(tmpA[64], tmpA[64], normWF32[64], 64, static_cast<uint8_t>(my_rows), w128);
                    AscendC::PipeBarrier<PIPE_V>();

                    AscendC::Cast(tmpB, zBf16, AscendC::RoundMode::CAST_NONE, my_elems);
                    AscendC::PipeBarrier<PIPE_V>();
                    if (p.use_gated_norm == 1) {
                        AscendC::Mul(tmpA, tmpA, tmpB, my_elems);
                        AscendC::PipeBarrier<PIPE_V>();
                    }
                    AscendC::Muls(tmpB, tmpB, -1.0f, my_elems);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Mins(tmpB, tmpB, 80.0f, my_elems);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Exp(tmpB, tmpB, my_elems);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Adds(tmpB, tmpB, 1.0f, my_elems);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Reciprocal(tmpB, tmpB, my_elems);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Mul(tmpA, tmpA, tmpB, my_elems);
                    AscendC::PipeBarrier<PIPE_V>();
                }
                AscendC::Cast(tmpBf16, tmpA, AscendC::RoundMode::CAST_RINT, my_elems);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                {
                    AscendC::DataCopyParams cpOut;
                    cpOut.blockCount = static_cast<uint16_t>(my_rows);
                    cpOut.blockLen = (VD * 2) / 32;
                    cpOut.srcStride = 0;
                    cpOut.dstStride = static_cast<uint16_t>(((out_stride - VD) * 2) / 32);
                    int64_t oOff = static_cast<int64_t>(g_t0 + static_cast<int32_t>(rowOff)) * out_stride +
                                   static_cast<int64_t>(i_h) * VD;
                    AscendC::DataCopy(gOut[oOff], tmpBf16, cpOut);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            }
        }

        // Writeback ssm_state & conv_state
        if (p.update_states && slot > p.null_block_id) {
            if (p.ssm_is_vk) {
                int64_t ssmVkOff = static_cast<int64_t>(slot) * p.ssm_state_slot_stride +
                                   static_cast<int64_t>(i_h) * VD * KD + hRowOff;
                if (p.ssm_is_bf16) {
                    AscendC::Cast(tmpBf16, hFp32, AscendC::RoundMode::CAST_RINT, 64 * VD);
                    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                    __ubuf__ uint16_t* pSrc = reinterpret_cast<__ubuf__ uint16_t*>(tmpBf16.GetPhyAddr());
                    __ubuf__ uint16_t* pDst = reinterpret_cast<__ubuf__ uint16_t*>(tmpA.GetPhyAddr());
                    for (uint32_t k = 0; k < 64; ++k) {
                        __ubuf__ uint16_t* rowSrc = pSrc + k * VD;
                        for (uint32_t v = 0; v < VD; ++v) pDst[v * 64 + k] = rowSrc[v];
                    }
                    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
                    AscendC::DataCopyParams cpVkOut{VD, (64 * 2) / 32, 0, (64 * 2) / 32};
                    AscendC::DataCopy(gSsmBf16[ssmVkOff], tmpA.ReinterpretCast<bfloat16_t>(), cpVkOut);
                } else {
                    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                    __ubuf__ float* pSrc = reinterpret_cast<__ubuf__ float*>(hFp32.GetPhyAddr());
                    __ubuf__ float* pDst = reinterpret_cast<__ubuf__ float*>(tmpA.GetPhyAddr());
                    AscendC::DataCopyParams cpVkOut{64, (64 * 4) / 32, 0, (64 * 4) / 32};
                    for (uint32_t vh = 0; vh < 2; ++vh) {
                        for (uint32_t k = 0; k < 64; ++k) {
                            __ubuf__ float* rowSrc = pSrc + k * VD + vh * 64;
                            for (uint32_t lv = 0; lv < 64; ++lv) pDst[lv * 64 + k] = rowSrc[lv];
                        }
                        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
                        AscendC::DataCopy(gSsmFp32[ssmVkOff + static_cast<int64_t>(vh * 64) * KD], tmpA, cpVkOut);
                        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
                    }
                }
            } else {
                int64_t ssmOff = static_cast<int64_t>(slot) * p.ssm_state_slot_stride +
                                 static_cast<int64_t>(i_h) * KD * VD + static_cast<int64_t>(hRowOff) * VD;
                if (p.ssm_is_bf16) {
                    AscendC::Cast(tmpBf16, hFp32, AscendC::RoundMode::CAST_RINT, 64 * VD);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                    AscendC::DataCopy(gSsmBf16[ssmOff], tmpBf16, 64 * VD);
                } else {
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                    AscendC::DataCopy(gSsmFp32[ssmOff], hFp32, 64 * VD);
                }
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);

            if (subId == 0) {
                const int64_t qCol = qColBase + static_cast<int64_t>(i_k) * KD;
                const int64_t kCol = kColBase + static_cast<int64_t>(i_k) * KD;
                const int64_t vCol = vColBase + static_cast<int64_t>(i_h) * VD;
                const int64_t segCols[3] = {qCol, kCol, vCol};
                int32_t s_start = (i_h % gqa == 0) ? 0 : 2;
                for (int32_t s = s_start; s < 3; ++s) {
                    int64_t col = segCols[s];
                    int64_t csInBase  = static_cast<int64_t>(cs_in_idx) * p.conv_state_in_slot_stride + col;
                    int64_t csOutBase = static_cast<int64_t>(slot) * p.conv_state_out_slot_stride + col;
                    if (st >= static_cast<int32_t>(CONV_HIST)) {
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                        AscendC::DataCopyParams cpIn;
                        cpIn.blockCount = CONV_HIST;
                        cpIn.blockLen = (VD * 2) / 32;
                        cpIn.srcStride = static_cast<uint16_t>(((p.qkvz_stride - VD) * 2) / 32);
                        cpIn.dstStride = 0;
                        AscendC::DataCopy(rawBf16, gQkvz[static_cast<int64_t>(eos - static_cast<int32_t>(CONV_HIST)) * p.qkvz_stride + col], cpIn);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
                    } else {
                        AscendC::Duplicate(rawBf16.ReinterpretCast<uint16_t>(), static_cast<uint16_t>(0), CONV_HIST * VD);
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                        int32_t keep = static_cast<int32_t>(CONV_HIST) - st;
                        if (has_init && keep > 0) {
                            AscendC::DataCopyParams cpOld;
                            cpOld.blockCount = static_cast<uint16_t>(keep);
                            cpOld.blockLen = (VD * 2) / 32;
                            cpOld.srcStride = static_cast<uint16_t>(((p.qkv_width - VD) * 2) / 32);
                            cpOld.dstStride = 0;
                            AscendC::DataCopy(rawBf16[0], gConvStateIn[csInBase + static_cast<int64_t>(st) * p.qkv_width], cpOld);
                        }
                        AscendC::DataCopyParams cpNew;
                        cpNew.blockCount = static_cast<uint16_t>(st);
                        cpNew.blockLen = (VD * 2) / 32;
                        cpNew.srcStride = static_cast<uint16_t>(((p.qkvz_stride - VD) * 2) / 32);
                        cpNew.dstStride = 0;
                        AscendC::DataCopy(rawBf16[keep * VD], gQkvz[static_cast<int64_t>(bos) * p.qkvz_stride + col], cpNew);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
                    }
                    AscendC::DataCopyParams cpCsOut;
                    cpCsOut.blockCount = CONV_HIST;
                    cpCsOut.blockLen = (VD * 2) / 32;
                    cpCsOut.srcStride = 0;
                    cpCsOut.dstStride = static_cast<uint16_t>(((p.qkv_width - VD) * 2) / 32);
                    AscendC::DataCopy(gConvStateOut[csOutBase], rawBf16, cpCsOut);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                }
            }
        }
    }
    AscendC::PipeBarrier<PIPE_ALL>();
#endif
}

extern "C" int rtGetC2cCtrlAddr(uint64_t* addr, uint32_t* len);

void launch_gdn_mega_prefill_v62(
    uint32_t blockDim1, uint32_t blockDim2, void* stream,
    void* mixed_qkvz, void* mixed_ba, void* conv_w_t, void* conv_bias,
    void* a_log, void* dt_bias, void* norm_w,
    void* conv_state_in, void* conv_state_out, void* ssm_state,
    void* cu_seqlens, void* state_indices, void* has_init_state,
    void* out, void* ws,
    GdnMegaPrefillV62Params p,
    int32_t run_stage)
{
    compute_v62_layout(p, 24);
    p.ws_addr = reinterpret_cast<uint64_t>(ws);
    uint64_t ffts_addr = 0;
    uint32_t ffts_len = 0;
    rtGetC2cCtrlAddr(&ffts_addr, &ffts_len);
    p.ffts_addr = ffts_addr;

    if (run_stage == 0 || run_stage == 1) {
        gdn_v62_stage1_prep_wy_kernel<<<blockDim1, nullptr, stream>>>(
            reinterpret_cast<uint8_t*>(mixed_qkvz),
            reinterpret_cast<uint8_t*>(mixed_ba),
            reinterpret_cast<uint8_t*>(conv_w_t),
            reinterpret_cast<uint8_t*>(conv_bias),
            reinterpret_cast<uint8_t*>(a_log),
            reinterpret_cast<uint8_t*>(dt_bias),
            reinterpret_cast<uint8_t*>(conv_state_in),
            reinterpret_cast<uint8_t*>(cu_seqlens),
            reinterpret_cast<uint8_t*>(state_indices),
            reinterpret_cast<uint8_t*>(has_init_state),
            p);
    }
    if (run_stage == 0 || run_stage == 2) {
        gdn_v62_stage2_recurrence_kernel<<<blockDim2, nullptr, stream>>>(
            reinterpret_cast<uint8_t*>(mixed_qkvz),
            reinterpret_cast<uint8_t*>(norm_w),
            reinterpret_cast<uint8_t*>(conv_state_in),
            reinterpret_cast<uint8_t*>(conv_state_out),
            reinterpret_cast<uint8_t*>(ssm_state),
            reinterpret_cast<uint8_t*>(cu_seqlens),
            reinterpret_cast<uint8_t*>(state_indices),
            reinterpret_cast<uint8_t*>(has_init_state),
            reinterpret_cast<uint8_t*>(out),
            p);
    }
}
