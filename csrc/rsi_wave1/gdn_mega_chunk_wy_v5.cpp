#include "kernel_operator.h"

namespace {
constexpr uint32_t CHUNK_T = 64;
constexpr uint32_t KD = 128;
constexpr uint32_t VD = 128;
constexpr uint32_t HALF_V = 64;
constexpr uint32_t HALF_BT = 32;

// Strictly 8 CrossCore flags (0..7) for 1-AIC:2-AIV MIX
constexpr uint16_t FLAG_H_READY = 0;       // AIV -> AIC (ws_h_bf16 ready)
constexpr uint16_t FLAG_QK_READY = 1;      // AIC -> AIV (ws_qk ready)
constexpr uint16_t FLAG_WQH_READY = 2;     // AIC -> AIV (ws_wqh[slot] ready)
constexpr uint16_t FLAG_VNEW_S_READY = 3;  // AIV -> AIC (ws_vnew_scaled ready, critical path!)
constexpr uint16_t FLAG_VNEW_READY = 4;    // AIV -> AIC (ws_amask + ws_vnew ready on PIPE_MTE3!)
constexpr uint16_t FLAG_HD_READY = 5;      // AIC -> AIV (ws_hd ready)
constexpr uint16_t FLAG_OI_READY = 6;      // AIC -> AIV (ws_oi[slot] ready)
constexpr uint16_t FLAG_O_DONE = 7;        // AIV -> AIC (ws_wqh[slot] & ws_oi[slot] read complete)

constexpr int64_t WS_H_ELEMS = KD * VD;                 // 16384 bf16 (32 KB)
constexpr int64_t WS_WQH_SLOT_ELEMS = 2 * CHUNK_T * VD; // 16384 fp32 (64 KB per slot)
constexpr int64_t WS_WQH_ELEMS = 2 * WS_WQH_SLOT_ELEMS; // 2 slots (128 KB per AIC)
constexpr int64_t WS_QK_ELEMS = CHUNK_T * CHUNK_T;      // 4096 fp32 (16 KB)
constexpr int64_t WS_VNEW_ELEMS = 2 * CHUNK_T * VD;     // 16384 bf16 (32 KB)
constexpr int64_t WS_AMASK_ELEMS = CHUNK_T * CHUNK_T;   // 4096 bf16 (8 KB)
constexpr int64_t WS_HD_ELEMS = KD * VD;                // 16384 fp32 (64 KB)
constexpr int64_t WS_OI_SLOT_ELEMS = CHUNK_T * VD;      // 8192 fp32 (32 KB per slot)
constexpr int64_t WS_OI_ELEMS = 2 * WS_OI_SLOT_ELEMS;   // 2 slots (64 KB per AIC)
} // namespace

struct GdnChunkWyParams {
    int32_t B;
    int32_t T_total;
    int32_t H_k;
    int32_t H_v;
    float scale;
    float eps;
    int32_t has_h0;
    int32_t store_ht;
    int32_t use_gated_norm;
    int32_t norm_w_per_head;
    uint64_t ws_h_bf16_addr;
    uint64_t ws_wqh_addr;
    uint64_t ws_qk_addr;
    uint64_t ws_vnew_addr;
    uint64_t ws_amask_addr;
    uint64_t ws_hd_addr;
    uint64_t ws_oi_addr;
    uint64_t ffts_addr;
};

extern "C" __global__ __aicore__ void gdn_mega_chunk_wy_kernel(
    GM_ADDR q_gm,
    GM_ADDR k_gm,
    GM_ADDR w_gm,
    GM_ADDR u_gm,
    GM_ADDR g_gm,
    GM_ADDR h0_gm,
    GM_ADDR cu_seqlens_gm,
    GM_ADDR z_gm,
    GM_ADDR norm_w_gm,
    GM_ADDR out_gm,
    GM_ADDR ht_gm,
    GdnChunkWyParams p)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    if (p.ffts_addr != 0) {
        AscendC::SetSyncBaseAddr(p.ffts_addr);
    }

    AscendC::GlobalTensor<int64_t> gCuSeq;
    gCuSeq.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(cu_seqlens_gm));

    const int32_t gqa = p.H_v / p.H_k;
    const int32_t num_tasks = p.B * p.H_v;
    const int64_t stride_qk = static_cast<int64_t>(p.H_k) * KD;
    const int64_t stride_wu = static_cast<int64_t>(p.H_v) * VD;

#ifdef __DAV_C220_CUBE__
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::A1> l1ABuf;   // [128, 128] bf16 = 32 KB ([W; Q])
    AscendC::TBuf<AscendC::TPosition::B1> l1BBuf;   // [128, 128] bf16 = 32 KB (H / A_mask)
    AscendC::TBuf<AscendC::TPosition::A1> l1KBuf;   // [64, 128] bf16 = 16 KB (K)
    AscendC::TBuf<AscendC::TPosition::B1> l1VBuf;   // [128, 128] bf16 = 32 KB (V_new_s / V_new)
    AscendC::TBuf<AscendC::TPosition::A2> l0ABuf;   // 64 KB
    AscendC::TBuf<AscendC::TPosition::B2> l0B0Buf;  // 32 KB (ping)
    AscendC::TBuf<AscendC::TPosition::B2> l0B1Buf;  // 32 KB (pong)
    AscendC::TBuf<AscendC::TPosition::CO1> l0CBuf;  // 64 KB

    pipe.InitBuffer(l1ABuf, 128 * KD * 2);
    pipe.InitBuffer(l1BBuf, KD * VD * 2);
    pipe.InitBuffer(l1KBuf, CHUNK_T * KD * 2);
    pipe.InitBuffer(l1VBuf, 2 * CHUNK_T * VD * 2);
    pipe.InitBuffer(l0ABuf, 128 * KD * 2);
    pipe.InitBuffer(l0B0Buf, KD * VD * 2);
    pipe.InitBuffer(l0B1Buf, KD * VD * 2);
    pipe.InitBuffer(l0CBuf, 128 * VD * 4);

    const auto ev_m_mte1_a = pipe.AllocEventID<AscendC::HardEvent::M_MTE1>();
    const auto ev_m_mte1_b0 = pipe.AllocEventID<AscendC::HardEvent::M_MTE1>();
    const auto ev_m_mte1_b1 = pipe.AllocEventID<AscendC::HardEvent::M_MTE1>();
    const auto ev_fix_m = pipe.AllocEventID<AscendC::HardEvent::FIX_M>();
    const auto ev_mte1_mte2_a = pipe.AllocEventID<AscendC::HardEvent::MTE1_MTE2>();
    const auto ev_mte1_mte2_k = pipe.AllocEventID<AscendC::HardEvent::MTE1_MTE2>();
    const auto ev_mte1_mte2_b = pipe.AllocEventID<AscendC::HardEvent::MTE1_MTE2>();
    const auto ev_mte1_mte2_v0 = pipe.AllocEventID<AscendC::HardEvent::MTE1_MTE2>();
    const auto ev_mte1_mte2_v1 = pipe.AllocEventID<AscendC::HardEvent::MTE1_MTE2>();

    auto l1A = l1ABuf.Get<bfloat16_t>();
    auto l1B = l1BBuf.Get<bfloat16_t>();
    auto l1K = l1KBuf.Get<bfloat16_t>();
    auto l1V = l1VBuf.Get<bfloat16_t>();
    auto l0A = l0ABuf.Get<bfloat16_t>();
    auto l0B0 = l0B0Buf.Get<bfloat16_t>();
    auto l0B1 = l0B1Buf.Get<bfloat16_t>();
    auto l0C = l0CBuf.Get<float>();

    AscendC::GlobalTensor<bfloat16_t> gQ, gK, gW, gWsH, gWsVnew, gWsAmask;
    AscendC::GlobalTensor<float> gWsWqh, gWsQk, gWsHd, gWsOi;
    gQ.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(q_gm));
    gK.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(k_gm));
    gW.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(w_gm));
    gWsH.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p.ws_h_bf16_addr));
    gWsWqh.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(p.ws_wqh_addr));
    gWsQk.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(p.ws_qk_addr));
    gWsVnew.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p.ws_vnew_addr));
    gWsAmask.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p.ws_amask_addr));
    gWsHd.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(p.ws_hd_addr));
    gWsOi.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(p.ws_oi_addr));

    const uint32_t aicId = AscendC::GetBlockIdx();
    const uint32_t aicNum = AscendC::GetBlockNum();
    const int64_t hBase = static_cast<int64_t>(aicId) * WS_H_ELEMS;
    const int64_t wqhBase = static_cast<int64_t>(aicId) * WS_WQH_ELEMS;
    const int64_t qkBase = static_cast<int64_t>(aicId) * WS_QK_ELEMS;
    const int64_t vnewBase = static_cast<int64_t>(aicId) * WS_VNEW_ELEMS;
    const int64_t amaskBase = static_cast<int64_t>(aicId) * WS_AMASK_ELEMS;
    const int64_t hdBase = static_cast<int64_t>(aicId) * WS_HD_ELEMS;
    const int64_t oiBase = static_cast<int64_t>(aicId) * WS_OI_ELEMS;

    bool has_prev_m_a = false;
    bool has_prev_m_b0 = false;
    bool has_prev_m_b1 = false;
    bool has_prev_fix = false;
    bool has_prev_l1a = false;
    bool has_prev_l1k = false;
    bool has_prev_l1b = false;
    bool has_prev_l1v0 = false;
    bool has_prev_l1v1 = false;

    for (int32_t task = static_cast<int32_t>(aicId); task < num_tasks; task += static_cast<int32_t>(aicNum)) {
        int32_t i_n = task / p.H_v;
        int32_t i_h = task % p.H_v;
        int32_t i_k = i_h / gqa;
        int32_t bos = static_cast<int32_t>(gCuSeq.GetValue(i_n));
        int32_t eos = static_cast<int32_t>(gCuSeq.GetValue(i_n + 1));
        int32_t seq_t = eos - bos;
        if (seq_t <= 0) continue;
        int32_t NT = (seq_t + static_cast<int32_t>(CHUNK_T) - 1) / static_cast<int32_t>(CHUNK_T);

        for (int32_t it = 0; it < NT; ++it) {
            const int32_t slot = it & 1;
            const int64_t wqhSlot = wqhBase + static_cast<int64_t>(slot) * WS_WQH_SLOT_ELEMS;
            const int64_t oiSlot = oiBase + static_cast<int64_t>(slot) * WS_OI_SLOT_ELEMS;

            int32_t t0 = it * static_cast<int32_t>(CHUNK_T);
            int32_t rem = seq_t - t0;
            uint16_t valid_rows = static_cast<uint16_t>((rem >= static_cast<int32_t>(CHUNK_T)) ? CHUNK_T : rem);
            int32_t g_t0 = bos + t0;

            // =========================================================================
            // STEP 1: Load W, Q, K -> S_qk = Q @ K^T (overlaps AIV finalizing it-1!)
            // =========================================================================
            if (has_prev_l1a) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(ev_mte1_mte2_a);
                has_prev_l1a = false;
            }
            if (has_prev_l1k) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(ev_mte1_mte2_k);
                has_prev_l1k = false;
            }
            {
                AscendC::Nd2NzParams ndW{1, valid_rows, KD, 0, static_cast<uint16_t>(stride_wu), 128, 1, 0};
                int64_t wOff = static_cast<int64_t>(g_t0) * stride_wu + static_cast<int64_t>(i_h) * KD;
                AscendC::DataCopy(l1A[0], gW[wOff], ndW);

                AscendC::Nd2NzParams ndQ{1, valid_rows, KD, 0, static_cast<uint16_t>(stride_qk), 128, 1, 0};
                int64_t qOff = static_cast<int64_t>(g_t0) * stride_qk + static_cast<int64_t>(i_k) * KD;
                AscendC::DataCopy(l1A[64 * 16], gQ[qOff], ndQ);

                AscendC::Nd2NzParams ndK{1, valid_rows, KD, 0, static_cast<uint16_t>(stride_qk), CHUNK_T, 1, 0};
                int64_t kOff = static_cast<int64_t>(g_t0) * stride_qk + static_cast<int64_t>(i_k) * KD;
                AscendC::DataCopy(l1K, gK[kOff], ndK);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID0);

            if (has_prev_m_a) {
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(ev_m_mte1_a);
                has_prev_m_a = false;
            }
            if (has_prev_m_b0) {
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(ev_m_mte1_b0);
                has_prev_m_b0 = false;
            }
            {
                AscendC::LoadData2DParams ldQ{0, KD / 16, 128 / 16, 0, 0, false, 0};
                for (uint32_t mi = 0; mi < CHUNK_T / 16; ++mi) {
                    AscendC::LoadData(l0A[mi * 16 * KD], l1A[(64 + mi * 16) * 16], ldQ);
                }
                AscendC::LoadData2DParams ldKt{0, CHUNK_T / 16, 1, 0, 0, false, 0};
                for (uint32_t ki = 0; ki < KD / 16; ++ki) {
                    AscendC::LoadData(l0B0[ki * 16 * CHUNK_T], l1K[ki * CHUNK_T * 16], ldKt);
                }
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);
            if (has_prev_fix) {
                AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(ev_fix_m);
                has_prev_fix = false;
            }
            {
                AscendC::MmadParams mm;
                mm.m = CHUNK_T; mm.n = CHUNK_T; mm.k = KD; mm.cmatrixInitVal = true;
                AscendC::Mmad(l0C, l0A, l0B0, mm);
            }
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(ev_m_mte1_a);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(ev_m_mte1_b0);
            has_prev_m_a = true;
            has_prev_m_b0 = true;
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
            {
                AscendC::FixpipeParamsV220 fp;
                fp.mSize = CHUNK_T; fp.nSize = CHUNK_T;
                fp.srcStride = CHUNK_T; fp.dstStride = CHUNK_T;
                fp.quantPre = QuantMode_t::NoQuant; fp.reluEn = false; fp.unitFlag = 0;
                AscendC::Fixpipe<float, float, AscendC::CFG_ROW_MAJOR>(gWsQk[qkBase], l0C, fp);
            }
            AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(FLAG_QK_READY);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(ev_fix_m);
            has_prev_fix = true;

            // =========================================================================
            // STEP 2: Wait H_READY -> [W; Q] (128x128) @ H (128x128) -> ws_wqh[slot]
            // Uses 2-slot ping-pong: only waits FLAG_O_DONE for (it - 2), ZERO stall!
            // =========================================================================
            AscendC::CrossCoreWaitFlag(FLAG_H_READY);
            if (has_prev_l1b) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(ev_mte1_mte2_b);
                has_prev_l1b = false;
            }
            {
                AscendC::Nd2NzParams ndH{1, KD, VD, 0, VD, KD, 1, 0};
                AscendC::DataCopy(l1B, gWsH[hBase], ndH);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID1);

            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(ev_m_mte1_a);
            has_prev_m_a = false;
            if (has_prev_m_b1) {
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(ev_m_mte1_b1);
                has_prev_m_b1 = false;
            }
            {
                AscendC::LoadData2DParams ldA{0, KD / 16, 128 / 16, 0, 0, false, 0};
                for (uint32_t mi = 0; mi < 128 / 16; ++mi) {
                    AscendC::LoadData(l0A[mi * 16 * KD], l1A[mi * 16 * 16], ldA);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(ev_mte1_mte2_a);
                has_prev_l1a = true;

                AscendC::LoadData2DParams ldB{0, VD / 16, KD / 16, 0, 0, true, 0};
                for (uint32_t ki = 0; ki < KD / 16; ++ki) {
                    AscendC::LoadData(l0B1[ki * 16 * VD], l1B[ki * 16 * 16], ldB);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(ev_mte1_mte2_b);
                has_prev_l1b = true;
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(ev_fix_m);
            has_prev_fix = false;
            {
                AscendC::MmadParams mm;
                mm.m = 128; mm.n = VD; mm.k = KD; mm.cmatrixInitVal = true;
                AscendC::Mmad(l0C, l0A, l0B1, mm);
            }
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(EVENT_ID1);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(ev_m_mte1_a);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(ev_m_mte1_b1);
            has_prev_m_a = true;
            has_prev_m_b1 = true;
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EVENT_ID1);
            if (it >= 2) {
                AscendC::CrossCoreWaitFlag(FLAG_O_DONE);
            }
            {
                AscendC::FixpipeParamsV220 fp;
                fp.mSize = 128; fp.nSize = VD;
                fp.srcStride = 128; fp.dstStride = VD;
                fp.quantPre = QuantMode_t::NoQuant; fp.reluEn = false; fp.unitFlag = 0;
                AscendC::Fixpipe<float, float, AscendC::CFG_ROW_MAJOR>(gWsWqh[wqhSlot], l0C, fp);
            }
            AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(FLAG_WQH_READY);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(ev_fix_m);
            has_prev_fix = true;

            // =========================================================================
            // STEP 3 (CRITICAL PATH HEAD-START!):
            // Preload K^T into l0A BEFORE VNEW_S arrives! Then immediately run H_delta!
            // =========================================================================
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(ev_m_mte1_a);
            has_prev_m_a = false;
            {
                AscendC::LoadData2DParams ldKtA{0, CHUNK_T / 16, 1, 0, 0, true, 0};
                for (uint32_t mi = 0; mi < KD / 16; ++mi) {
                    AscendC::LoadData(l0A[mi * 16 * CHUNK_T], l1K[mi * CHUNK_T * 16], ldKtA);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(ev_mte1_mte2_k);
                has_prev_l1k = true;
            }
            AscendC::CrossCoreWaitFlag(FLAG_VNEW_S_READY);
            if (has_prev_l1v0) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(ev_mte1_mte2_v0);
                has_prev_l1v0 = false;
            }
            {
                AscendC::Nd2NzParams ndVs{1, CHUNK_T, VD, 0, VD, CHUNK_T, 1, 0};
                AscendC::DataCopy(l1V[0], gWsVnew[vnewBase + CHUNK_T * VD], ndVs);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID2);

            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(ev_m_mte1_b0);
            has_prev_m_b0 = false;
            {
                AscendC::LoadData2DParams ldVs{0, VD / 16, CHUNK_T / 16, 0, 0, true, 0};
                for (uint32_t ki = 0; ki < CHUNK_T / 16; ++ki) {
                    AscendC::LoadData(l0B0[ki * 16 * VD], l1V[ki * 16 * 16], ldVs);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(ev_mte1_mte2_v0);
                has_prev_l1v0 = true;
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(ev_fix_m);
            has_prev_fix = false;
            {
                AscendC::MmadParams mm;
                mm.m = KD; mm.n = VD; mm.k = CHUNK_T; mm.cmatrixInitVal = true;
                AscendC::Mmad(l0C, l0A, l0B0, mm);
            }
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(EVENT_ID2);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(ev_m_mte1_a);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(ev_m_mte1_b0);
            has_prev_m_a = true;
            has_prev_m_b0 = true;
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EVENT_ID2);
            {
                AscendC::FixpipeParamsV220 fp;
                fp.mSize = KD; fp.nSize = VD;
                fp.srcStride = KD; fp.dstStride = VD;
                fp.quantPre = QuantMode_t::NoQuant; fp.reluEn = false; fp.unitFlag = 0;
                AscendC::Fixpipe<float, float, AscendC::CFG_ROW_MAJOR>(gWsHd[hdBase], l0C, fp);
            }
            AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(FLAG_HD_READY);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(ev_fix_m);
            has_prev_fix = true;

            // =========================================================================
            // STEP 4: Wait FLAG_VNEW_READY (guarantees BOTH A_mask and V_new ready!)
            // Compute O_intra = A_mask (64x64) @ V_new (64x128) -> ws_oi[slot]
            // =========================================================================
            AscendC::CrossCoreWaitFlag(FLAG_VNEW_READY);
            if (has_prev_l1b) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(ev_mte1_mte2_b);
                has_prev_l1b = false;
            }
            if (has_prev_l1v1) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(ev_mte1_mte2_v1);
                has_prev_l1v1 = false;
            }
            {
                AscendC::Nd2NzParams ndAm{1, CHUNK_T, CHUNK_T, 0, CHUNK_T, CHUNK_T, 1, 0};
                AscendC::DataCopy(l1B, gWsAmask[amaskBase], ndAm);
                AscendC::Nd2NzParams ndVn{1, CHUNK_T, VD, 0, VD, CHUNK_T, 1, 0};
                AscendC::DataCopy(l1V[CHUNK_T * VD], gWsVnew[vnewBase], ndVn);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID3);

            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(ev_m_mte1_a);
            has_prev_m_a = false;
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(ev_m_mte1_b1);
            has_prev_m_b1 = false;
            {
                AscendC::LoadData2DParams ldAm{0, CHUNK_T / 16, CHUNK_T / 16, 0, 0, false, 0};
                for (uint32_t mi = 0; mi < CHUNK_T / 16; ++mi) {
                    AscendC::LoadData(l0A[mi * 16 * CHUNK_T], l1B[mi * 16 * 16], ldAm);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(ev_mte1_mte2_b);
                has_prev_l1b = true;

                AscendC::LoadData2DParams ldVn{0, VD / 16, CHUNK_T / 16, 0, 0, true, 0};
                for (uint32_t ki = 0; ki < CHUNK_T / 16; ++ki) {
                    AscendC::LoadData(l0B1[ki * 16 * VD], l1V[CHUNK_T * VD + ki * 16 * 16], ldVn);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(ev_mte1_mte2_v1);
                has_prev_l1v1 = true;
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(ev_fix_m);
            has_prev_fix = false;
            {
                AscendC::MmadParams mm;
                mm.m = CHUNK_T; mm.n = VD; mm.k = CHUNK_T; mm.cmatrixInitVal = true;
                AscendC::Mmad(l0C, l0A, l0B1, mm);
            }
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(EVENT_ID3);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(ev_m_mte1_a);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(ev_m_mte1_b1);
            has_prev_m_a = true;
            has_prev_m_b1 = true;
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EVENT_ID3);
            {
                AscendC::FixpipeParamsV220 fp;
                fp.mSize = CHUNK_T; fp.nSize = VD;
                fp.srcStride = CHUNK_T; fp.dstStride = VD;
                fp.quantPre = QuantMode_t::NoQuant; fp.reluEn = false; fp.unitFlag = 0;
                AscendC::Fixpipe<float, float, AscendC::CFG_ROW_MAJOR>(gWsOi[oiSlot], l0C, fp);
            }
            AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(FLAG_OI_READY);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(ev_fix_m);
            has_prev_fix = true;
        }
        // Drain remaining in-flight O_DONE flags (exact match: min(NT, 2))
        const int32_t tail_waits = (NT >= 2) ? 2 : NT;
        for (int32_t tw = 0; tw < tail_waits; ++tw) {
            AscendC::CrossCoreWaitFlag(FLAG_O_DONE);
        }
    }

    if (has_prev_m_a) AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(ev_m_mte1_a);
    if (has_prev_m_b0) AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(ev_m_mte1_b0);
    if (has_prev_m_b1) AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(ev_m_mte1_b1);
    if (has_prev_fix) AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(ev_fix_m);
    if (has_prev_l1a) AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(ev_mte1_mte2_a);
    if (has_prev_l1k) AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(ev_mte1_mte2_k);
    if (has_prev_l1b) AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(ev_mte1_mte2_b);
    if (has_prev_l1v0) AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(ev_mte1_mte2_v0);
    if (has_prev_l1v1) AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(ev_mte1_mte2_v1);
    AscendC::PipeBarrier<PIPE_ALL>();
#endif

#ifdef __DAV_C220_VEC__
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> hFp32Buf;      // 128 x 64 fp32 = 32 KB (RESIDENT!)
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpABuf;       // 64 x 64 fp32 = 16 KB
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpBBuf;       // 64 x 64 fp32 = 16 KB
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpBf16Buf;    // 128 x 64 bf16 = 16 KB (2 halves: [0..4095], [4096..8191])
    AscendC::TBuf<AscendC::TPosition::VECCALC> qkF32Buf;      // 32 x 64 fp32 = 8 KB
    AscendC::TBuf<AscendC::TPosition::VECCALC> qkMaskBuf;     // 32 x 64 fp32 = 8 KB (also qkBf16)
    AscendC::TBuf<AscendC::TPosition::VECCALC> causalMaskBuf; // 32 x 64 fp32 = 8 KB (PRECOMPUTED ONCE!)
    AscendC::TBuf<AscendC::TPosition::VECCALC> gBuf;          // 768 fp32 = 3 KB
    AscendC::TBuf<AscendC::TPosition::VECCALC> zBf16Buf;      // 32 x 128 bf16 = 8 KB (V5 fused RMSNormGated)
    AscendC::TBuf<AscendC::TPosition::VECCALC> normWBuf;      // 128 fp32 = 0.5 KB
    AscendC::TBuf<AscendC::TPosition::VECCALC> rmsBuf;        // 32 + 256 fp32 = 1.125 KB

    pipe.InitBuffer(hFp32Buf, KD * HALF_V * 4);
    pipe.InitBuffer(tmpABuf, CHUNK_T * HALF_V * 4);
    pipe.InitBuffer(tmpBBuf, CHUNK_T * HALF_V * 4);
    pipe.InitBuffer(tmpBf16Buf, KD * HALF_V * 2);
    pipe.InitBuffer(qkF32Buf, HALF_BT * CHUNK_T * 4);
    pipe.InitBuffer(qkMaskBuf, HALF_BT * CHUNK_T * 4);
    pipe.InitBuffer(causalMaskBuf, HALF_BT * CHUNK_T * 4);
    pipe.InitBuffer(gBuf, 768 * 4);
    pipe.InitBuffer(zBf16Buf, HALF_BT * VD * 2);
    pipe.InitBuffer(normWBuf, VD * 4);
    pipe.InitBuffer(rmsBuf, (HALF_BT + HALF_BT * 8) * 4);

    const auto ev_gout_mte3_v = pipe.AllocEventID<AscendC::HardEvent::MTE3_V>();
    const auto ev_gout_mte3_mte2 = pipe.AllocEventID<AscendC::HardEvent::MTE3_MTE2>();
    const auto ev_amask_mte3_v = pipe.AllocEventID<AscendC::HardEvent::MTE3_V>();
    const auto ev_vnew_mte3_v = pipe.AllocEventID<AscendC::HardEvent::MTE3_V>();
    const auto ev_hpub_mte3_v = pipe.AllocEventID<AscendC::HardEvent::MTE3_V>();
    const auto ev_hpub_mte3_mte2 = pipe.AllocEventID<AscendC::HardEvent::MTE3_MTE2>();
    const auto ev_z_v_mte2 = pipe.AllocEventID<AscendC::HardEvent::V_MTE2>();
    const auto ev_z_mte2_v = pipe.AllocEventID<AscendC::HardEvent::MTE2_V>();

    auto hFp32 = hFp32Buf.Get<float>();
    auto tmpA = tmpABuf.Get<float>();
    auto tmpB = tmpBBuf.Get<float>();
    auto tmpBf16 = tmpBf16Buf.Get<bfloat16_t>();
    auto tmpBf16Hi = tmpBf16[CHUNK_T * HALF_V]; // Second half [4096..8191] for async gOut & V_new!
    auto qkF32 = qkF32Buf.Get<float>();
    auto qkMask = qkMaskBuf.Get<float>();
    auto qkBf16 = qkMaskBuf.Get<bfloat16_t>();
    auto causalMask = causalMaskBuf.Get<float>();
    auto gAll = gBuf.Get<float>();
    auto gCur = gAll[0];        // [0..63]
    auto expG = gAll[64];       // [64..127]
    auto expDg = gAll[128];     // [128..191]
    auto negG = gAll[192];      // [192..255]
    auto brcbBuf = gAll[256];   // [256..767]
    auto zBf16 = zBf16Buf.Get<bfloat16_t>();
    auto normWF32 = normWBuf.Get<float>();
    auto rmsAll = rmsBuf.Get<float>();
    auto rmsSum = rmsAll[0];           // [0..31]
    auto rmsBrcb = rmsAll[HALF_BT];    // [32..287]

    AscendC::GlobalTensor<bfloat16_t> gU, gZ, gNormW, gOut;
    AscendC::GlobalTensor<float> gG, gH0, gHt;
    AscendC::GlobalTensor<bfloat16_t> gWsH, gWsVnew, gWsAmask;
    AscendC::GlobalTensor<float> gWsWqh, gWsQk, gWsHd, gWsOi;

    gU.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(u_gm));
    gZ.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(z_gm));
    gNormW.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(norm_w_gm));
    gG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(g_gm));
    gH0.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(h0_gm));
    gOut.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out_gm));
    gHt.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ht_gm));
    gWsH.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p.ws_h_bf16_addr));
    gWsWqh.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(p.ws_wqh_addr));
    gWsQk.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(p.ws_qk_addr));
    gWsVnew.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p.ws_vnew_addr));
    gWsAmask.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p.ws_amask_addr));
    gWsHd.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(p.ws_hd_addr));
    gWsOi.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(p.ws_oi_addr));

    const uint32_t aivIdx = AscendC::GetBlockIdx();
    const uint32_t aicId = aivIdx / 2;
    const uint32_t subId = AscendC::GetSubBlockIdx();
    const uint32_t aicNum = AscendC::GetBlockNum();
    const uint32_t vColOff = subId * HALF_V;     // 0 or 64
    const uint32_t qkRowOff = subId * HALF_BT;   // 0 or 32

    const int64_t hBase = static_cast<int64_t>(aicId) * WS_H_ELEMS;
    const int64_t wqhBase = static_cast<int64_t>(aicId) * WS_WQH_ELEMS;
    const int64_t qkBase = static_cast<int64_t>(aicId) * WS_QK_ELEMS;
    const int64_t vnewBase = static_cast<int64_t>(aicId) * WS_VNEW_ELEMS;
    const int64_t amaskBase = static_cast<int64_t>(aicId) * WS_AMASK_ELEMS;
    const int64_t hdBase = static_cast<int64_t>(aicId) * WS_HD_ELEMS;
    const int64_t oiBase = static_cast<int64_t>(aicId) * WS_OI_ELEMS;

    // Precompute static 32x64 lower-triangular causal mask ONCE per kernel launch!
    AscendC::Duplicate(causalMask, 0.0f, HALF_BT * CHUNK_T);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    {
        __ubuf__ float* pCm = reinterpret_cast<__ubuf__ float*>(causalMask.GetPhyAddr());
        for (uint32_t lr = 0; lr < HALF_BT; ++lr) {
            uint32_t lim = qkRowOff + lr;
            __ubuf__ float* row = pCm + lr * CHUNK_T;
            for (uint32_t j = 0; j <= lim; ++j) {
                row[j] = 1.0f;
            }
        }
    }
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);

    AscendC::DataCopyParams cp64x64_f32_128{CHUNK_T, (HALF_V * 4) / 32, (HALF_V * 4) / 32, 0};
    AscendC::DataCopyParams cp64x64_bf16_to_128{CHUNK_T, (HALF_V * 2) / 32, 0, (HALF_V * 2) / 32};
    AscendC::DataCopyParams cp128x64_bf16_to_128{KD, (HALF_V * 2) / 32, 0, (HALF_V * 2) / 32};
    AscendC::DataCopyParams cp128x64_f32_from_128{KD, (HALF_V * 4) / 32, (HALF_V * 4) / 32, 0};
    AscendC::DataCopyParams cp128x64_f32_to_128{KD, (HALF_V * 4) / 32, 0, (HALF_V * 4) / 32};

    bool has_gout_inflight = false;
    bool has_amask_inflight = false;
    bool has_hpub_inflight = false;
    bool has_z_prev = false;

    for (int32_t task = static_cast<int32_t>(aicId); task < num_tasks; task += static_cast<int32_t>(aicNum)) {
        int32_t i_n = task / p.H_v;
        int32_t i_h = task % p.H_v;
        int32_t bos = static_cast<int32_t>(gCuSeq.GetValue(i_n));
        int32_t eos = static_cast<int32_t>(gCuSeq.GetValue(i_n + 1));
        int32_t seq_t = eos - bos;
        if (seq_t <= 0) continue;
        int32_t NT = (seq_t + static_cast<int32_t>(CHUNK_T) - 1) / static_cast<int32_t>(CHUNK_T);

        if (p.use_gated_norm) {
            if (has_z_prev) {
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(ev_z_v_mte2);
                has_z_prev = false;
            }
            int64_t nwOff = p.norm_w_per_head ? (static_cast<int64_t>(i_h) * VD) : 0;
            AscendC::DataCopy(zBf16, gNormW[nwOff], VD);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(ev_z_mte2_v);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ev_z_mte2_v);
            AscendC::Cast(normWF32, zBf16, AscendC::RoundMode::CAST_NONE, VD);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(ev_z_v_mte2);
            has_z_prev = true;
        }

        if (has_gout_inflight) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ev_gout_mte3_v);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(ev_gout_mte3_mte2);
            has_gout_inflight = false;
        }
        if (has_hpub_inflight) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ev_hpub_mte3_v);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(ev_hpub_mte3_mte2);
            has_hpub_inflight = false;
        }

        if (p.has_h0) {
            int64_t h0Off = static_cast<int64_t>(task) * KD * VD + vColOff;
            AscendC::DataCopy(hFp32, gH0[h0Off], cp128x64_f32_from_128);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        } else {
            AscendC::Duplicate(hFp32, 0.0f, KD * HALF_V);
            AscendC::PipeBarrier<PIPE_V>();
        }

        // Publish initial H_bf16 to ws_h_bf16 for chunk 0
        AscendC::Cast(tmpBf16, hFp32, AscendC::RoundMode::CAST_RINT, KD * HALF_V);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::DataCopy(gWsH[hBase + vColOff], tmpBf16, cp128x64_bf16_to_128);
        AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(FLAG_H_READY);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ev_hpub_mte3_v);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(ev_hpub_mte3_mte2);
        has_hpub_inflight = true;

        for (int32_t it = 0; it < NT; ++it) {
            const int32_t slot = it & 1;
            const int64_t wqhSlot = wqhBase + static_cast<int64_t>(slot) * WS_WQH_SLOT_ELEMS;
            const int64_t oiSlot = oiBase + static_cast<int64_t>(slot) * WS_OI_SLOT_ELEMS;

            int32_t t0 = it * static_cast<int32_t>(CHUNK_T);
            int32_t rem = seq_t - t0;
            int32_t valid_rows = (rem >= static_cast<int32_t>(CHUNK_T)) ? static_cast<int32_t>(CHUNK_T) : rem;
            int32_t g_t0 = bos + t0;

            // Load gCur via DataCopyPad + load U into tmpBf16[0..4095] (doesn't touch tmpBf16Hi!)
            {
                int64_t gOff = static_cast<int64_t>(i_h) * p.T_total + g_t0;
                if (valid_rows < static_cast<int32_t>(CHUNK_T)) {
                    AscendC::Duplicate(gCur, 0.0f, CHUNK_T);
                    AscendC::Duplicate(tmpB, 0.0f, CHUNK_T * HALF_V);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
                }
                uint8_t rpad = static_cast<uint8_t>((8 - (valid_rows & 7)) & 7);
                AscendC::DataCopyExtParams cpG{1, static_cast<uint32_t>(valid_rows * 4), 0, 0, 0};
                AscendC::DataCopyPadExtParams<float> padG{rpad > 0, 0, rpad, 0.0f};
                AscendC::DataCopyPad(gCur, gG[gOff], cpG, padG);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

                // Ensure H publish (which read tmpBf16[0..8191]) completed before loading U into tmpBf16[0..4095]
                if (has_hpub_inflight) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(ev_hpub_mte3_mte2);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ev_hpub_mte3_v);
                    has_hpub_inflight = false;
                }
                AscendC::DataCopyParams cpU;
                cpU.blockCount = static_cast<uint16_t>(valid_rows);
                cpU.blockLen = (HALF_V * 2) / 32;
                cpU.srcStride = static_cast<uint16_t>(((stride_wu - HALF_V) * 2) / 32);
                cpU.dstStride = 0;
                int64_t uOff = static_cast<int64_t>(g_t0) * stride_wu + static_cast<int64_t>(i_h) * VD + vColOff;
                AscendC::DataCopy(tmpBf16, gU[uOff], cpU);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);

                AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            }
            float g_last = gCur.GetValue(valid_rows - 1);
            AscendC::Exp(expG, gCur, CHUNK_T);
            AscendC::Muls(negG, gCur, -1.0f, CHUNK_T);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Adds(expDg, negG, g_last, CHUNK_T);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mins(expDg, expDg, 0.0f, CHUNK_T);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Exp(expDg, expDg, CHUNK_T);
            AscendC::Brcb(brcbBuf, gCur[qkRowOff], 4, AscendC::BrcbRepeatParams(1, 8));
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            AscendC::PipeBarrier<PIPE_V>();

            if (has_amask_inflight) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ev_amask_mte3_v);
                has_amask_inflight = false;
            }
            AscendC::Add(qkMask, negG, brcbBuf, CHUNK_T, HALF_BT,
                         AscendC::BinaryRepeatParams(1, 1, 0, 8, 0, 1));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mins(qkMask, qkMask, 0.0f, HALF_BT * CHUNK_T);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Exp(qkMask, qkMask, HALF_BT * CHUNK_T);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(qkMask, qkMask, causalMask, HALF_BT * CHUNK_T);

            // Wait S_qk -> compute A_mask -> write gWsAmask (ordered on PIPE_MTE3 before V_new!)
            AscendC::CrossCoreWaitFlag(FLAG_QK_READY);
            AscendC::DataCopy(qkF32, gWsQk[qkBase + qkRowOff * CHUNK_T], HALF_BT * CHUNK_T);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(qkF32, qkF32, qkMask, HALF_BT * CHUNK_T);
            if (valid_rows < static_cast<int32_t>(CHUNK_T)) {
                int32_t valid_lr = valid_rows - static_cast<int32_t>(qkRowOff);
                if (valid_lr < 0) valid_lr = 0;
                if (valid_lr < static_cast<int32_t>(HALF_BT)) {
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Duplicate(qkF32[valid_lr * CHUNK_T], 0.0f, (HALF_BT - valid_lr) * CHUNK_T);
                }
            }
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(qkBf16, qkF32, AscendC::RoundMode::CAST_RINT, HALF_BT * CHUNK_T);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID3);
            AscendC::DataCopy(gWsAmask[amaskBase + qkRowOff * CHUNK_T], qkBf16, HALF_BT * CHUNK_T);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ev_amask_mte3_v);
            has_amask_inflight = true;

            // Cast U -> tmpB FP32 & broadcast expDg while waiting for AIC Step 2 [W;Q]@H!
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
            AscendC::Cast(tmpB, tmpBf16, AscendC::RoundMode::CAST_NONE, valid_rows * HALF_V);
            AscendC::Brcb(brcbBuf, expDg, 8, AscendC::BrcbRepeatParams(1, 8));
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            float exp_glast = expG.GetValue(valid_rows - 1);

            // Wait AIC Step 2 [W;Q]@H -> compute V_new = U - U_pred
            AscendC::CrossCoreWaitFlag(FLAG_WQH_READY);
            AscendC::DataCopy(tmpA, gWsWqh[wqhSlot + vColOff], cp64x64_f32_128);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::Sub(tmpB, tmpB, tmpA, CHUNK_T * HALF_V); // tmpB = V_new [64, 64]
            AscendC::PipeBarrier<PIPE_V>();
            if (valid_rows < static_cast<int32_t>(CHUNK_T)) {
                AscendC::Duplicate(tmpB[valid_rows * HALF_V], 0.0f, (CHUNK_T - valid_rows) * HALF_V);
                AscendC::PipeBarrier<PIPE_V>();
            }

            // CRITICAL PATH HEAD-START: Compute & publish V_new_scaled FIRST via tmpBf16[0..4095]!
            AscendC::Mul(tmpA, tmpB, brcbBuf, HALF_V, CHUNK_T,
                         AscendC::BinaryRepeatParams(1, 1, 0, 8, 8, 1));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(tmpBf16, tmpA, AscendC::RoundMode::CAST_RINT, CHUNK_T * HALF_V);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
            AscendC::DataCopy(gWsVnew[vnewBase + CHUNK_T * VD + vColOff], tmpBf16, cp64x64_bf16_to_128);
            AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(FLAG_VNEW_S_READY);

            // IMMEDIATELY publish V_new via tmpBf16Hi[4096..8191] (ZERO MTE3_V stall on V_new_s!)
            if (has_gout_inflight) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ev_gout_mte3_v);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(ev_gout_mte3_mte2);
                has_gout_inflight = false;
            }
            AscendC::Cast(tmpBf16Hi, tmpB, AscendC::RoundMode::CAST_RINT, CHUNK_T * HALF_V);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
            AscendC::DataCopy(gWsVnew[vnewBase + vColOff], tmpBf16Hi, cp64x64_bf16_to_128);
            AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(FLAG_VNEW_READY);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ev_vnew_mte3_v);

            // While AIC computes H_delta: broadcast expG & scale resident H_fp32!
            AscendC::Brcb(brcbBuf, expG, 8, AscendC::BrcbRepeatParams(1, 8));
            AscendC::Muls(hFp32, hFp32, exp_glast, KD * HALF_V);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);

            // SINGLE-BURST H_delta read into tmpA (rows 0..63) + tmpB (rows 64..127)!
            AscendC::CrossCoreWaitFlag(FLAG_HD_READY);
            AscendC::DataCopy(tmpA, gWsHd[hdBase + vColOff], cp64x64_f32_128);
            AscendC::DataCopy(tmpB, gWsHd[hdBase + CHUNK_T * VD + vColOff], cp64x64_f32_128);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::Add(hFp32[0], hFp32[0], tmpA, CHUNK_T * HALF_V);
            AscendC::Add(hFp32[CHUNK_T * HALF_V], hFp32[CHUNK_T * HALF_V], tmpB, CHUNK_T * HALF_V);
            AscendC::PipeBarrier<PIPE_V>();

            // Wait V_new MTE3 finished before overwriting tmpBf16[0..8191] with H_{it+1}
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ev_vnew_mte3_v);
            if (it + 1 < NT) {
                AscendC::Cast(tmpBf16, hFp32, AscendC::RoundMode::CAST_RINT, KD * HALF_V);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::DataCopy(gWsH[hBase + vColOff], tmpBf16, cp128x64_bf16_to_128);
                AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(FLAG_H_READY);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ev_hpub_mte3_v);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(ev_hpub_mte3_mte2);
                has_hpub_inflight = true;
            }

            // Finalize O = (O_inter * expG + O_intra) * scale [+ V5 Fused RMSNormGated(O, Z, W, eps)]!
            // tmpA/tmpB already consumed by Add(hFp32) -> ensure V_MTE2 before loading O_inter/O_intra
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
            if (!p.use_gated_norm) {
                AscendC::DataCopy(tmpA, gWsWqh[wqhSlot + CHUNK_T * VD + vColOff], cp64x64_f32_128);
                AscendC::CrossCoreWaitFlag(FLAG_OI_READY);
                AscendC::DataCopy(tmpB, gWsOi[oiSlot + vColOff], cp64x64_f32_128);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                AscendC::CrossCoreSetFlag<0x2, PIPE_MTE2>(FLAG_O_DONE);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);

                AscendC::Mul(tmpA, tmpA, brcbBuf, HALF_V, CHUNK_T,
                             AscendC::BinaryRepeatParams(1, 1, 0, 8, 8, 1));
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(tmpA, tmpA, tmpB, CHUNK_T * HALF_V);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Muls(tmpA, tmpA, p.scale, CHUNK_T * HALF_V);
                AscendC::PipeBarrier<PIPE_V>();

                if (has_hpub_inflight) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ev_hpub_mte3_v);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(ev_hpub_mte3_mte2);
                    has_hpub_inflight = false;
                }
                AscendC::Cast(tmpBf16Hi, tmpA, AscendC::RoundMode::CAST_RINT, CHUNK_T * HALF_V);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
                {
                    AscendC::DataCopyParams cpOut;
                    cpOut.blockCount = static_cast<uint16_t>(valid_rows);
                    cpOut.blockLen = (HALF_V * 2) / 32;
                    cpOut.srcStride = 0;
                    cpOut.dstStride = static_cast<uint16_t>(((stride_wu - HALF_V) * 2) / 32);
                    int64_t oOff = static_cast<int64_t>(g_t0) * stride_wu + static_cast<int64_t>(i_h) * VD + vColOff;
                    AscendC::DataCopy(gOut[oOff], tmpBf16Hi, cpOut);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ev_gout_mte3_v);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(ev_gout_mte3_mte2);
                has_gout_inflight = true;
            } else {
                // V5 ROW-SPLIT FUSED RMSNORMGATED (Zero inter-AIV sync, contiguous 32x128 bursts!):
                // AIV0 owns rows [0..31] x all 128 cols; AIV1 owns rows [32..63] x all 128 cols!
                int32_t my_rows = valid_rows - static_cast<int32_t>(qkRowOff);
                if (my_rows < 0) my_rows = 0;
                if (my_rows > static_cast<int32_t>(HALF_BT)) my_rows = static_cast<int32_t>(HALF_BT);

                AscendC::DataCopy(tmpA, gWsWqh[wqhSlot + CHUNK_T * VD + qkRowOff * VD], HALF_BT * VD);
                AscendC::CrossCoreWaitFlag(FLAG_OI_READY);
                AscendC::DataCopy(tmpB, gWsOi[oiSlot + qkRowOff * VD], HALF_BT * VD);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                AscendC::CrossCoreSetFlag<0x2, PIPE_MTE2>(FLAG_O_DONE);

                // Prefetch Z[my_rows, 128] concurrently while Vector computes O + RMSNorm!
                if (my_rows > 0) {
                    if (has_z_prev) {
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(ev_z_v_mte2);
                        has_z_prev = false;
                    }
                    AscendC::DataCopyParams cpZ;
                    cpZ.blockCount = static_cast<uint16_t>(my_rows);
                    cpZ.blockLen = (VD * 2) / 32; // 8 blocks (256B)
                    cpZ.srcStride = static_cast<uint16_t>(((stride_wu - VD) * 2) / 32);
                    cpZ.dstStride = 0;
                    int64_t zOff = static_cast<int64_t>(g_t0 + static_cast<int32_t>(qkRowOff)) * stride_wu + static_cast<int64_t>(i_h) * VD;
                    AscendC::DataCopy(zBf16, gZ[zOff], cpZ);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(ev_z_mte2_v);
                }

                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                if (my_rows > 0) {
                    // O = (O_inter * expG + O_intra) * scale for rows [qkRowOff..qkRowOff+31]
                    AscendC::BinaryRepeatParams brcb128(1, 1, 0, 16, 16, 1);
                    AscendC::Mul(tmpA[0], tmpA[0], brcbBuf[qkRowOff * 8], 64, HALF_BT, brcb128);
                    AscendC::Mul(tmpA[64], tmpA[64], brcbBuf[qkRowOff * 8], 64, HALF_BT, brcb128);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Add(tmpA, tmpA, tmpB, HALF_BT * VD);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Muls(tmpA, tmpA, p.scale, HALF_BT * VD);
                    AscendC::PipeBarrier<PIPE_V>();

                    // Exact 128-dim RMSNorm (norm_before_gate=True)
                    AscendC::Mul(tmpB, tmpA, tmpA, HALF_BT * VD);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Add(tmpB[0], tmpB[0], tmpB[64], 64, HALF_BT,
                                 AscendC::BinaryRepeatParams(1, 1, 1, 16, 16, 16));
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::WholeReduceSum<float>(rmsSum, tmpB, 64, HALF_BT, 1, 1, 16);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Muls(rmsSum, rmsSum, 1.0f / static_cast<float>(VD), HALF_BT);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Adds(rmsSum, rmsSum, p.eps, HALF_BT);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Sqrt(rmsSum, rmsSum, HALF_BT);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Reciprocal(rmsSum, rmsSum, HALF_BT);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Brcb(rmsBrcb, rmsSum, 4, AscendC::BrcbRepeatParams(1, 8));
                    AscendC::PipeBarrier<PIPE_V>();

                    AscendC::Mul(tmpA[0], tmpA[0], rmsBrcb, 64, HALF_BT, brcb128);
                    AscendC::Mul(tmpA[64], tmpA[64], rmsBrcb, 64, HALF_BT, brcb128);
                    AscendC::PipeBarrier<PIPE_V>();

                    AscendC::BinaryRepeatParams w128(1, 1, 1, 16, 16, 0);
                    AscendC::Mul(tmpA[0], tmpA[0], normWF32[0], 64, HALF_BT, w128);
                    AscendC::Mul(tmpA[64], tmpA[64], normWF32[64], 64, HALF_BT, w128);
                    AscendC::PipeBarrier<PIPE_V>();

                    // Exact SiLU(Z) = Z / (1 + exp(min(-Z, 80)))
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ev_z_mte2_v);
                    AscendC::Cast(tmpB, zBf16, AscendC::RoundMode::CAST_NONE, static_cast<uint32_t>(my_rows) * VD);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(ev_z_v_mte2);
                    has_z_prev = true;
                    AscendC::PipeBarrier<PIPE_V>();

                    const uint32_t my_elems = static_cast<uint32_t>(my_rows) * VD;
                    AscendC::Mul(tmpA, tmpA, tmpB, my_elems);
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

                    if (has_hpub_inflight) {
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ev_hpub_mte3_v);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(ev_hpub_mte3_mte2);
                        has_hpub_inflight = false;
                    }
                    AscendC::Cast(tmpBf16Hi, tmpA, AscendC::RoundMode::CAST_RINT, my_elems);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
                    {
                        AscendC::DataCopyParams cpOut;
                        cpOut.blockCount = static_cast<uint16_t>(my_rows);
                        cpOut.blockLen = (VD * 2) / 32; // 8 blocks (256B)
                        cpOut.srcStride = 0;
                        cpOut.dstStride = static_cast<uint16_t>(((stride_wu - VD) * 2) / 32);
                        int64_t oOff = static_cast<int64_t>(g_t0 + static_cast<int32_t>(qkRowOff)) * stride_wu + static_cast<int64_t>(i_h) * VD;
                        AscendC::DataCopy(gOut[oOff], tmpBf16Hi, cpOut);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ev_gout_mte3_v);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(ev_gout_mte3_mte2);
                    has_gout_inflight = true;
                }
            }
        }

        if (p.store_ht) {
            int64_t htOff = static_cast<int64_t>(task) * KD * VD + vColOff;
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
            AscendC::DataCopy(gHt[htOff], hFp32, cp128x64_f32_to_128);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID2);
        }
    }
    if (has_gout_inflight) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ev_gout_mte3_v);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(ev_gout_mte3_mte2);
    }
    if (has_amask_inflight) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ev_amask_mte3_v);
    }
    if (has_hpub_inflight) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ev_hpub_mte3_v);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(ev_hpub_mte3_mte2);
    }
    if (has_z_prev) {
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(ev_z_v_mte2);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
#endif
}

extern "C" int rtGetC2cCtrlAddr(uint64_t* addr, uint32_t* len);

void launch_gdn_mega_chunk_wy(
    uint32_t blockDim, void* stream,
    void* q, void* k, void* w, void* u, void* g, void* h0, void* cu_seqlens,
    void* z, void* norm_w, void* out, void* ht,
    void* ws_h_bf16, void* ws_wqh, void* ws_qk, void* ws_vnew,
    void* ws_amask, void* ws_hd, void* ws_oi,
    GdnChunkWyParams p)
{
    p.ws_h_bf16_addr = reinterpret_cast<uint64_t>(ws_h_bf16);
    p.ws_wqh_addr = reinterpret_cast<uint64_t>(ws_wqh);
    p.ws_qk_addr = reinterpret_cast<uint64_t>(ws_qk);
    p.ws_vnew_addr = reinterpret_cast<uint64_t>(ws_vnew);
    p.ws_amask_addr = reinterpret_cast<uint64_t>(ws_amask);
    p.ws_hd_addr = reinterpret_cast<uint64_t>(ws_hd);
    p.ws_oi_addr = reinterpret_cast<uint64_t>(ws_oi);
    uint64_t ffts_addr = 0;
    uint32_t ffts_len = 0;
    rtGetC2cCtrlAddr(&ffts_addr, &ffts_len);
    p.ffts_addr = ffts_addr;

    gdn_mega_chunk_wy_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(q),
        reinterpret_cast<uint8_t*>(k),
        reinterpret_cast<uint8_t*>(w),
        reinterpret_cast<uint8_t*>(u),
        reinterpret_cast<uint8_t*>(g),
        reinterpret_cast<uint8_t*>(h0),
        reinterpret_cast<uint8_t*>(cu_seqlens),
        reinterpret_cast<uint8_t*>(z),
        reinterpret_cast<uint8_t*>(norm_w),
        reinterpret_cast<uint8_t*>(out),
        reinterpret_cast<uint8_t*>(ht),
        p);
}
