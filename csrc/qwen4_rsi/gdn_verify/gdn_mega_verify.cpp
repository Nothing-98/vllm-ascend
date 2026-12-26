#include "kernel_operator.h"

namespace {
constexpr uint32_t HD = 128;          // K = V = 128
constexpr uint32_t MAX_L = 8;         // Supports speculative window L in [1..8] (MTP3 -> L=4)
constexpr uint32_t P_ROWS = 16;       // 2 * MAX_L = 16 (Cube M=16 aligned!)
constexpr uint32_t REPLAY_DIM = 257;  // [correction(128), norm_k(128), decay(1)]
constexpr float NORM_EPS = 1e-6f;

constexpr uint16_t FLAG_P_READY = 0;  // AIV (both subIds) -> AIC (ws_p[slot] ready)
constexpr uint16_t FLAG_Y_READY = 1;  // AIC -> AIV (ws_y[slot] ready)
constexpr uint16_t FLAG_DONE = 2;     // AIV -> AIC (ws_y[slot] read done, slot reusable)

constexpr int64_t SUB_ELEMS = P_ROWS * HD;        // 2048 elems
constexpr int64_t SLOT_ELEMS = 2 * SUB_ELEMS;     // 4096 elems
constexpr int64_t AIC_WS_ELEMS = 2 * SLOT_ELEMS;  // 8192 elems
} // namespace

struct GdnMegaVerifyParams {
    int32_t B;
    int32_t H_k;
    int32_t H_v;
    int32_t L_cap;
    int32_t null_block_id;
    int32_t use_qk_l2norm;
    int32_t use_gated_norm;
    int32_t norm_w_per_head;
    int32_t use_lazy_commit;
    float scale;
    float softplus_beta;
    float softplus_threshold;
    float norm_eps;
    int64_t state_slot_stride;
    int64_t replay_slot_stride;
    int64_t q_row_stride;
    int64_t k_row_stride;
    int64_t v_row_stride;
    int64_t z_row_stride;
    int64_t out_row_stride;
    int64_t a_row_stride;
    int64_t b_row_stride;
    uint64_t ws_p_addr;
    uint64_t ws_y_addr;
    uint64_t ffts_addr;
};

// WP-N1 Mega-GDN-Verify V2 (AscendC 1-AIC:2-AIV MIX):
// 1. GQA>=2 shared-P fast-path: sub0 & sub1 share exact same (req, i_k) -> AIC loads P ONCE into L0A!
// 2. Bulk DMA load of a[bos..eos, H_v] & b[bos..eos, H_v] -> eliminates 8 cold scalar GM stalls!
// 3. Single-shot batched G_mat & C_mat vector dot-product -> 1 V_S barrier instead of 8!
// 4. Direct DataCopyPad replay_cache store from corrF32/kF32 -> eliminates 1024-float UB scalar copy!
// 5. Cross-pair double-buffered L1S prefetch (4x32KB = 128KB L1) -> continuous HBM S0 streaming!
extern "C" __global__ __aicore__ void gdn_mega_verify_kernel(
    GM_ADDR a_log_gm,
    GM_ADDR a_gm,
    GM_ADDR b_gm,
    GM_ADDR dt_bias_gm,
    GM_ADDR q_gm,
    GM_ADDR k_gm,
    GM_ADDR v_gm,
    GM_ADDR state_gm,
    GM_ADDR replay_gm,
    GM_ADDR qsl_gm,
    GM_ADDR sidx_gm,
    GM_ADDR z_gm,
    GM_ADDR norm_w_gm,
    GM_ADDR out_gm,
    GM_ADDR prev_acc_gm,
    GdnMegaVerifyParams p)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    if (p.ffts_addr != 0) {
        AscendC::SetSyncBaseAddr(p.ffts_addr);
    }

    AscendC::GlobalTensor<int32_t> gQsl, gSidx;
    gQsl.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(qsl_gm));
    gSidx.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(sidx_gm));

    const int32_t num_tasks = p.B * p.H_v;
    const int32_t num_pairs = (num_tasks + 1) / 2;
    const int32_t gqa = p.H_v / p.H_k;
    const bool pair_shares_k = (gqa >= 2 && (p.H_v % 2 == 0));

#ifdef __DAV_C220_CUBE__
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::A1> l1PBuf;      // 2 * [16, 128] bf16 = 8 KB
    AscendC::TBuf<AscendC::TPosition::B1> l1SAllBuf;   // 4 * [128, 128] bf16 = 128 KB (2 ping-pong pairs!)
    AscendC::TBuf<AscendC::TPosition::A2> l0ABuf;      // [16, 128] bf16 = 4 KB
    AscendC::TBuf<AscendC::TPosition::B2> l0B0Buf;     // [128, 128] bf16 = 32 KB
    AscendC::TBuf<AscendC::TPosition::B2> l0B1Buf;     // [128, 128] bf16 = 32 KB
    AscendC::TBuf<AscendC::TPosition::CO1> l0CBuf;     // [16, 128] fp32 = 8 KB

    pipe.InitBuffer(l1PBuf, 2 * P_ROWS * HD * 2);
    pipe.InitBuffer(l1SAllBuf, 4 * HD * HD * 2);
    pipe.InitBuffer(l0ABuf, P_ROWS * HD * 2);
    pipe.InitBuffer(l0B0Buf, HD * HD * 2);
    pipe.InitBuffer(l0B1Buf, HD * HD * 2);
    pipe.InitBuffer(l0CBuf, P_ROWS * HD * 4);

    const auto ev_m_mte1_a = pipe.AllocEventID<AscendC::HardEvent::M_MTE1>();
    const auto ev_m_mte1_b0 = pipe.AllocEventID<AscendC::HardEvent::M_MTE1>();
    const auto ev_m_mte1_b1 = pipe.AllocEventID<AscendC::HardEvent::M_MTE1>();
    const auto ev_fix_m = pipe.AllocEventID<AscendC::HardEvent::FIX_M>();
    const auto ev_mte1_mte2_p = pipe.AllocEventID<AscendC::HardEvent::MTE1_MTE2>();
    const auto ev_mte1_mte2_s0 = pipe.AllocEventID<AscendC::HardEvent::MTE1_MTE2>();
    const auto ev_mte1_mte2_s1 = pipe.AllocEventID<AscendC::HardEvent::MTE1_MTE2>();
    const auto ev_mte2_mte1_s0 = pipe.AllocEventID<AscendC::HardEvent::MTE2_MTE1>();
    const auto ev_mte2_mte1_s1 = pipe.AllocEventID<AscendC::HardEvent::MTE2_MTE1>();
    const auto ev_mte2_mte1_p = pipe.AllocEventID<AscendC::HardEvent::MTE2_MTE1>();

    auto l1P = l1PBuf.Get<bfloat16_t>();
    auto l1SAll = l1SAllBuf.Get<bfloat16_t>();
    auto l0A = l0ABuf.Get<bfloat16_t>();
    auto l0B0 = l0B0Buf.Get<bfloat16_t>();
    auto l0B1 = l0B1Buf.Get<bfloat16_t>();
    auto l0C = l0CBuf.Get<float>();

    AscendC::GlobalTensor<bfloat16_t> gState, gWsP;
    AscendC::GlobalTensor<float> gWsY;
    gState.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(state_gm));
    gWsP.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p.ws_p_addr));
    gWsY.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(p.ws_y_addr));

    const uint32_t aicId = AscendC::GetBlockIdx();
    const uint32_t aicNum = AscendC::GetBlockNum();
    const int64_t wsBase = static_cast<int64_t>(aicId) * AIC_WS_ELEMS;

    bool has_m_a = false, has_m_b0 = false, has_m_b1 = false, has_fix = false;
    bool has_l1p = false;
    bool has_l1s_used[2] = {false, false};

    auto decode_pair = [&](int32_t pr, bool& v0, bool& v1, int64_t& off0, int64_t& off1) __aicore__ {
        int32_t t0 = pr * 2;
        int32_t t1 = pr * 2 + 1;
        int32_t req0 = t0 / p.H_v, h0 = t0 % p.H_v;
        int32_t sidx0 = (t0 < num_tasks) ? gSidx.GetValue(req0) : (p.null_block_id - 1);
        int32_t qlen0 = (t0 < num_tasks) ? (gQsl.GetValue(req0 + 1) - gQsl.GetValue(req0)) : 0;
        v0 = (t0 < num_tasks && sidx0 > p.null_block_id && qlen0 > 0);
        off0 = v0 ? (static_cast<int64_t>(sidx0) * p.state_slot_stride + static_cast<int64_t>(h0) * HD * HD) : 0;

        int32_t req1 = (t1 < num_tasks) ? (t1 / p.H_v) : 0;
        int32_t h1 = (t1 < num_tasks) ? (t1 % p.H_v) : 0;
        int32_t sidx1 = (t1 < num_tasks) ? gSidx.GetValue(req1) : (p.null_block_id - 1);
        int32_t qlen1 = (t1 < num_tasks) ? (gQsl.GetValue(req1 + 1) - gQsl.GetValue(req1)) : 0;
        v1 = (t1 < num_tasks && sidx1 > p.null_block_id && qlen1 > 0);
        off1 = v1 ? (static_cast<int64_t>(sidx1) * p.state_slot_stride + static_cast<int64_t>(h1) * HD * HD) : 0;
    };

    auto prefetch_pair_s0 = [&](int32_t s_slot, bool v0, bool v1, int64_t off0, int64_t off1) __aicore__ {
        if (!v0 && !v1) return;
        if (has_l1s_used[s_slot]) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(s_slot == 0 ? ev_mte1_mte2_s0 : ev_mte1_mte2_s1);
            has_l1s_used[s_slot] = false;
        }
        AscendC::Nd2NzParams ndS{1, HD, HD, 0, HD, HD, 1, 0};
        const int64_t base = static_cast<int64_t>(s_slot) * 2 * HD * HD;
        if (v0) AscendC::DataCopy(l1SAll[base], gState[off0], ndS);
        if (v1) AscendC::DataCopy(l1SAll[base + HD * HD], gState[off1], ndS);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(s_slot == 0 ? ev_mte2_mte1_s0 : ev_mte2_mte1_s1);
    };

    // Prime pipeline with pair 0's S0 prefetch (only when use_lazy_commit == 0)
    bool cur_v0 = false, cur_v1 = false;
    int64_t cur_off0 = 0, cur_off1 = 0;
    int32_t first_pair = static_cast<int32_t>(aicId);
    if (first_pair < num_pairs) {
        decode_pair(first_pair, cur_v0, cur_v1, cur_off0, cur_off1);
        if (!p.use_lazy_commit) {
            prefetch_pair_s0(0, cur_v0, cur_v1, cur_off0, cur_off1);
        }
    }

    int32_t iter = 0;
    for (int32_t pair = first_pair; pair < num_pairs; pair += static_cast<int32_t>(aicNum), ++iter) {
        const int32_t slot = iter & 1;
        const int64_t slotBase = wsBase + static_cast<int64_t>(slot) * SLOT_ELEMS;

        int32_t next_pair = pair + static_cast<int32_t>(aicNum);
        bool nxt_v0 = false, nxt_v1 = false;
        int64_t nxt_off0 = 0, nxt_off1 = 0;
        if (next_pair < num_pairs) {
            decode_pair(next_pair, nxt_v0, nxt_v1, nxt_off0, nxt_off1);
            if (!p.use_lazy_commit) {
                prefetch_pair_s0(slot ^ 1, nxt_v0, nxt_v1, nxt_off0, nxt_off1);
            }
        }

        AscendC::CrossCoreWaitFlag(FLAG_P_READY);
        if (iter >= 2) {
            AscendC::CrossCoreWaitFlag(FLAG_DONE);
        }

        if (cur_v0 || cur_v1) {
            if (p.use_lazy_commit) {
                prefetch_pair_s0(slot, cur_v0, cur_v1, cur_off0, cur_off1);
            }
            if (has_l1p) { AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(ev_mte1_mte2_p); has_l1p = false; }
            AscendC::Nd2NzParams ndP{1, P_ROWS, HD, 0, HD, P_ROWS, 1, 0};
            if (cur_v0) AscendC::DataCopy(l1P[0], gWsP[slotBase], ndP);
            if (cur_v1 && !pair_shares_k) AscendC::DataCopy(l1P[SUB_ELEMS], gWsP[slotBase + SUB_ELEMS], ndP);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(ev_mte2_mte1_p);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(ev_mte2_mte1_p);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(slot == 0 ? ev_mte2_mte1_s0 : ev_mte2_mte1_s1);
        }

        const int64_t l1sBase = static_cast<int64_t>(slot) * 2 * HD * HD;
        const bool reuse_l0a = (pair_shares_k && cur_v0 && cur_v1);

        // ---- Sub-task 0 ----
        if (cur_v0) {
            if (has_m_a) { AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(ev_m_mte1_a); has_m_a = false; }
            if (has_m_b0) { AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(ev_m_mte1_b0); has_m_b0 = false; }
            {
                AscendC::LoadData2DParams ldP{0, HD / 16, 1, 0, 0, false, 0};
                AscendC::LoadData(l0A, l1P[0], ldP);
                if (reuse_l0a || !cur_v1) {
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(ev_mte1_mte2_p);
                    has_l1p = true;
                }
                AscendC::LoadData2DParams ldSt{0, HD / 16, 1, 0, 0, false, 0};
                for (uint32_t ki = 0; ki < HD / 16; ++ki) {
                    AscendC::LoadData(l0B0[ki * 16 * HD], l1SAll[l1sBase + ki * HD * 16], ldSt);
                }
                if (!cur_v1) {
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(slot == 0 ? ev_mte1_mte2_s0 : ev_mte1_mte2_s1);
                    has_l1s_used[slot] = true;
                }
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);
            if (has_fix) { AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(ev_fix_m); has_fix = false; }
            {
                AscendC::MmadParams mm;
                mm.m = P_ROWS; mm.n = HD; mm.k = HD; mm.cmatrixInitVal = true;
                AscendC::Mmad(l0C, l0A, l0B0, mm);
            }
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
            if (!reuse_l0a) {
                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(ev_m_mte1_a);
                has_m_a = true;
            }
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(ev_m_mte1_b0);
            has_m_b0 = true;
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
            {
                AscendC::FixpipeParamsV220 fp;
                fp.mSize = P_ROWS; fp.nSize = HD;
                fp.srcStride = P_ROWS; fp.dstStride = HD;
                fp.quantPre = QuantMode_t::NoQuant; fp.reluEn = false; fp.unitFlag = 0;
                AscendC::Fixpipe<float, float, AscendC::CFG_ROW_MAJOR>(gWsY[slotBase], l0C, fp);
            }
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(ev_fix_m);
            has_fix = true;
        }

        // ---- Sub-task 1 (Reuses l0A directly when GQA>=2!) ----
        if (cur_v1) {
            if (!reuse_l0a && has_m_a) { AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(ev_m_mte1_a); has_m_a = false; }
            if (has_m_b1) { AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(ev_m_mte1_b1); has_m_b1 = false; }
            {
                if (!reuse_l0a) {
                    AscendC::LoadData2DParams ldP{0, HD / 16, 1, 0, 0, false, 0};
                    AscendC::LoadData(l0A, l1P[pair_shares_k ? 0 : SUB_ELEMS], ldP);
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(ev_mte1_mte2_p);
                    has_l1p = true;
                }
                AscendC::LoadData2DParams ldSt{0, HD / 16, 1, 0, 0, false, 0};
                for (uint32_t ki = 0; ki < HD / 16; ++ki) {
                    AscendC::LoadData(l0B1[ki * 16 * HD], l1SAll[l1sBase + HD * HD + ki * HD * 16], ldSt);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(slot == 0 ? ev_mte1_mte2_s0 : ev_mte1_mte2_s1);
                has_l1s_used[slot] = true;
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID1);
            if (has_fix) { AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(ev_fix_m); has_fix = false; }
            {
                AscendC::MmadParams mm;
                mm.m = P_ROWS; mm.n = HD; mm.k = HD; mm.cmatrixInitVal = true;
                AscendC::Mmad(l0C, l0A, l0B1, mm);
            }
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(EVENT_ID1);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(ev_m_mte1_a);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(ev_m_mte1_b1);
            has_m_a = true;
            has_m_b1 = true;
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EVENT_ID1);
            {
                AscendC::FixpipeParamsV220 fp;
                fp.mSize = P_ROWS; fp.nSize = HD;
                fp.srcStride = P_ROWS; fp.dstStride = HD;
                fp.quantPre = QuantMode_t::NoQuant; fp.reluEn = false; fp.unitFlag = 0;
                AscendC::Fixpipe<float, float, AscendC::CFG_ROW_MAJOR>(gWsY[slotBase + SUB_ELEMS], l0C, fp);
            }
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(ev_fix_m);
            has_fix = true;
        }
        AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(FLAG_Y_READY);

        cur_v0 = nxt_v0; cur_v1 = nxt_v1; cur_off0 = nxt_off0; cur_off1 = nxt_off1;
    }

    int32_t tail_waits = (iter >= 2) ? 2 : iter;
    for (int32_t tw = 0; tw < tail_waits; ++tw) {
        AscendC::CrossCoreWaitFlag(FLAG_DONE);
    }
    if (has_m_a) AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(ev_m_mte1_a);
    if (has_m_b0) AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(ev_m_mte1_b0);
    if (has_m_b1) AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(ev_m_mte1_b1);
    if (has_fix) AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(ev_fix_m);
    if (has_l1p) AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(ev_mte1_mte2_p);
    if (has_l1s_used[0]) AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(ev_mte1_mte2_s0);
    if (has_l1s_used[1]) AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(ev_mte1_mte2_s1);
    AscendC::PipeBarrier<PIPE_ALL>();
#endif

#ifdef __DAV_C220_VEC__
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> qBf16Buf;    // [8, 128] bf16 = 2 KB
    AscendC::TBuf<AscendC::TPosition::VECCALC> kBf16Buf;    // [8, 128] bf16 = 2 KB
    AscendC::TBuf<AscendC::TPosition::VECCALC> vBf16Buf;    // [8, 128] bf16 = 2 KB
    AscendC::TBuf<AscendC::TPosition::VECCALC> zBf16Buf;    // [8, 128] bf16 = 2 KB
    AscendC::TBuf<AscendC::TPosition::VECCALC> wBf16Buf;    // [128] bf16 = 256 B
    AscendC::TBuf<AscendC::TPosition::VECCALC> abBf16Buf;   // 2 * [8, 32] bf16 = 1 KB (bulk load a & b!)
    AscendC::TBuf<AscendC::TPosition::VECCALC> pBf16Buf;    // [16, 128] bf16 = 4 KB
    AscendC::TBuf<AscendC::TPosition::VECCALC> qF32Buf;     // [8, 128] fp32 = 4 KB
    AscendC::TBuf<AscendC::TPosition::VECCALC> kF32Buf;     // [8, 128] fp32 = 4 KB
    AscendC::TBuf<AscendC::TPosition::VECCALC> vF32Buf;     // [8, 128] fp32 = 4 KB
    AscendC::TBuf<AscendC::TPosition::VECCALC> zF32Buf;     // [8, 128] fp32 = 4 KB
    AscendC::TBuf<AscendC::TPosition::VECCALC> wF32Buf;     // [128] fp32 = 512 B
    AscendC::TBuf<AscendC::TPosition::VECCALC> yF32Buf;     // [16, 128] fp32 = 8 KB
    AscendC::TBuf<AscendC::TPosition::VECCALC> corrBuf;     // [8, 128] fp32 = 4 KB
    AscendC::TBuf<AscendC::TPosition::VECCALC> outF32Buf;   // [8, 128] fp32 = 4 KB
    AscendC::TBuf<AscendC::TPosition::VECCALC> outBf16Buf;  // [8, 128] bf16 = 2 KB
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpBuf;      // [64, 128] fp32 = 32 KB (batches ALL LxL dot products in 1 shot!)
    AscendC::TBuf<AscendC::TPosition::VECCALC> redBuf;      // [64] fp32 = 256 B
    AscendC::TBuf<AscendC::TPosition::VECCALC> decUbBuf;    // [16] fp32 = 64 B (for DataCopyPad decay)
    AscendC::TBuf<AscendC::TPosition::VECCALC> alogBuf;     // [64] fp32 = 256 B
    AscendC::TBuf<AscendC::TPosition::VECCALC> biasBuf;     // [64] fp32 = 256 B
    AscendC::TBuf<AscendC::TPosition::VECCALC> prevKBuf;    // [4, 128] fp32 = 2 KB
    AscendC::TBuf<AscendC::TPosition::VECCALC> prevDecBuf;  // [8, 8] fp32 = 256 B
    AscendC::TBuf<AscendC::TPosition::VECCALC> cBrcbBuf;    // [64, 8] fp32 = 2 KB
    AscendC::TBuf<AscendC::TPosition::VECCALC> sInBuf;      // 2 * [64, 128] bf16 = 32 KB
    AscendC::TBuf<AscendC::TPosition::VECCALC> sOutBuf;     // 2 * [64, 128] bf16 = 32 KB
    AscendC::TBuf<AscendC::TPosition::VECCALC> sFp32Buf;    // [64, 128] fp32 = 32 KB

    pipe.InitBuffer(qBf16Buf, MAX_L * HD * 2);
    pipe.InitBuffer(kBf16Buf, MAX_L * HD * 2);
    pipe.InitBuffer(vBf16Buf, MAX_L * HD * 2);
    pipe.InitBuffer(zBf16Buf, MAX_L * HD * 2);
    pipe.InitBuffer(wBf16Buf, HD * 2);
    pipe.InitBuffer(abBf16Buf, 2 * MAX_L * 64 * 2);
    pipe.InitBuffer(pBf16Buf, P_ROWS * HD * 2);
    pipe.InitBuffer(qF32Buf, MAX_L * HD * 4);
    pipe.InitBuffer(kF32Buf, MAX_L * HD * 4);
    pipe.InitBuffer(vF32Buf, MAX_L * HD * 4);
    pipe.InitBuffer(zF32Buf, MAX_L * HD * 4);
    pipe.InitBuffer(wF32Buf, HD * 4);
    pipe.InitBuffer(yF32Buf, P_ROWS * HD * 4);
    pipe.InitBuffer(corrBuf, MAX_L * HD * 4);
    pipe.InitBuffer(outF32Buf, MAX_L * HD * 4);
    pipe.InitBuffer(outBf16Buf, MAX_L * HD * 2);
    pipe.InitBuffer(tmpBuf, 64 * HD * 4);
    pipe.InitBuffer(redBuf, 64 * 4);
    pipe.InitBuffer(decUbBuf, 64 * 4);
    pipe.InitBuffer(alogBuf, 64 * 4);
    pipe.InitBuffer(biasBuf, 64 * 4);
    pipe.InitBuffer(prevKBuf, 4 * HD * 4);
    pipe.InitBuffer(prevDecBuf, MAX_L * 8 * 4);
    pipe.InitBuffer(cBrcbBuf, 64 * 8 * 4);
    pipe.InitBuffer(sInBuf, 2 * 64 * HD * 2);
    pipe.InitBuffer(sOutBuf, 2 * 64 * HD * 2);
    pipe.InitBuffer(sFp32Buf, 64 * HD * 4);
    // Total UB ~ 182.0 KB < 192 KB!

    auto qBf16 = qBf16Buf.Get<bfloat16_t>();
    auto kBf16 = kBf16Buf.Get<bfloat16_t>();
    auto vBf16 = vBf16Buf.Get<bfloat16_t>();
    auto zBf16 = zBf16Buf.Get<bfloat16_t>();
    auto wBf16 = wBf16Buf.Get<bfloat16_t>();
    auto abU16 = abBf16Buf.Get<uint16_t>();
    auto pBf16 = pBf16Buf.Get<bfloat16_t>();
    auto qF32 = qF32Buf.Get<float>();
    auto kF32 = kF32Buf.Get<float>();
    auto vF32 = vF32Buf.Get<float>();
    auto zF32 = zF32Buf.Get<float>();
    auto wF32 = wF32Buf.Get<float>();
    auto yF32 = yF32Buf.Get<float>();
    auto corrF32 = corrBuf.Get<float>();
    auto outF32 = outF32Buf.Get<float>();
    auto outBf16 = outBf16Buf.Get<bfloat16_t>();
    auto tmpF32 = tmpBuf.Get<float>();
    auto redF32 = redBuf.Get<float>();
    auto decUb = decUbBuf.Get<float>();
    auto alogF32 = alogBuf.Get<float>();
    auto biasF32 = biasBuf.Get<float>();
    auto prevKF32 = prevKBuf.Get<float>();
    auto prevDecUb = prevDecBuf.Get<float>();
    auto cBrcb = cBrcbBuf.Get<float>();
    auto sInAll = sInBuf.Get<bfloat16_t>();
    auto sOutAll = sOutBuf.Get<bfloat16_t>();
    auto sFp32 = sFp32Buf.Get<float>();

    AscendC::GlobalTensor<float> gAlog, gBias, gReplay, gWsY;
    AscendC::GlobalTensor<uint16_t> gA, gB;
    AscendC::GlobalTensor<bfloat16_t> gQ, gK, gV, gZ, gNormW, gOut, gWsP, gState;
    AscendC::GlobalTensor<int32_t> gPrevAcc;
    gAlog.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(a_log_gm));
    gBias.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dt_bias_gm));
    gA.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(a_gm));
    gB.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(b_gm));
    gQ.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(q_gm));
    gK.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(k_gm));
    gV.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(v_gm));
    gZ.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(z_gm));
    gNormW.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(norm_w_gm));
    gOut.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out_gm));
    gReplay.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(replay_gm));
    gWsP.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p.ws_p_addr));
    gWsY.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(p.ws_y_addr));
    gState.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(state_gm));
    if (p.use_lazy_commit) {
        gPrevAcc.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(prev_acc_gm));
    }

    const int32_t hv_aligned = ((p.H_v + 7) / 8) * 8;
    AscendC::DataCopy(alogF32, gAlog, hv_aligned);
    AscendC::DataCopy(biasF32, gBias, hv_aligned);
    if (p.use_gated_norm && p.norm_w_per_head == 0) {
        AscendC::DataCopy(wBf16, gNormW, HD);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID3);
        AscendC::Cast(wF32, wBf16, AscendC::RoundMode::CAST_NONE, HD);
        AscendC::PipeBarrier<PIPE_V>();
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::Exp(alogF32, alogF32, hv_aligned);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls(alogF32, alogF32, -1.0f, hv_aligned);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

    const uint32_t aivIdx = AscendC::GetBlockIdx();
    const uint32_t aicId = aivIdx / 2;
    const uint32_t subId = AscendC::GetSubBlockIdx();
    const uint32_t aicNum = AscendC::GetBlockNum();
    const int64_t wsBase = static_cast<int64_t>(aicId) * AIC_WS_ELEMS;
    const int64_t stride_q   = p.q_row_stride;
    const int64_t stride_k   = p.k_row_stride;
    const int64_t stride_v   = p.v_row_stride;
    const int64_t stride_z   = p.z_row_stride;
    const int64_t stride_out = p.out_row_stride;
    const int64_t stride_a   = p.a_row_stride;
    const int64_t stride_b   = p.b_row_stride;
    const int32_t ab_ub_stride_a = (stride_a == p.H_v) ? p.H_v : ((p.H_v + 15) & (~15));
    const int32_t ab_ub_stride_b = (stride_b == p.H_v) ? p.H_v : ((p.H_v + 15) & (~15));
    const bool skip_p_write = (pair_shares_k && subId == 1);

    const auto ev_out_mte3 = pipe.AllocEventID<AscendC::HardEvent::MTE3_V>();
    const auto ev_out_mte3_mte2 = pipe.AllocEventID<AscendC::HardEvent::MTE3_MTE2>();
    const auto ev_p_mte3 = pipe.AllocEventID<AscendC::HardEvent::MTE3_V>();
    const auto ev_s_mte3_0 = pipe.AllocEventID<AscendC::HardEvent::MTE3_V>();
    const auto ev_s_mte3_1 = pipe.AllocEventID<AscendC::HardEvent::MTE3_V>();
    bool has_out_mte3 = false;
    bool has_out_mte3_mte2 = false;
    bool has_p_mte3 = false;
    bool has_s_mte3[2] = {false, false};

    // Helper: lazy-commit one task (S0 -> S1 in UB -> async MTE3 gState).
    // Uses corrF32 (free before Phase 4!), prevKF32, prevDecUb, tmpF32 (free after Phase 2!),
    // cBrcb, sInAll, sOutAll, sFp32. Leaves kF32, qF32, vF32, zF32, decUb untouched!
    int32_t pf_prev_acc = 0;
    int64_t pf_sBase = 0;

    auto prefetch_commit_task = [&](int32_t c_task) __aicore__ {
        pf_prev_acc = 0;
        if (!p.use_lazy_commit || c_task >= num_tasks) return;
        const int32_t c_req = c_task / p.H_v;
        const int32_t c_ih = c_task % p.H_v;
        const int32_t c_bos = gQsl.GetValue(c_req);
        const int32_t c_eos = gQsl.GetValue(c_req + 1);
        const int32_t c_sidx = gSidx.GetValue(c_req);
        if ((c_eos - c_bos) <= 0 || c_sidx <= p.null_block_id) return;
        int32_t prev_acc = gPrevAcc.GetValue(c_sidx);
        if (prev_acc > p.L_cap) prev_acc = p.L_cap;
        if (prev_acc > 4) prev_acc = 4;
        if (prev_acc <= 0) return;

        constexpr uint32_t HALF_V = 64;
        constexpr uint32_t HALF_ELEMS = HALF_V * HD;
        pf_prev_acc = prev_acc;
        pf_sBase = static_cast<int64_t>(c_sidx) * p.state_slot_stride +
                   static_cast<int64_t>(c_ih) * HD * HD;
        const int64_t rBase = static_cast<int64_t>(c_sidx) * p.replay_slot_stride +
                              static_cast<int64_t>(c_ih) * p.L_cap * REPLAY_DIM;
        AscendC::DataCopyExtParams cp128{1, HD * 4, 0, 0, 0};
        AscendC::DataCopyExtParams cp1{1, 4, 0, 0, 0};
        AscendC::DataCopyPadExtParams<float> pad0{false, 0, 0, 0};
        AscendC::DataCopyPadExtParams<float> pad1{true, 0, 7, 0.0f};

        AscendC::DataCopy(sInAll[0], gState[pf_sBase], HALF_ELEMS);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID5);
        AscendC::DataCopy(sInAll[HALF_ELEMS], gState[pf_sBase + HALF_ELEMS], HALF_ELEMS);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID6);
        for (int32_t t = 0; t < prev_acc; ++t) {
            int64_t rt = rBase + static_cast<int64_t>(t) * REPLAY_DIM;
            AscendC::DataCopyPad(prevDecUb[t * 8], gReplay[rt + 2 * HD], cp1, pad1);
            AscendC::DataCopyPad(corrF32[t * HD], gReplay[rt], cp128, pad0);
            AscendC::DataCopyPad(prevKF32[t * HD], gReplay[rt + HD], cp128, pad0);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID7);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID7);
    };

    auto finish_commit_task = [&]() __aicore__ {
        if (pf_prev_acc <= 0) return;
        const int32_t prev_acc = pf_prev_acc;
        pf_prev_acc = 0;
        constexpr uint32_t HALF_V = 64;
        constexpr uint32_t HALF_ELEMS = HALF_V * HD;
        AscendC::BinaryRepeatParams outerParams(1, 1, 0, 16, 0, 1);

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID7);
        float pd_arr[4], pw_arr[4];
        float p_alpha = 1.0f;
        for (int32_t t = 0; t < prev_acc; ++t) {
            pd_arr[t] = prevDecUb.GetValue(t * 8);
            p_alpha *= pd_arr[t];
        }
        float psuf = 1.0f;
        for (int32_t t = prev_acc - 1; t >= 0; --t) {
            pw_arr[t] = psuf;
            psuf *= pd_arr[t];
        }

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID7);
        for (int32_t t = 0; t < prev_acc - 1; ++t) {
            AscendC::Muls(corrF32[t * HD], corrF32[t * HD], pw_arr[t], HD);
        }
        if (prev_acc > 1) AscendC::PipeBarrier<PIPE_V>();

        for (int32_t hh = 0; hh < 2; ++hh) {
            const uint32_t s = static_cast<uint32_t>(hh);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(hh == 0 ? EVENT_ID5 : EVENT_ID6);
            AscendC::Cast(sFp32, sInAll[s * HALF_ELEMS], AscendC::RoundMode::CAST_NONE, HALF_ELEMS);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(sFp32, sFp32, p_alpha, HALF_ELEMS);
            AscendC::PipeBarrier<PIPE_V>();

            const uint32_t v_base = s * HALF_V;
            for (int32_t t = 0; t < prev_acc; ++t) {
                AscendC::Brcb(cBrcb, corrF32[t * HD + v_base], 8, AscendC::BrcbRepeatParams(1, 8));
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(tmpF32[0], prevKF32[t * HD], cBrcb, 64, HALF_V, outerParams);
                AscendC::Mul(tmpF32[64], prevKF32[t * HD + 64], cBrcb, 64, HALF_V, outerParams);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(sFp32, sFp32, tmpF32, HALF_ELEMS);
                AscendC::PipeBarrier<PIPE_V>();
            }

            if (has_s_mte3[hh]) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(hh == 0 ? ev_s_mte3_0 : ev_s_mte3_1);
                has_s_mte3[hh] = false;
            }
            AscendC::Cast(sOutAll[s * HALF_ELEMS], sFp32, AscendC::RoundMode::CAST_RINT, HALF_ELEMS);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(hh == 0 ? EVENT_ID5 : EVENT_ID6);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(hh == 0 ? EVENT_ID5 : EVENT_ID6);
            AscendC::DataCopy(gState[pf_sBase + s * HALF_ELEMS], sOutAll[s * HALF_ELEMS], HALF_ELEMS);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(hh == 0 ? ev_s_mte3_0 : ev_s_mte3_1);
            has_s_mte3[hh] = true;
        }
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID5);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID5);
    };

    auto lazy_commit_task = [&](int32_t c_task) __aicore__ {
        prefetch_commit_task(c_task);
        finish_commit_task();
    };

    auto bf16_to_f32 = [](uint16_t raw) __aicore__ -> float {
        uint32_t bits = static_cast<uint32_t>(raw) << 16;
        return *reinterpret_cast<float*>(&bits);
    };
    __ubuf__ uint16_t* pAb = reinterpret_cast<__ubuf__ uint16_t*>(abU16.GetPhyAddr());

    // Prime first task's lazy commit so pair 0's S1 is ready before iter 0's FLAG_P_READY!
    if (static_cast<int32_t>(aicId) < num_pairs) {
        lazy_commit_task(static_cast<int32_t>(aicId) * 2 + static_cast<int32_t>(subId));
    }

    int32_t iter = 0;
    for (int32_t pair = static_cast<int32_t>(aicId); pair < num_pairs; pair += static_cast<int32_t>(aicNum), ++iter) {
        const int32_t slot = iter & 1;
        const int64_t subBase = wsBase + static_cast<int64_t>(slot) * SLOT_ELEMS + static_cast<int64_t>(subId) * SUB_ELEMS;
        const int32_t task = pair * 2 + static_cast<int32_t>(subId);

        if (task >= num_tasks) {
            AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(FLAG_P_READY);
            AscendC::CrossCoreWaitFlag(FLAG_Y_READY);
            AscendC::CrossCoreSetFlag<0x2, PIPE_MTE2>(FLAG_DONE);
            continue;
        }

        const int32_t req = task / p.H_v;
        const int32_t i_h = task % p.H_v;
        const int32_t i_k = i_h / gqa;
        const int32_t bos = gQsl.GetValue(req);
        const int32_t eos = gQsl.GetValue(req + 1);
        const int32_t qlen = eos - bos;
        const int32_t sidx = gSidx.GetValue(req);

        if (qlen <= 0 || sidx <= p.null_block_id) {
            if (has_out_mte3_mte2) { AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(ev_out_mte3_mte2); has_out_mte3_mte2 = false; }
            if (qlen > 0 && sidx <= p.null_block_id) {
                if (has_out_mte3) { AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ev_out_mte3); has_out_mte3 = false; }
                AscendC::Duplicate(outF32, 0.0f, qlen * HD);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(outBf16, outF32, AscendC::RoundMode::CAST_RINT, qlen * HD);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::DataCopyParams cpOut{static_cast<uint16_t>(qlen), (HD * 2) / 32, 0, static_cast<uint16_t>(((stride_out - HD) * 2) / 32)};
                AscendC::DataCopy(gOut[static_cast<int64_t>(bos) * stride_out + static_cast<int64_t>(i_h) * HD], outBf16, cpOut);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ev_out_mte3);
                has_out_mte3 = true;
            }
            AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(FLAG_P_READY);
            lazy_commit_task((pair + static_cast<int32_t>(aicNum)) * 2 + static_cast<int32_t>(subId));
            AscendC::CrossCoreWaitFlag(FLAG_Y_READY);
            AscendC::CrossCoreSetFlag<0x2, PIPE_MTE2>(FLAG_DONE);
            continue;
        }

        // Wait previous replay/out MTE3 (both V and MTE2) before overwriting kF32/corrF32/outBf16!
        if (has_out_mte3) { AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ev_out_mte3); has_out_mte3 = false; }
        if (has_out_mte3_mte2) { AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(ev_out_mte3_mte2); has_out_mte3_mte2 = false; }

        // ---- Phase 1: Bulk DMA load Q, K, V, Z, a, b + PREFETCH next_pair's S0 & prev_replay! ----
        prefetch_commit_task((pair + static_cast<int32_t>(aicNum)) * 2 + static_cast<int32_t>(subId));
        {
            AscendC::DataCopyParams cpQ{static_cast<uint16_t>(qlen), (HD * 2) / 32, static_cast<uint16_t>(((stride_q - HD) * 2) / 32), 0};
            AscendC::DataCopyParams cpK{static_cast<uint16_t>(qlen), (HD * 2) / 32, static_cast<uint16_t>(((stride_k - HD) * 2) / 32), 0};
            AscendC::DataCopy(qBf16, gQ[static_cast<int64_t>(bos) * stride_q + static_cast<int64_t>(i_k) * HD], cpQ);
            AscendC::DataCopy(kBf16, gK[static_cast<int64_t>(bos) * stride_k + static_cast<int64_t>(i_k) * HD], cpK);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

            // Bulk DMA load a[bos..eos-1, H_v] & b[bos..eos-1, H_v] (supports native 2D strided views!)
            AscendC::DataCopyPadExtParams<uint16_t> padAB{false, 0, 0, 0};
            if (stride_a == p.H_v) {
                AscendC::DataCopyExtParams cpA{1, static_cast<uint32_t>(qlen * p.H_v * 2), 0, 0, 0};
                AscendC::DataCopyPad(abU16[0], gA[static_cast<int64_t>(bos) * stride_a], cpA, padAB);
            } else {
                AscendC::DataCopyExtParams cpA{static_cast<uint16_t>(qlen), static_cast<uint32_t>(p.H_v * 2), static_cast<uint32_t>((stride_a - p.H_v) * 2), 0, 0};
                AscendC::DataCopyPad(abU16[0], gA[static_cast<int64_t>(bos) * stride_a], cpA, padAB);
            }
            if (stride_b == p.H_v) {
                AscendC::DataCopyExtParams cpB{1, static_cast<uint32_t>(qlen * p.H_v * 2), 0, 0, 0};
                AscendC::DataCopyPad(abU16[MAX_L * 64], gB[static_cast<int64_t>(bos) * stride_b], cpB, padAB);
            } else {
                AscendC::DataCopyExtParams cpB{static_cast<uint16_t>(qlen), static_cast<uint32_t>(p.H_v * 2), static_cast<uint32_t>((stride_b - p.H_v) * 2), 0, 0};
                AscendC::DataCopyPad(abU16[MAX_L * 64], gB[static_cast<int64_t>(bos) * stride_b], cpB, padAB);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);

            AscendC::DataCopyParams cpV{static_cast<uint16_t>(qlen), (HD * 2) / 32, static_cast<uint16_t>(((stride_v - HD) * 2) / 32), 0};
            AscendC::DataCopy(vBf16, gV[static_cast<int64_t>(bos) * stride_v + static_cast<int64_t>(i_h) * HD], cpV);
            if (p.use_gated_norm) {
                AscendC::DataCopyParams cpZ{static_cast<uint16_t>(qlen), (HD * 2) / 32, static_cast<uint16_t>(((stride_z - HD) * 2) / 32), 0};
                AscendC::DataCopy(zBf16, gZ[static_cast<int64_t>(bos) * stride_z + static_cast<int64_t>(i_h) * HD], cpZ);
                if (p.norm_w_per_head) {
                    AscendC::DataCopy(wBf16, gNormW[static_cast<int64_t>(i_h) * HD], HD);
                }
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
        }

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::Cast(qF32, qBf16, AscendC::RoundMode::CAST_NONE, qlen * HD);
        AscendC::Cast(kF32, kBf16, AscendC::RoundMode::CAST_NONE, qlen * HD);
        AscendC::PipeBarrier<PIPE_V>();

        if (p.use_qk_l2norm) {
            // Compute K^2 and Q^2 together in tmpF32[0..2*qlen-1], ONE single WholeReduceSum + ONE V_S!
            AscendC::BinaryRepeatParams fold128{1, 1, 1, 16, 16, 16};
            AscendC::Mul(tmpF32[0], kF32, kF32, qlen * HD);
            AscendC::Mul(tmpF32[qlen * HD], qF32, qF32, qlen * HD);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(tmpF32[0], tmpF32[0], tmpF32[64], 64, static_cast<uint8_t>(2 * qlen), fold128);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::WholeReduceSum(redF32, tmpF32, 64, 2 * qlen, 1, 1, 16);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Adds(redF32, redF32, NORM_EPS, 2 * qlen);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Rsqrt(redF32, redF32, 2 * qlen);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
            for (int32_t t = 0; t < qlen; ++t) {
                AscendC::Muls(kF32[t * HD], kF32[t * HD], redF32.GetValue(t), HD);
                AscendC::Muls(qF32[t * HD], qF32[t * HD], redF32.GetValue(qlen + t) * p.scale, HD);
            }
            AscendC::PipeBarrier<PIPE_V>();
        } else {
            AscendC::Muls(qF32, qF32, p.scale, qlen * HD);
            AscendC::PipeBarrier<PIPE_V>();
        }

        if (!skip_p_write) {
            if (has_p_mte3) { AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ev_p_mte3); has_p_mte3 = false; }
            AscendC::Cast(pBf16[0], kF32, AscendC::RoundMode::CAST_RINT, qlen * HD);
            AscendC::Cast(pBf16[MAX_L * HD], qF32, AscendC::RoundMode::CAST_RINT, qlen * HD);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
            AscendC::DataCopy(gWsP[subBase], pBf16, P_ROWS * HD);
            AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(FLAG_P_READY);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ev_p_mte3);
            has_p_mte3 = true;
        } else {
            // subId=1 shares P with subId=0 -> immediately signal FLAG_P_READY!
            AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(FLAG_P_READY);
        }

        // ---- Phase 2 (OVERLAPPED WITH AIC CUBE!): ONE-SHOT Batched G_mat + C_mat + Bulk-UB Gates ----
        float G_mat[MAX_L][MAX_L];
        float C_mat[MAX_L][MAX_L];
        {
            int32_t row_cnt = 0;
            for (int32_t t = 0; t < qlen; ++t) {
                for (int32_t s = 0; s < t; ++s) {
                    AscendC::Mul(tmpF32[row_cnt * HD], kF32[t * HD], kF32[s * HD], HD);
                    row_cnt++;
                }
            }
            const int32_t c_start = row_cnt;
            for (int32_t t = 0; t < qlen; ++t) {
                for (int32_t s = 0; s <= t; ++s) {
                    AscendC::Mul(tmpF32[row_cnt * HD], qF32[t * HD], kF32[s * HD], HD);
                    row_cnt++;
                }
            }
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::BinaryRepeatParams fold128{1, 1, 1, 16, 16, 16};
            AscendC::Add(tmpF32[0], tmpF32[0], tmpF32[64], 64, static_cast<uint8_t>(row_cnt), fold128);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::WholeReduceSum(redF32, tmpF32, 64, row_cnt, 1, 1, 16);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);

            int32_t idx = 0;
            for (int32_t t = 0; t < qlen; ++t) {
                for (int32_t s = 0; s < t; ++s) G_mat[t][s] = redF32.GetValue(idx++);
            }
            idx = c_start;
            for (int32_t t = 0; t < qlen; ++t) {
                for (int32_t s = 0; s <= t; ++s) C_mat[t][s] = redF32.GetValue(idx++);
            }
        }

        // Vectorized Gates from UB-buffered a & b (ZERO GM scalar stalls!)
        float decay_arr[MAX_L];
        float beta_arr[MAX_L];
        {
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            float neg_A = alogF32.GetValue(i_h);
            float dt_b = biasF32.GetValue(i_h);
            float x_arr[MAX_L], bx_arr[MAX_L];
            for (int32_t t = 0; t < qlen; ++t) {
                float x = bf16_to_f32(pAb[t * ab_ub_stride_a + i_h]) + dt_b;
                float bx = p.softplus_beta * x;
                x_arr[t] = x;
                bx_arr[t] = bx;
                redF32.SetValue(t, (bx <= p.softplus_threshold) ? bx : 0.0f);
                redF32.SetValue(8 + t, -bf16_to_f32(pAb[MAX_L * 64 + t * ab_ub_stride_b + i_h]));
            }
            for (int32_t t = qlen; t < static_cast<int32_t>(MAX_L); ++t) {
                redF32.SetValue(t, 0.0f);
                redF32.SetValue(8 + t, 0.0f);
            }
            AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
            AscendC::Exp(redF32, redF32, 16);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Adds(redF32, redF32, 1.0f, 16);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Ln(redF32[0], redF32[0], 8);
            AscendC::Reciprocal(redF32[8], redF32[8], 8);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
            for (int32_t t = 0; t < qlen; ++t) {
                float sp = (bx_arr[t] <= p.softplus_threshold) ? (redF32.GetValue(t) / p.softplus_beta) : x_arr[t];
                redF32.SetValue(t, neg_A * sp);
                beta_arr[t] = redF32.GetValue(8 + t);
            }
            AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
            AscendC::Exp(redF32[0], redF32[0], 8);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
            for (int32_t t = 0; t < qlen; ++t) {
                float d = redF32.GetValue(t);
                decay_arr[t] = d;
                decUb.SetValue(t * 8, d); // 32B-aligned UB slot for DataCopyPad!
            }
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID3);
        }

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
        AscendC::Cast(vF32, vBf16, AscendC::RoundMode::CAST_NONE, qlen * HD);
        if (p.use_gated_norm) {
            AscendC::Cast(zF32, zBf16, AscendC::RoundMode::CAST_NONE, qlen * HD);
            if (p.norm_w_per_head) {
                AscendC::Cast(wF32, wBf16, AscendC::RoundMode::CAST_NONE, HD);
            }
        }

        // ---- Phase 2.5 (V3 MIX-PIPE-PREFETCH): Finish prefetched commit(next_pair) while AIC computes Mmad! ----
        finish_commit_task();

        // ---- Phase 3: Wait Y = P @ S1^T from AIC (0us stall!) -> release slot immediately! ----
        AscendC::CrossCoreWaitFlag(FLAG_Y_READY);
        AscendC::DataCopy(yF32, gWsY[subBase], P_ROWS * HD);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
        AscendC::CrossCoreSetFlag<0x2, PIPE_MTE2>(FLAG_DONE);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
        AscendC::PipeBarrier<PIPE_V>();

        // ---- Phase 4: Exact Rank-L Woodbury Recurrence ----
        float p_cum[MAX_L];
        float d_prod[MAX_L][MAX_L];
        for (int32_t t = 0; t < qlen; ++t) {
            p_cum[t] = (t == 0) ? decay_arr[0] : (p_cum[t - 1] * decay_arr[t]);
            float acc = 1.0f;
            for (int32_t s = t; s >= 0; --s) {
                d_prod[s][t] = acc;
                acc *= decay_arr[s];
            }
        }

        for (int32_t t = 0; t < qlen; ++t) {
            AscendC::Muls(tmpF32[0], yF32[t * HD], p_cum[t], HD);
            AscendC::PipeBarrier<PIPE_V>();
            for (int32_t s = 0; s < t; ++s) {
                AscendC::Axpy(tmpF32[0], corrF32[s * HD], d_prod[s][t] * G_mat[t][s], HD);
                AscendC::PipeBarrier<PIPE_V>();
            }
            AscendC::Sub(corrF32[t * HD], vF32[t * HD], tmpF32[0], HD);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(corrF32[t * HD], corrF32[t * HD], beta_arr[t], HD);
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::Muls(outF32[t * HD], yF32[(MAX_L + t) * HD], p_cum[t], HD);
            AscendC::PipeBarrier<PIPE_V>();
            for (int32_t s = 0; s <= t; ++s) {
                AscendC::Axpy(outF32[t * HD], corrF32[s * HD], d_prod[s][t] * C_mat[t][s], HD);
                AscendC::PipeBarrier<PIPE_V>();
            }
        }

        // ---- Phase 5: ZERO-COPY Direct DataCopyPad replay_cache store! (Overlaps Phase 6 RMSNormGated!) ----
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
        {
            const int64_t repBase = static_cast<int64_t>(sidx) * p.replay_slot_stride +
                                    static_cast<int64_t>(i_h) * p.L_cap * REPLAY_DIM;
            AscendC::DataCopyExtParams cp128{1, HD * 4, 0, 0, 0};
            AscendC::DataCopyExtParams cp1{1, 4, 0, 0, 0};
            for (int32_t t = 0; t < qlen; ++t) {
                int64_t rowOff = repBase + static_cast<int64_t>(t) * REPLAY_DIM;
                AscendC::DataCopyPad(gReplay[rowOff], corrF32[t * HD], cp128);
                AscendC::DataCopyPad(gReplay[rowOff + HD], kF32[t * HD], cp128);
                AscendC::DataCopyPad(gReplay[rowOff + 2 * HD], decUb[t * 8], cp1);
            }
        }

        // ---- Phase 6: Optional ZERO-COST Fused RMSNormGated(out, z, norm_w, norm_eps) ----
        if (p.use_gated_norm) {
            AscendC::BinaryRepeatParams fold128{1, 1, 1, 16, 16, 16};
            AscendC::Mul(tmpF32, outF32, outF32, qlen * HD);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(tmpF32[0], tmpF32[0], tmpF32[64], 64, static_cast<uint8_t>(qlen), fold128);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::WholeReduceSum(redF32, tmpF32, 64, qlen, 1, 1, 16);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(redF32, redF32, 1.0f / static_cast<float>(HD), qlen);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Adds(redF32, redF32, p.norm_eps, qlen);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Rsqrt(redF32, redF32, qlen);

            AscendC::Muls(tmpF32, zF32, -1.0f, qlen * HD);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Exp(tmpF32, tmpF32, qlen * HD);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Adds(tmpF32, tmpF32, 1.0f, qlen * HD);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Reciprocal(tmpF32, tmpF32, qlen * HD);
            AscendC::PipeBarrier<PIPE_V>();
            if (p.use_gated_norm == 1) {
                AscendC::Mul(tmpF32, tmpF32, zF32, qlen * HD);
            }
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
            for (int32_t t = 0; t < qlen; ++t) {
                AscendC::Muls(outF32[t * HD], outF32[t * HD], redF32.GetValue(t), HD);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(outF32[t * HD], outF32[t * HD], wF32, HD);
            }
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(outF32, outF32, tmpF32, qlen * HD);
            AscendC::PipeBarrier<PIPE_V>();
        }

        AscendC::Cast(outBf16, outF32, AscendC::RoundMode::CAST_RINT, qlen * HD);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::DataCopyParams cpOut{static_cast<uint16_t>(qlen), (HD * 2) / 32, 0, static_cast<uint16_t>(((stride_out - HD) * 2) / 32)};
        AscendC::DataCopy(gOut[static_cast<int64_t>(bos) * stride_out + static_cast<int64_t>(i_h) * HD], outBf16, cpOut);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ev_out_mte3);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(ev_out_mte3_mte2);
        has_out_mte3 = true;
        has_out_mte3_mte2 = true;
    }

    if (has_out_mte3) AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ev_out_mte3);
    if (has_out_mte3_mte2) AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(ev_out_mte3_mte2);
    if (has_p_mte3) AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ev_p_mte3);
    if (has_s_mte3[0]) AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ev_s_mte3_0);
    if (has_s_mte3[1]) AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ev_s_mte3_1);
    AscendC::PipeBarrier<PIPE_ALL>();
#endif
}

extern "C" int rtGetC2cCtrlAddr(uint64_t* addr, uint32_t* len);

void launch_gdn_mega_verify(
    uint32_t blockDim, void* stream,
    void* a_log, void* a, void* b, void* dt_bias,
    void* q, void* k, void* v, void* state, void* replay,
    void* qsl, void* sidx, void* z, void* norm_w, void* out,
    void* ws_p, void* ws_y, void* prev_acc,
    GdnMegaVerifyParams p)
{
    p.ws_p_addr = reinterpret_cast<uint64_t>(ws_p);
    p.ws_y_addr = reinterpret_cast<uint64_t>(ws_y);
    uint64_t ffts_addr = 0;
    uint32_t ffts_len = 0;
    rtGetC2cCtrlAddr(&ffts_addr, &ffts_len);
    p.ffts_addr = ffts_addr;

    gdn_mega_verify_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(a_log),
        reinterpret_cast<uint8_t*>(a),
        reinterpret_cast<uint8_t*>(b),
        reinterpret_cast<uint8_t*>(dt_bias),
        reinterpret_cast<uint8_t*>(q),
        reinterpret_cast<uint8_t*>(k),
        reinterpret_cast<uint8_t*>(v),
        reinterpret_cast<uint8_t*>(state),
        reinterpret_cast<uint8_t*>(replay),
        reinterpret_cast<uint8_t*>(qsl),
        reinterpret_cast<uint8_t*>(sidx),
        reinterpret_cast<uint8_t*>(z),
        reinterpret_cast<uint8_t*>(norm_w),
        reinterpret_cast<uint8_t*>(out),
        reinterpret_cast<uint8_t*>(prev_acc),
        p);
}
