#include "kernel_operator.h"
#include <cstdint>

namespace {
constexpr uint32_t TILE_TOKENS      = 256;
constexpr uint32_t TILE_BLOCKS      = 64;
constexpr uint32_t HALF_TILE_BLOCKS = 32;
constexpr uint32_t HEAD_DIM         = 256;
constexpr uint32_t KV_HEADS         = 2;
constexpr uint32_t Q_PER_KV         = 8;
constexpr uint32_t MAX_M            = 64;
constexpr uint32_t MAX_ROWS_PER_AIV = 32;
constexpr uint32_t MAX_G            = 8;
constexpr uint32_t META_STRIDE      = 32;
constexpr uint32_t NUM_SLOTS        = 3;
constexpr uint32_t KV_TILE_BYTES    = TILE_TOKENS * HEAD_DIM;           // 64 KB
constexpr uint32_t HALF_KV_BYTES    = HALF_TILE_BLOCKS * 4 * HEAD_DIM;  // 32 KB
constexpr uint32_t UB_MAX_U         = 2560;

constexpr uint16_t FLAG_KV_BASE = 0; // 0, 1, 2: Both AIVs -> AIC
constexpr uint16_t FLAG_QK_BASE = 3; // 3, 4, 5: AIC -> Both AIVs
constexpr uint16_t FLAG_P_BASE  = 6; // 6, 7, 8: Both AIVs -> AIC
constexpr uint16_t FLAG_PV_BASE = 9; // 9,10,11: AIC -> Both AIVs
} // namespace

struct AttnParamsV16 {
    int32_t num_tokens;
    int32_t num_groups;
    int32_t G;
    int32_t M_pad;
    int32_t max_union_blocks;
    int64_t kv_page_stride;
    int64_t kv_head_stride;
    int64_t ks_page_stride;
    int64_t ks_head_stride;
    int32_t has_gate;
    uint64_t ws_k_addr;
    uint64_t ws_v_addr;
    uint64_t ws_ks_addr;
    uint64_t ws_s_addr;
    uint64_t ws_p_addr;
    uint64_t ws_o_addr;
    uint64_t ffts_addr;
    uint64_t gate_bf16_addr;
};

// Wave-9 Mega-P-QSA V20 (ZERO-DATACOPYPAD PURE-32B BURST GATHER + 3-SLOT + FP16-QSCALE/SOFTMAX MIX ENGINE):
// 1. ZERO DataCopyPad in gather_kv_tile: pure 32B-aligned DataCopy for K stream, then V stream, then even-aligned 32B kScale!
// 2. 3-slot L2 ring + deferred MTE3 overlap + run-coalesced K/V bursts (TILE_TOKENS=256)!
// 3. Batched 4-token FP16 Mask + FP16 qScale (*256 scale-preserved) + FP16 Softmax + lt==0 zero-mul accum + UB Fused Gate!
// 4. Total UB = 169,088 B (~165.1 KB << 184 KB compiler scratch boundary -> 19 KB safe headroom!)
extern "C" __global__ __aicore__ void mega_p_qsa_v16_attn_kernel(
    GM_ADDR q_int8_kh_gm,
    GM_ADDR q_scale_kh_gm,
    GM_ADDR key_cache_gm,
    GM_ADDR value_cache_gm,
    GM_ADDR key_scales_gm,
    GM_ADDR v_scale_gm,
    GM_ADDR union_meta_gm,
    GM_ADDR union_phys_bid_gm,
    GM_ADDR union_log_bid_gm,
    GM_ADDR union_blk_mask_gm,
    GM_ADDR output_bf16_gm,
    AttnParamsV16 p)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    if (p.ffts_addr != 0) {
        AscendC::SetSyncBaseAddr(p.ffts_addr);
    }

    AscendC::GlobalTensor<int32_t> gUnionMeta;
    gUnionMeta.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(union_meta_gm));

    const uint32_t M = static_cast<uint32_t>(p.M_pad);
    const int64_t ws_kv_slot_elems = static_cast<int64_t>(KV_TILE_BYTES);
    const int64_t ws_ks_slot_elems = static_cast<int64_t>(TILE_TOKENS);
    const int64_t ws_s_slot_elems  = static_cast<int64_t>(M) * TILE_TOKENS;
    const int64_t ws_p_slot_elems  = static_cast<int64_t>(M) * TILE_TOKENS;
    const int64_t ws_o_slot_elems  = static_cast<int64_t>(M) * HEAD_DIM;

#ifdef __DAV_C220_CUBE__
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::A1>  l1QBuf, l1PBuf;
    AscendC::TBuf<AscendC::TPosition::B1>  l1KBuf, l1VBuf;
    AscendC::TBuf<AscendC::TPosition::A2>  l0AQBuf, l0APBuf;
    AscendC::TBuf<AscendC::TPosition::B2>  l0BBuf;
    AscendC::TBuf<AscendC::TPosition::CO1> l0CQkBuf, l0CPvBuf;

    pipe.InitBuffer(l1QBuf,   MAX_M * HEAD_DIM);
    pipe.InitBuffer(l1PBuf,   MAX_M * TILE_TOKENS);
    pipe.InitBuffer(l1KBuf,   2 * KV_TILE_BYTES);
    pipe.InitBuffer(l1VBuf,   2 * KV_TILE_BYTES);
    pipe.InitBuffer(l0AQBuf,  MAX_M * HEAD_DIM);
    pipe.InitBuffer(l0APBuf,  MAX_M * TILE_TOKENS);
    pipe.InitBuffer(l0BBuf,   TILE_TOKENS * HEAD_DIM);
    pipe.InitBuffer(l0CQkBuf, MAX_M * TILE_TOKENS * 4);
    pipe.InitBuffer(l0CPvBuf, MAX_M * HEAD_DIM * 4);

    auto l1Q    = l1QBuf.Get<int8_t>();
    auto l1P    = l1PBuf.Get<int8_t>();
    auto l1KAll = l1KBuf.Get<int8_t>();
    auto l1VAll = l1VBuf.Get<int8_t>();
    auto l0AQ   = l0AQBuf.Get<int8_t>();
    auto l0AP   = l0APBuf.Get<int8_t>();
    auto l0B    = l0BBuf.Get<int8_t>();
    auto l0CQk  = l0CQkBuf.Get<int32_t>();
    auto l0CPv  = l0CPvBuf.Get<int32_t>();

    AscendC::GlobalTensor<int8_t>  gQInt8, gWsK, gWsV, gWsP;
    AscendC::GlobalTensor<half>    gWsS, gWsO;
    gQInt8.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(q_int8_kh_gm));
    gWsK.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(p.ws_k_addr));
    gWsV.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(p.ws_v_addr));
    gWsS.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(p.ws_s_addr));
    gWsP.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(p.ws_p_addr));
    gWsO.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(p.ws_o_addr));

    const uint32_t aicId  = AscendC::GetBlockIdx();
    const uint32_t aicNum = AscendC::GetBlockNum();
    const int64_t ws_kv_base = static_cast<int64_t>(aicId) * NUM_SLOTS * ws_kv_slot_elems;
    const int64_t ws_s_base  = static_cast<int64_t>(aicId) * NUM_SLOTS * ws_s_slot_elems;
    const int64_t ws_p_base  = static_cast<int64_t>(aicId) * NUM_SLOTS * ws_p_slot_elems;
    const int64_t ws_o_base  = static_cast<int64_t>(aicId) * NUM_SLOTS * ws_o_slot_elems;
    const int64_t q_kh_stride = static_cast<int64_t>(p.num_tokens) * Q_PER_KV * HEAD_DIM;

    const auto ev_m2m1_k0 = pipe.AllocEventID<AscendC::HardEvent::MTE2_MTE1>();
    const auto ev_m2m1_k1 = pipe.AllocEventID<AscendC::HardEvent::MTE2_MTE1>();
    const auto ev_m1m2_k0 = pipe.AllocEventID<AscendC::HardEvent::MTE1_MTE2>();
    const auto ev_m1m2_k1 = pipe.AllocEventID<AscendC::HardEvent::MTE1_MTE2>();
    const auto ev_m2m1_v0 = pipe.AllocEventID<AscendC::HardEvent::MTE2_MTE1>();
    const auto ev_m2m1_v1 = pipe.AllocEventID<AscendC::HardEvent::MTE2_MTE1>();
    const auto ev_m1m2_v0 = pipe.AllocEventID<AscendC::HardEvent::MTE1_MTE2>();
    const auto ev_m1m2_v1 = pipe.AllocEventID<AscendC::HardEvent::MTE1_MTE2>();
    const auto ev_mm1_b   = pipe.AllocEventID<AscendC::HardEvent::M_MTE1>();
    const auto ev_fixm_qk = pipe.AllocEventID<AscendC::HardEvent::FIX_M>();
    const auto ev_fixm_pv = pipe.AllocEventID<AscendC::HardEvent::FIX_M>();
    const auto ev_m2m1_p  = pipe.AllocEventID<AscendC::HardEvent::MTE2_MTE1>();
    const auto ev_m1m2_p  = pipe.AllocEventID<AscendC::HardEvent::MTE1_MTE2>();

    auto set_m2m1_k  = [&](uint32_t s) __aicore__ { if (s == 0) AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(ev_m2m1_k0); else AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(ev_m2m1_k1); };
    auto wait_m2m1_k = [&](uint32_t s) __aicore__ { if (s == 0) AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(ev_m2m1_k0); else AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(ev_m2m1_k1); };
    auto set_m1m2_k  = [&](uint32_t s) __aicore__ { if (s == 0) AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(ev_m1m2_k0); else AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(ev_m1m2_k1); };
    auto wait_m1m2_k = [&](uint32_t s) __aicore__ { if (s == 0) AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(ev_m1m2_k0); else AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(ev_m1m2_k1); };
    auto set_m2m1_v  = [&](uint32_t s) __aicore__ { if (s == 0) AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(ev_m2m1_v0); else AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(ev_m2m1_v1); };
    auto wait_m2m1_v = [&](uint32_t s) __aicore__ { if (s == 0) AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(ev_m2m1_v0); else AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(ev_m2m1_v1); };
    auto set_m1m2_v  = [&](uint32_t s) __aicore__ { if (s == 0) AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(ev_m1m2_v0); else AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(ev_m1m2_v1); };
    auto wait_m1m2_v = [&](uint32_t s) __aicore__ { if (s == 0) AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(ev_m1m2_v0); else AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(ev_m1m2_v1); };

    AscendC::Nd2NzParams kvNd2Nz;
    kvNd2Nz.ndNum = 1; kvNd2Nz.nValue = TILE_TOKENS; kvNd2Nz.dValue = HEAD_DIM;
    kvNd2Nz.srcNdMatrixStride = 0; kvNd2Nz.srcDValue = HEAD_DIM;
    kvNd2Nz.dstNzC0Stride = TILE_TOKENS; kvNd2Nz.dstNzNStride = 1; kvNd2Nz.dstNzMatrixStride = 0;

    AscendC::Nd2NzParams pNd2Nz;
    pNd2Nz.ndNum = 1; pNd2Nz.nValue = M; pNd2Nz.dValue = TILE_TOKENS;
    pNd2Nz.srcNdMatrixStride = 0; pNd2Nz.srcDValue = TILE_TOKENS;
    pNd2Nz.dstNzC0Stride = M; pNd2Nz.dstNzNStride = 1; pNd2Nz.dstNzMatrixStride = 0;

    for (int32_t h_kv = 0; h_kv < static_cast<int32_t>(KV_HEADS); ++h_kv) {
        for (int32_t grp = static_cast<int32_t>(aicId); grp < p.num_groups; grp += static_cast<int32_t>(aicNum)) {
            int64_t mOff = static_cast<int64_t>(grp) * META_STRIDE;
            int32_t req_id    = gUnionMeta.GetValue(mOff + 0);
            int32_t U         = gUnionMeta.GetValue(mOff + 1);
            int32_t vg_cnt    = gUnionMeta.GetValue(mOff + 2);
            int32_t num_tiles = gUnionMeta.GetValue(mOff + 4);
            int32_t t0        = gUnionMeta.GetValue(mOff + 6);
            if (req_id < 0 || U <= 0 || num_tiles <= 0 || t0 < 0) continue;

            {
                if (vg_cnt * static_cast<int32_t>(Q_PER_KV) == static_cast<int32_t>(M)) {
                    int64_t qOff = static_cast<int64_t>(h_kv) * q_kh_stride + static_cast<int64_t>(t0) * Q_PER_KV * HEAD_DIM;
                    AscendC::Nd2NzParams qNd2Nz;
                    qNd2Nz.ndNum = 1; qNd2Nz.nValue = M; qNd2Nz.dValue = HEAD_DIM;
                    qNd2Nz.srcNdMatrixStride = 0; qNd2Nz.srcDValue = HEAD_DIM;
                    qNd2Nz.dstNzC0Stride = M; qNd2Nz.dstNzNStride = 1; qNd2Nz.dstNzMatrixStride = 0;
                    AscendC::DataCopy(l1Q, gQInt8[qOff], qNd2Nz);
                } else {
                    AscendC::Nd2NzParams qNd2Nz;
                    qNd2Nz.ndNum = 1; qNd2Nz.nValue = Q_PER_KV; qNd2Nz.dValue = HEAD_DIM;
                    qNd2Nz.srcNdMatrixStride = 0; qNd2Nz.srcDValue = HEAD_DIM;
                    qNd2Nz.dstNzC0Stride = M; qNd2Nz.dstNzNStride = 1; qNd2Nz.dstNzMatrixStride = 0;
                    for (int32_t g = 0; g < static_cast<int32_t>(M / Q_PER_KV); ++g) {
                        int32_t tid = (g < vg_cnt) ? (t0 + g) : 0;
                        int64_t qOff = static_cast<int64_t>(h_kv) * q_kh_stride + static_cast<int64_t>(tid) * Q_PER_KV * HEAD_DIM;
                        AscendC::DataCopy(l1Q[g * Q_PER_KV * 32], gQInt8[qOff], qNd2Nz);
                    }
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID5);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID5);
                AscendC::LoadData2DParams ldQ;
                ldQ.startIndex = 0; ldQ.repeatTimes = HEAD_DIM / 32; ldQ.srcStride = M / 16;
                ldQ.sid = 0; ldQ.dstGap = 0; ldQ.ifTranspose = false; ldQ.addrMode = 0;
                for (uint32_t mi = 0; mi < M / 16; ++mi) {
                    AscendC::LoadData(l0AQ[mi * 16 * HEAD_DIM], l1Q[mi * 16 * 32], ldQ);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID5);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID5);
            }

            bool k_mte1_done[2] = {false, false};
            bool v_mte1_done[2] = {false, false};
            bool l0b_m_done = false, l0c_qk_fix = false, l0c_pv_fix = false;

            auto run_qk_and_prefetch_v = [&](uint32_t gm_s, uint32_t l1_s) __aicore__ {
                AscendC::CrossCoreWaitFlag(FLAG_KV_BASE + gm_s);
                if (k_mte1_done[l1_s]) { wait_m1m2_k(l1_s); k_mte1_done[l1_s] = false; }
                AscendC::DataCopy(l1KAll[l1_s * KV_TILE_BYTES], gWsK[ws_kv_base + static_cast<int64_t>(gm_s) * ws_kv_slot_elems], kvNd2Nz);
                set_m2m1_k(l1_s);
                wait_m2m1_k(l1_s);

                if (l0b_m_done) { AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(ev_mm1_b); l0b_m_done = false; }
                {
                    AscendC::LoadData2DParams ldK;
                    ldK.startIndex = 0; ldK.repeatTimes = 128; ldK.srcStride = 1;
                    ldK.sid = 0; ldK.dstGap = 0; ldK.ifTranspose = false; ldK.addrMode = 0;
                    AscendC::LoadData(l0B, l1KAll[l1_s * KV_TILE_BYTES], ldK);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID1);
                set_m1m2_k(l1_s);
                k_mte1_done[l1_s] = true;

                if (v_mte1_done[l1_s]) { wait_m1m2_v(l1_s); v_mte1_done[l1_s] = false; }
                AscendC::DataCopy(l1VAll[l1_s * KV_TILE_BYTES], gWsV[ws_kv_base + static_cast<int64_t>(gm_s) * ws_kv_slot_elems], kvNd2Nz);
                set_m2m1_v(l1_s);

                AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID1);
                if (l0c_qk_fix) { AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(ev_fixm_qk); l0c_qk_fix = false; }
                {
                    AscendC::MmadParams mmQk;
                    mmQk.m = M; mmQk.n = TILE_TOKENS; mmQk.k = HEAD_DIM; mmQk.cmatrixInitVal = true;
                    AscendC::Mmad(l0CQk, l0AQ, l0B, mmQk);
                }
                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(ev_mm1_b);
                l0b_m_done = true;
                AscendC::SetFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
                {
                    AscendC::FixpipeParamsV220 fpQk;
                    fpQk.mSize = M; fpQk.nSize = TILE_TOKENS; fpQk.srcStride = M; fpQk.dstStride = TILE_TOKENS;
                    fpQk.quantPre = QuantMode_t::DEQF16; fpQk.deqScalar = 0x3B800000ULL; fpQk.reluEn = false; fpQk.unitFlag = 0;
                    AscendC::Fixpipe<half, int32_t, AscendC::CFG_ROW_MAJOR>(
                        gWsS[ws_s_base + static_cast<int64_t>(gm_s) * ws_s_slot_elems], l0CQk, fpQk);
                }
                AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(FLAG_QK_BASE + gm_s);
                AscendC::SetFlag<AscendC::HardEvent::FIX_M>(ev_fixm_qk);
                l0c_qk_fix = true;
            };

            run_qk_and_prefetch_v(0, 0);
            uint32_t gm_s = 0, gm_s1 = 1;
            for (int32_t lt = 0; lt < num_tiles; ++lt) {
                uint32_t l1_s  = static_cast<uint32_t>(lt) & 1u;
                uint32_t l1_ns = l1_s ^ 1u;
                if (lt + 1 < num_tiles) run_qk_and_prefetch_v(gm_s1, l1_ns);

                wait_m2m1_v(l1_s);
                if (l0b_m_done) { AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(ev_mm1_b); l0b_m_done = false; }
                {
                    auto l1VSlot = l1VAll[l1_s * KV_TILE_BYTES];
                    AscendC::LoadData2dTransposeParams ldV;
                    ldV.startIndex = 0; ldV.repeatTimes = HEAD_DIM / 32; ldV.srcStride = TILE_TOKENS / 32;
                    ldV.dstGap = 1; ldV.dstFracGap = 0;
                    for (uint32_t ki = 0; ki < TILE_TOKENS / 32; ++ki) {
                        AscendC::LoadDataWithTranspose(l0B[ki * 32 * HEAD_DIM], l1VSlot[ki * 32 * 32], ldV);
                    }
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID2);
                set_m1m2_v(l1_s);
                v_mte1_done[l1_s] = true;

                AscendC::CrossCoreWaitFlag(FLAG_P_BASE + gm_s);
                {
                    AscendC::DataCopy(l1P, gWsP[ws_p_base + static_cast<int64_t>(gm_s) * ws_p_slot_elems], pNd2Nz);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(ev_m2m1_p);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(ev_m2m1_p);
                    AscendC::LoadData2DParams ldP;
                    ldP.startIndex = 0; ldP.repeatTimes = TILE_TOKENS / 32; ldP.srcStride = M / 16;
                    ldP.sid = 0; ldP.dstGap = 0; ldP.ifTranspose = false; ldP.addrMode = 0;
                    for (uint32_t mi = 0; mi < M / 16; ++mi) {
                        AscendC::LoadData(l0AP[mi * 16 * TILE_TOKENS], l1P[mi * 16 * 32], ldP);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(ev_m1m2_p);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(ev_m1m2_p);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID3);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID3);

                if (l0c_pv_fix) { AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(ev_fixm_pv); l0c_pv_fix = false; }
                {
                    AscendC::MmadParams mmPv;
                    mmPv.m = M; mmPv.n = HEAD_DIM; mmPv.k = TILE_TOKENS; mmPv.cmatrixInitVal = true;
                    AscendC::Mmad(l0CPv, l0AP, l0B, mmPv);
                }
                AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(ev_mm1_b);
                l0b_m_done = true;
                AscendC::SetFlag<AscendC::HardEvent::M_FIX>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EVENT_ID1);
                {
                    AscendC::FixpipeParamsV220 fpPv;
                    fpPv.mSize = M; fpPv.nSize = HEAD_DIM; fpPv.srcStride = M; fpPv.dstStride = HEAD_DIM;
                    fpPv.quantPre = QuantMode_t::DEQF16; fpPv.deqScalar = 0x3B800000ULL; fpPv.reluEn = false; fpPv.unitFlag = 0;
                    AscendC::Fixpipe<half, int32_t, AscendC::CFG_ROW_MAJOR>(
                        gWsO[ws_o_base + static_cast<int64_t>(gm_s) * ws_o_slot_elems], l0CPv, fpPv);
                }
                AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(FLAG_PV_BASE + gm_s);
                AscendC::SetFlag<AscendC::HardEvent::FIX_M>(ev_fixm_pv);
                l0c_pv_fix = true;

                gm_s = gm_s1;
                gm_s1 = (gm_s1 == 2u) ? 0u : (gm_s1 + 1u);
            }

            if (k_mte1_done[0]) wait_m1m2_k(0);
            if (k_mte1_done[1]) wait_m1m2_k(1);
            if (v_mte1_done[0]) wait_m1m2_v(0);
            if (v_mte1_done[1]) wait_m1m2_v(1);
            if (l0b_m_done) AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(ev_mm1_b);
            if (l0c_qk_fix) AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(ev_fixm_qk);
            if (l0c_pv_fix) AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(ev_fixm_pv);
        }
    }
#endif

#ifdef __DAV_C220_VEC__
    const uint32_t ROWS = M / 2;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> accOBuf;      // 32,768 B
    AscendC::TBuf<AscendC::TPosition::VECCALC> bufA;         // 32,768 B
    AscendC::TBuf<AscendC::TPosition::VECCALC> bufB;         // 32,768 B
    AscendC::TBuf<AscendC::TPosition::VECCALC> pF16Buf;      // 16,384 B
    AscendC::TBuf<AscendC::TPosition::VECCALC> pbidAllBuf;   // 10,240 B
    AscendC::TBuf<AscendC::TPosition::VECCALC> lbidAllBuf;   // 10,240 B
    AscendC::TBuf<AscendC::TPosition::VECCALC> bmaskAllBuf;  //  5,120 B
    AscendC::TBuf<AscendC::TPosition::VECCALC> metaUbBuf;    //    128 B
    AscendC::TBuf<AscendC::TPosition::VECCALC> kScaleBuf;    //  1,024 B
    AscendC::TBuf<AscendC::TPosition::VECCALC> ksHalfBuf;    //    512 B
    AscendC::TBuf<AscendC::TPosition::VECCALC> ksScratchBuf; //  1,024 B
    AscendC::TBuf<AscendC::TPosition::VECCALC> vScaleBuf;    //  1,024 B
    AscendC::TBuf<AscendC::TPosition::VECCALC> maskF16Buf;   //  2,048 B
    AscendC::TBuf<AscendC::TPosition::VECCALC> constVecBuf;  // 11,520 B
    AscendC::TBuf<AscendC::TPosition::VECCALC> scalarBuf;    // 11,520 B
    // GRAND TOTAL UB = 169,088 B (~165.1 KB << 184 KB -> 19 KB safe headroom!)

    pipe.InitBuffer(accOBuf,      MAX_ROWS_PER_AIV * HEAD_DIM * 4);
    pipe.InitBuffer(bufA,         HALF_KV_BYTES);
    pipe.InitBuffer(bufB,         HALF_KV_BYTES);
    pipe.InitBuffer(pF16Buf,      MAX_ROWS_PER_AIV * TILE_TOKENS * 2);
    pipe.InitBuffer(pbidAllBuf,   UB_MAX_U * 4);
    pipe.InitBuffer(lbidAllBuf,   UB_MAX_U * 4);
    pipe.InitBuffer(bmaskAllBuf,  UB_MAX_U * 2);
    pipe.InitBuffer(metaUbBuf,    META_STRIDE * 4);
    pipe.InitBuffer(kScaleBuf,    TILE_TOKENS * 4);
    pipe.InitBuffer(ksHalfBuf,    128 * 4);
    pipe.InitBuffer(ksScratchBuf, 256 * 4);
    pipe.InitBuffer(vScaleBuf,    HEAD_DIM * 4);
    pipe.InitBuffer(maskF16Buf,   (MAX_G / 2) * TILE_TOKENS * 2);
    pipe.InitBuffer(constVecBuf,  11520);
    pipe.InitBuffer(scalarBuf,    2880 * 4);

    auto accO        = accOBuf.Get<float>();
    auto gatherKUb   = bufA.Get<int8_t>();
    auto sF32        = bufA.Get<float>();
    auto oTmpI32     = bufA.Get<int32_t>();
    auto gateBf16Ub  = bufA.Get<bfloat16_t>();
    auto oOutBf16    = bufA.Get<bfloat16_t>();
    auto gatherVUb   = bufB.Get<int8_t>();
    auto sI32        = bufB.Get<int32_t>();
    auto oTmpF32     = bufB.Get<float>();
    auto pF16        = pF16Buf.Get<half>();
    auto redF16      = bufB.GetWithOffset<half>(MAX_ROWS_PER_AIV * 128, 0);
    auto pI8         = bufB.GetWithOffset<int8_t>(MAX_ROWS_PER_AIV * TILE_TOKENS, 16384);
    auto pbidUb      = pbidAllBuf.Get<int32_t>();
    auto pbidU16Ub   = pbidAllBuf.Get<uint16_t>();
    auto lbidUb      = lbidAllBuf.Get<int32_t>();
    auto bmaskUb     = bmaskAllBuf.Get<uint16_t>();
    auto metaUb      = metaUbBuf.Get<int32_t>();
    auto kScaleUb    = kScaleBuf.Get<float>();
    auto kScaleF16Ub = kScaleBuf.GetWithOffset<half>(TILE_TOKENS, 0);
    auto oTmpF16     = bufA.Get<half>();
    auto ksHalfUb    = ksHalfBuf.Get<float>();
    auto ksScratchUb = ksScratchBuf.Get<float>();
    auto vScaleUb    = vScaleBuf.Get<float>();
    auto maskF16Ub   = maskF16Buf.Get<half>();

    auto ksPackOffBase   = constVecBuf.GetWithOffset<int32_t>(128, 0);
    auto maskExpOffU16_4 = constVecBuf.GetWithOffset<uint32_t>(1024, 512);
    auto maskExpOffF32   = constVecBuf.GetWithOffset<uint32_t>(256, 4608);
    auto off0123F32      = constVecBuf.GetWithOffset<float>(256, 5632);
    auto tokPosF32       = constVecBuf.GetWithOffset<float>(256, 6656);
    auto lbidF32Tmp      = constVecBuf.GetWithOffset<float>(64, 7680);
    auto bitConstU16     = constVecBuf.GetWithOffset<uint16_t>(256, 7936);
    auto tmpBlkU16       = constVecBuf.GetWithOffset<uint16_t>(256, 8448);
    auto tmpBlkF16       = constVecBuf.GetWithOffset<half>(256, 8960);
    auto cmpMaskU8       = constVecBuf.GetWithOffset<uint8_t>(64, 9472);
    auto oneMask64U16    = constVecBuf.GetWithOffset<uint16_t>(64, 9600);
    auto tmpPbidU16      = constVecBuf.GetWithOffset<uint16_t>(64, 9728);
    auto tmpPbidI32      = constVecBuf.GetWithOffset<int32_t>(32, 9728);
    auto ksOddOff128     = constVecBuf.GetWithOffset<int32_t>(128, 9984);
    auto ksPackOffDyn    = constVecBuf.GetWithOffset<int32_t>(128, 10496);

    auto scAll        = scalarBuf.Get<float>();
    auto qScaleRowUb  = scAll[0];
    auto tMaxUb       = scAll[64];
    auto rowMaxUb     = scAll[128];
    auto newMaxUb     = scAll[192];
    auto rowSumUb     = scAll[256];
    auto tSumF32Ub    = scAll[320];
    auto alphaUb      = scAll[384];
    auto betaUb       = scAll[448];
    auto negTMaxUb    = scAll[512];
    auto validRowUb   = scAll[576];
    auto tmpRowUb     = scAll[640];
    auto tMaxF16Ub    = scAll[704].ReinterpretCast<half>();
    auto tSumF16Ub    = scAll[720].ReinterpretCast<half>();
    auto negTMaxF16Ub = scAll[736].ReinterpretCast<half>();
    auto qScaleF16Ub  = scAll[752].ReinterpretCast<half>();
    auto rowCmpU8     = scAll[768].ReinterpretCast<uint8_t>();
    auto qScaleBrcb16 = scAll[832].ReinterpretCast<half>();
    auto negMaxBrcb16 = scAll[1088].ReinterpretCast<half>();
    auto alphaBrcb0   = scAll[1344];
    auto alphaBrcb1   = scAll[1600];
    auto alphaBrcb2   = scAll[1856];
    auto betaBrcb0    = scAll[2112];
    auto betaBrcb1    = scAll[2368];
    auto betaBrcb2    = scAll[2624];

    __ubuf__ int32_t*  pPbid = reinterpret_cast<__ubuf__ int32_t*>(pbidUb.GetPhyAddr());
    __ubuf__ int32_t*  pLbid = reinterpret_cast<__ubuf__ int32_t*>(lbidUb.GetPhyAddr());
    __ubuf__ int32_t*  pMeta = reinterpret_cast<__ubuf__ int32_t*>(metaUb.GetPhyAddr());

    const uint32_t aivIdx    = AscendC::GetBlockIdx();
    const uint32_t aicId     = aivIdx / 2;
    const uint32_t subId     = AscendC::GetSubBlockIdx();
    const uint32_t aicNum    = AscendC::GetBlockNum();
    const uint32_t row_start = subId * ROWS;
    const int32_t  g_start   = static_cast<int32_t>(row_start / Q_PER_KV);
    const int32_t  g_end     = static_cast<int32_t>((row_start + ROWS + Q_PER_KV - 1) / Q_PER_KV);
    const int32_t  g_cnt     = (g_end <= p.G) ? (g_end - g_start) : ((p.G > g_start) ? (p.G - g_start) : 0);
    const int32_t  u_sub_off = static_cast<int32_t>(subId * HALF_TILE_BLOCKS);

    {
        for (uint32_t lu = 0; lu < HALF_TILE_BLOCKS; ++lu) {
            oneMask64U16.SetValue(lu * 2 + 0, static_cast<uint16_t>(1u));
            oneMask64U16.SetValue(lu * 2 + 1, static_cast<uint16_t>(0u));
            for (uint32_t j = 0; j < 4; ++j) {
                ksPackOffBase.SetValue(lu * 4 + j, static_cast<int32_t>((lu * 8 + j) * 4u));
            }
        }
        for (uint32_t gi = 0; gi < (MAX_G / 2); ++gi) {
            uint16_t bv = static_cast<uint16_t>(1u << (g_start + static_cast<int32_t>(gi)));
            for (uint32_t u = 0; u < TILE_BLOCKS; ++u) {
                bitConstU16.SetValue(gi * TILE_BLOCKS + u, bv);
                uint32_t src_idx = gi * TILE_BLOCKS + u;
                for (uint32_t j = 0; j < 4; ++j) {
                    maskExpOffU16_4.SetValue(src_idx * 4 + j, src_idx * 2u);
                }
            }
        }
        for (uint32_t u = 0; u < TILE_BLOCKS; ++u) {
            for (uint32_t j = 0; j < 4; ++j) {
                maskExpOffF32.SetValue(u * 4 + j, u * 4u);
                off0123F32.SetValue(u * 4 + j, static_cast<float>(j));
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    }

    AscendC::GlobalTensor<int8_t>     gKCache, gVCache, gWsK, gWsV, gWsP;
    AscendC::GlobalTensor<float>      gQScale, gKeyScales, gVScale, gWsKs;
    AscendC::GlobalTensor<int32_t>    gPbid, gLbid;
    AscendC::GlobalTensor<half>       gWsS, gWsO;
    AscendC::GlobalTensor<uint16_t>   gBmask;
    AscendC::GlobalTensor<bfloat16_t> gOutBf16, gGateBf16;

    gKCache.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(key_cache_gm));
    gVCache.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(value_cache_gm));
    gQScale.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(q_scale_kh_gm));
    gKeyScales.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(key_scales_gm));
    gVScale.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(v_scale_gm));
    gPbid.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(union_phys_bid_gm));
    gLbid.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(union_log_bid_gm));
    gBmask.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(union_blk_mask_gm));
    gWsK.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(p.ws_k_addr));
    gWsV.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(p.ws_v_addr));
    gWsKs.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(p.ws_ks_addr));
    gWsS.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(p.ws_s_addr));
    gWsP.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(p.ws_p_addr));
    gWsO.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(p.ws_o_addr));
    gOutBf16.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output_bf16_gm));
    if (p.has_gate) gGateBf16.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p.gate_bf16_addr));

    const int64_t ws_kv_base  = static_cast<int64_t>(aicId) * NUM_SLOTS * ws_kv_slot_elems;
    const int64_t ws_ks_base  = static_cast<int64_t>(aicId) * NUM_SLOTS * ws_ks_slot_elems;
    const int64_t ws_s_base   = static_cast<int64_t>(aicId) * NUM_SLOTS * ws_s_slot_elems;
    const int64_t ws_p_base   = static_cast<int64_t>(aicId) * NUM_SLOTS * ws_p_slot_elems;
    const int64_t ws_o_base   = static_cast<int64_t>(aicId) * NUM_SLOTS * ws_o_slot_elems;
    const int64_t qs_kh_stride = static_cast<int64_t>(p.num_tokens) * Q_PER_KV;

    AscendC::BinaryRepeatParams bcast256_f32{1, 1, 1, 32, 32, 0};
    AscendC::BinaryRepeatParams brcb256_f32{1, 1, 0, 32, 32, 1};
    AscendC::BinaryRepeatParams bcast256_f16{1, 1, 1, 16, 16, 0};
    AscendC::BinaryRepeatParams brcb256_f16{1, 1, 0, 16, 16, 1};
    AscendC::BinaryRepeatParams fold256to128_f16{1, 1, 1, 8, 16, 16};

    int32_t tok_lim[MAX_G];

    for (int32_t h_kv = 0; h_kv < static_cast<int32_t>(KV_HEADS); ++h_kv) {
        AscendC::DataCopy(vScaleUb, gVScale[static_cast<int64_t>(h_kv) * HEAD_DIM], HEAD_DIM);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::Muls(vScaleUb, vScaleUb, 256.0f, HEAD_DIM);
        AscendC::PipeBarrier<PIPE_V>();

        for (int32_t grp = static_cast<int32_t>(aicId); grp < p.num_groups; grp += static_cast<int32_t>(aicNum)) {
            AscendC::DataCopy(metaUb, gUnionMeta[static_cast<int64_t>(grp) * META_STRIDE], META_STRIDE);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);

            const int32_t req_id    = pMeta[0];
            const int32_t U         = pMeta[1];
            const int32_t vg_cnt    = pMeta[2];
            const int32_t num_tiles = pMeta[4];
            const int32_t t0        = pMeta[6];
            const uint64_t all_ones_bits =
                static_cast<uint64_t>(static_cast<uint32_t>(pMeta[24])) |
                (static_cast<uint64_t>(static_cast<uint32_t>(pMeta[25])) << 32);
            for (int32_t g = 0; g < p.G; ++g) tok_lim[g] = pMeta[8 + g];

            if (req_id < 0 || U <= 0 || num_tiles <= 0 || t0 < 0) {
                if (req_id >= 0 && t0 >= 0 && vg_cnt > 0) {
                    AscendC::Duplicate(oOutBf16, static_cast<bfloat16_t>(0.0f), HEAD_DIM);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                    for (uint32_t r = 0; r < ROWS; ++r) {
                        uint32_t gr = row_start + r;
                        int32_t g = static_cast<int32_t>(gr / Q_PER_KV);
                        int32_t h_in = static_cast<int32_t>(gr % Q_PER_KV);
                        if (g < vg_cnt) {
                            int64_t outOff = (static_cast<int64_t>(t0 + g) * (KV_HEADS * Q_PER_KV) + (h_kv * Q_PER_KV + h_in)) * HEAD_DIM;
                            AscendC::DataCopy(gOutBf16[outOff], oOutBf16, HEAD_DIM);
                        }
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                }
                continue;
            }

            const int32_t u_aligned = num_tiles * static_cast<int32_t>(TILE_BLOCKS);
            const int64_t uBase = static_cast<int64_t>(grp) * p.max_union_blocks;
            AscendC::DataCopy(pbidUb,  gPbid[uBase],  u_aligned);
            AscendC::DataCopy(lbidUb,  gLbid[uBase],  u_aligned);
            AscendC::DataCopy(bmaskUb, gBmask[uBase], u_aligned);

            int32_t my_valid_g = 0;
            if (g_start < vg_cnt) {
                my_valid_g = (g_start + g_cnt <= vg_cnt) ? g_cnt : (vg_cnt - g_start);
            }
            if (my_valid_g > 0) {
                int64_t qsOff = static_cast<int64_t>(h_kv) * qs_kh_stride + static_cast<int64_t>(t0 + g_start) * Q_PER_KV;
                AscendC::DataCopy(qScaleRowUb, gQScale[qsOff], static_cast<uint32_t>(my_valid_g) * Q_PER_KV);
            }
            AscendC::Duplicate(rowMaxUb, -1.0e30f, 64);
            AscendC::Duplicate(rowSumUb, 0.0f, 64);
            AscendC::Duplicate(accO, 0.0f, ROWS * HEAD_DIM);
            AscendC::Duplicate(validRowUb, 0.0f, 64);
            if (my_valid_g > 0) {
                AscendC::Duplicate(validRowUb, 1.0f, static_cast<uint32_t>(my_valid_g) * Q_PER_KV);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

            if (my_valid_g < static_cast<int32_t>(ROWS / Q_PER_KV)) {
                AscendC::Mul(qScaleRowUb, qScaleRowUb, validRowUb, ROWS);
                AscendC::PipeBarrier<PIPE_V>();
            }
            AscendC::Muls(qScaleRowUb, qScaleRowUb, 256.0f, ROWS);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(qScaleF16Ub, qScaleRowUb, AscendC::RoundMode::CAST_NONE, ROWS);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Brcb(qScaleBrcb16, qScaleF16Ub, static_cast<uint8_t>(ROWS / 8), AscendC::BrcbRepeatParams(1, 8));
            AscendC::PipeBarrier<PIPE_V>();

            bool kv_mte3_pending = false;
            bool p_mte3_pending  = false;

            auto flush_kv_mte3 = [&]() __aicore__ {
                if (kv_mte3_pending) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                    kv_mte3_pending = false;
                }
            };
            auto flush_p_mte3 = [&]() __aicore__ {
                if (p_mte3_pending) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
                    p_mte3_pending = false;
                }
            };

            auto gather_kv_tile = [&](int32_t t, uint32_t slot) __aicore__ {
                flush_kv_mte3();
                flush_p_mte3();
                const int32_t tb = t * static_cast<int32_t>(TILE_BLOCKS) + u_sub_off;
                const int32_t pb0  = pPbid[tb];
                const int32_t pb31 = pPbid[tb + 31];
                if (pb0 >= 0 && ((pb0 & 31) == 0) && (pb31 == pb0 + 31)) {
                    int32_t pp = pb0 >> 5;
                    int64_t kvOff = static_cast<int64_t>(pp) * p.kv_page_stride + static_cast<int64_t>(h_kv) * p.kv_head_stride;
                    int64_t ksOff = static_cast<int64_t>(pp) * p.ks_page_stride + static_cast<int64_t>(h_kv) * p.ks_head_stride;
                    AscendC::DataCopy(gatherKUb, gKCache[kvOff], HALF_KV_BYTES);
                    AscendC::DataCopy(gatherVUb, gVCache[kvOff], HALF_KV_BYTES);
                    AscendC::DataCopy(ksHalfUb,  gKeyScales[ksOff], 128);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
                } else {
                    int32_t lu = 0;
                    int64_t kv_offs[32];
                    uint32_t kv_bytes[32];
                    int32_t kv_lus[32];
                    int64_t ks_offs[32];
                    uint32_t ks_elems[32];
                    uint32_t ks_dst_pos[32];
                    uint32_t sc_pos = 0;
                    int32_t nruns = 0;
                    __ubuf__ uint32_t* pKsPack = reinterpret_cast<__ubuf__ uint32_t*>(ksPackOffDyn.GetPhyAddr());
                    while (lu < static_cast<int32_t>(HALF_TILE_BLOCKS)) {
                        int32_t pb = pPbid[tb + lu];
                        int32_t pb_safe = (pb >= 0) ? pb : 0;
                        int32_t pp  = pb_safe >> 5;
                        int32_t bip = pb_safe & 31;
                        int32_t run = 1;
                        if (pb >= 0) {
                            while ((lu + run) < static_cast<int32_t>(HALF_TILE_BLOCKS) &&
                                   (bip + run) < 32 &&
                                   pPbid[tb + lu + run] == (pb + run)) {
                                run++;
                            }
                        } else {
                            while ((lu + run) < static_cast<int32_t>(HALF_TILE_BLOCKS) &&
                                   pPbid[tb + lu + run] < 0 &&
                                   (bip + run) < 32) {
                                run++;
                            }
                        }
                        kv_offs[nruns]  = static_cast<int64_t>(pp) * p.kv_page_stride +
                                          static_cast<int64_t>(h_kv) * p.kv_head_stride +
                                          static_cast<int64_t>(bip) * 1024;
                        kv_bytes[nruns] = static_cast<uint32_t>(run) * 1024u;
                        kv_lus[nruns]   = lu;

                        int32_t bip_even = bip & 30;
                        int32_t end_even = (bip + run + 1) & (~1);
                        uint32_t elems   = static_cast<uint32_t>((end_even - bip_even) * 4);
                        ks_offs[nruns]    = static_cast<int64_t>(pp) * p.ks_page_stride +
                                            static_cast<int64_t>(h_kv) * p.ks_head_stride +
                                            static_cast<int64_t>(bip_even) * 4;
                        ks_elems[nruns]   = elems;
                        ks_dst_pos[nruns] = sc_pos;
                        uint32_t base_f   = sc_pos + static_cast<uint32_t>((bip & 1) * 4);
                        for (int32_t k = 0; k < run * 4; ++k) {
                            pKsPack[lu * 4 + k] = (base_f + static_cast<uint32_t>(k)) * 4u;
                        }
                        sc_pos += elems;
                        nruns++;
                        lu += run;
                    }
                    for (int32_t ri = 0; ri < nruns; ++ri) {
                        AscendC::DataCopy(gatherKUb[kv_lus[ri] * 1024], gKCache[kv_offs[ri]], kv_bytes[ri]);
                    }
                    for (int32_t ri = 0; ri < nruns; ++ri) {
                        AscendC::DataCopy(gatherVUb[kv_lus[ri] * 1024], gVCache[kv_offs[ri]], kv_bytes[ri]);
                    }
                    for (int32_t ri = 0; ri < nruns; ++ri) {
                        AscendC::DataCopy(ksScratchUb[ks_dst_pos[ri]], gKeyScales[ks_offs[ri]], ks_elems[ri]);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
                    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID4);
                    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID4);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                    AscendC::Gather(ksHalfUb, ksScratchUb, ksPackOffDyn.ReinterpretCast<uint32_t>(), 0u, 128u);
                    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID4);
                    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID4);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                }
                int64_t kvDst = ws_kv_base + static_cast<int64_t>(slot) * ws_kv_slot_elems + static_cast<int64_t>(subId) * HALF_KV_BYTES;
                int64_t ksDst = ws_ks_base + static_cast<int64_t>(slot) * ws_ks_slot_elems + static_cast<int64_t>(subId) * 128;
                AscendC::DataCopy(gWsK[kvDst], gatherKUb, HALF_KV_BYTES);
                AscendC::DataCopy(gWsV[kvDst], gatherVUb, HALF_KV_BYTES);
                AscendC::DataCopy(gWsKs[ksDst], ksHalfUb, 128);
                AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(FLAG_KV_BASE + slot);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                kv_mte3_pending = true;
            };

            auto run_softmax_tile = [&](int32_t t, uint32_t slot) __aicore__ {
                const bool all_ones = (t < 64) && (((all_ones_bits >> t) & 1ULL) != 0ULL);
                const int32_t tile_base = t * static_cast<int32_t>(TILE_BLOCKS);

                if (!all_ones && g_cnt > 0) {
                    const uint32_t blk_cnt = static_cast<uint32_t>(g_cnt) * TILE_BLOCKS;
                    const uint32_t tok_cnt = static_cast<uint32_t>(g_cnt) * TILE_TOKENS;
                    int32_t last_b = pLbid[tile_base + 63];
                    bool need_causal = (last_b < 0);
                    if (!need_causal) {
                        for (int32_t gi = 0; gi < g_cnt; ++gi) {
                            int32_t lim = tok_lim[g_start + gi];
                            if (lim < 0 || last_b >= (lim >> 2)) { need_causal = true; break; }
                        }
                    }
                    for (int32_t gi = 0; gi < g_cnt; ++gi) {
                        AscendC::And(tmpBlkU16[static_cast<uint32_t>(gi) * TILE_BLOCKS],
                                     bmaskUb[tile_base],
                                     bitConstU16[static_cast<uint32_t>(gi) * TILE_BLOCKS],
                                     TILE_BLOCKS);
                    }
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Cast(tmpBlkF16, tmpBlkU16.ReinterpretCast<int16_t>(), AscendC::RoundMode::CAST_NONE, blk_cnt);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Mins(tmpBlkF16, tmpBlkF16, static_cast<half>(1.0f), blk_cnt);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Gather(maskF16Ub, tmpBlkF16, maskExpOffU16_4, 0u, tok_cnt);
                    AscendC::PipeBarrier<PIPE_V>();

                    if (need_causal) {
                        AscendC::Cast(lbidF32Tmp, lbidUb[tile_base], AscendC::RoundMode::CAST_NONE, TILE_BLOCKS);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Muls(lbidF32Tmp, lbidF32Tmp, 4.0f, TILE_BLOCKS);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Gather(tokPosF32, lbidF32Tmp, maskExpOffF32, 0u, TILE_TOKENS);
                        AscendC::PipeBarrier<PIPE_V>();
                        AscendC::Add(tokPosF32, tokPosF32, off0123F32, TILE_TOKENS);
                        AscendC::PipeBarrier<PIPE_V>();
                        for (int32_t gi = 0; gi < g_cnt; ++gi) {
                            uint32_t mOff = static_cast<uint32_t>(gi) * TILE_TOKENS;
                            int32_t g = g_start + gi;
                            if (g >= vg_cnt || tok_lim[g] < 0) {
                                AscendC::Duplicate(maskF16Ub[mOff], static_cast<half>(0.0f), TILE_TOKENS);
                            } else {
                                AscendC::CompareScalar(cmpMaskU8, tokPosF32, static_cast<float>(tok_lim[g]), AscendC::CMPMODE::LE, TILE_TOKENS);
                                AscendC::PipeBarrier<PIPE_V>();
                                AscendC::Select(maskF16Ub[mOff], cmpMaskU8, maskF16Ub[mOff], static_cast<half>(0.0f), AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, TILE_TOKENS);
                            }
                            AscendC::PipeBarrier<PIPE_V>();
                        }
                    } else if (my_valid_g < g_cnt) {
                        for (int32_t gi = my_valid_g; gi < g_cnt; ++gi) {
                            AscendC::Duplicate(maskF16Ub[static_cast<uint32_t>(gi) * TILE_TOKENS], static_cast<half>(0.0f), TILE_TOKENS);
                        }
                        AscendC::PipeBarrier<PIPE_V>();
                    }
                    AscendC::Adds(maskF16Ub, maskF16Ub, static_cast<half>(-1.0f), tok_cnt);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Muls(maskF16Ub, maskF16Ub, static_cast<half>(10000.0f), tok_cnt);
                    AscendC::PipeBarrier<PIPE_V>();
                }

                flush_kv_mte3();
                flush_p_mte3();
                AscendC::CrossCoreWaitFlag(FLAG_QK_BASE + slot);

                int64_t sOff = ws_s_base + static_cast<int64_t>(slot) * ws_s_slot_elems +
                               static_cast<int64_t>(row_start) * TILE_TOKENS;
                int64_t ksOff = ws_ks_base + static_cast<int64_t>(slot) * ws_ks_slot_elems;
                AscendC::DataCopy(kScaleUb, gWsKs[ksOff], TILE_TOKENS);
                AscendC::DataCopy(pF16, gWsS[sOff], ROWS * TILE_TOKENS);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);

                AscendC::Cast(kScaleF16Ub, kScaleUb, AscendC::RoundMode::CAST_NONE, TILE_TOKENS);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(pF16[0],   pF16[0],   kScaleF16Ub[0],   128, static_cast<uint8_t>(ROWS), bcast256_f16);
                AscendC::Mul(pF16[128], pF16[128], kScaleF16Ub[128], 128, static_cast<uint8_t>(ROWS), bcast256_f16);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(pF16[0],   pF16[0],   qScaleBrcb16, 128, static_cast<uint8_t>(ROWS), brcb256_f16);
                AscendC::Mul(pF16[128], pF16[128], qScaleBrcb16, 128, static_cast<uint8_t>(ROWS), brcb256_f16);
                AscendC::PipeBarrier<PIPE_V>();

                if (!all_ones) {
                    for (int32_t gi = 0; gi < g_cnt; ++gi) {
                        uint32_t rBase = static_cast<uint32_t>(gi) * Q_PER_KV * TILE_TOKENS;
                        uint32_t mBase = static_cast<uint32_t>(gi) * TILE_TOKENS;
                        AscendC::Add(pF16[rBase],       pF16[rBase],       maskF16Ub[mBase],       128, static_cast<uint8_t>(Q_PER_KV), bcast256_f16);
                        AscendC::Add(pF16[rBase + 128], pF16[rBase + 128], maskF16Ub[mBase + 128], 128, static_cast<uint8_t>(Q_PER_KV), bcast256_f16);
                    }
                    AscendC::PipeBarrier<PIPE_V>();
                }

                AscendC::Max(redF16, pF16[0], pF16[128], 128, static_cast<uint8_t>(ROWS), fold256to128_f16);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::WholeReduceMax(tMaxF16Ub, redF16, 128, static_cast<int32_t>(ROWS), 1, 1, 8, AscendC::ReduceOrder::ORDER_ONLY_VALUE);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(tMaxUb, tMaxF16Ub, AscendC::RoundMode::CAST_NONE, ROWS);
                AscendC::PipeBarrier<PIPE_V>();

                AscendC::CompareScalar(rowCmpU8, validRowUb, 0.5f, AscendC::CMPMODE::GT, 64);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Select(tMaxUb, rowCmpU8, tMaxUb, -1.0e30f, AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, 64);
                AscendC::PipeBarrier<PIPE_V>();

                AscendC::CompareScalar(rowCmpU8, tMaxUb, -5000.0f, AscendC::CMPMODE::GT, 64);
                AscendC::PipeBarrier<PIPE_V>();

                AscendC::Max(newMaxUb, rowMaxUb, tMaxUb, ROWS);
                AscendC::PipeBarrier<PIPE_V>();

                AscendC::Sub(alphaUb, rowMaxUb, newMaxUb, ROWS);
                AscendC::Sub(betaUb,  tMaxUb,   newMaxUb, ROWS);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Maxs(alphaUb, alphaUb, -80.0f, ROWS);
                AscendC::Maxs(betaUb,  betaUb,  -80.0f, ROWS);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Exp(alphaUb, alphaUb, ROWS);
                AscendC::Exp(betaUb,  betaUb,  ROWS);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Select(betaUb, rowCmpU8, betaUb, 0.0f, AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, 64);

                AscendC::Muls(negTMaxUb, tMaxUb, -1.0f, ROWS);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Select(negTMaxUb, rowCmpU8, negTMaxUb, -10000.0f, AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, 64);
                AscendC::Adds(rowMaxUb, newMaxUb, 0.0f, ROWS);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(negTMaxF16Ub, negTMaxUb, AscendC::RoundMode::CAST_NONE, ROWS);
                AscendC::PipeBarrier<PIPE_V>();

                auto alphaBrcbSlot = (slot == 0) ? alphaBrcb0 : ((slot == 1) ? alphaBrcb1 : alphaBrcb2);
                auto betaBrcbSlot  = (slot == 0) ? betaBrcb0  : ((slot == 1) ? betaBrcb1  : betaBrcb2);
                AscendC::Brcb(alphaBrcbSlot, alphaUb,      static_cast<uint8_t>(ROWS / 8), AscendC::BrcbRepeatParams(1, 8));
                AscendC::Brcb(betaBrcbSlot,  betaUb,       static_cast<uint8_t>(ROWS / 8), AscendC::BrcbRepeatParams(1, 8));
                AscendC::Brcb(negMaxBrcb16,  negTMaxF16Ub, static_cast<uint8_t>(ROWS / 8), AscendC::BrcbRepeatParams(1, 8));
                AscendC::PipeBarrier<PIPE_V>();

                AscendC::Add(pF16[0],   pF16[0],   negMaxBrcb16, 128, static_cast<uint8_t>(ROWS), brcb256_f16);
                AscendC::Add(pF16[128], pF16[128], negMaxBrcb16, 128, static_cast<uint8_t>(ROWS), brcb256_f16);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Exp(pF16, pF16, ROWS * TILE_TOKENS);
                AscendC::PipeBarrier<PIPE_V>();

                AscendC::Add(redF16, pF16[0], pF16[128], 128, static_cast<uint8_t>(ROWS), fold256to128_f16);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::WholeReduceSum(tSumF16Ub, redF16, 128, static_cast<int32_t>(ROWS), 1, 1, 8);
                AscendC::Muls(pF16, pF16, static_cast<half>(127.0f), ROWS * TILE_TOKENS);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(tSumF32Ub, tSumF16Ub, AscendC::RoundMode::CAST_NONE, ROWS);
                AscendC::Cast(pI8, pF16, AscendC::RoundMode::CAST_RINT, ROWS * TILE_TOKENS);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);

                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(rowSumUb, rowSumUb, alphaUb, ROWS);
                AscendC::Mul(tSumF32Ub, tSumF32Ub, betaUb, ROWS);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(rowSumUb, rowSumUb, tSumF32Ub, ROWS);

                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
                int64_t pOff = ws_p_base + static_cast<int64_t>(slot) * ws_p_slot_elems +
                               static_cast<int64_t>(row_start) * TILE_TOKENS;
                AscendC::DataCopy(gWsP[pOff], pI8, ROWS * TILE_TOKENS);
                AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(FLAG_P_BASE + slot);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID1);
                p_mte3_pending = true;
            };

            auto run_accum_tile = [&](uint32_t slot, bool is_first) __aicore__ {
                flush_kv_mte3();
                flush_p_mte3();
                AscendC::CrossCoreWaitFlag(FLAG_PV_BASE + slot);
                int64_t oBase = ws_o_base + static_cast<int64_t>(slot) * ws_o_slot_elems +
                                static_cast<int64_t>(row_start) * HEAD_DIM;
                AscendC::DataCopy(oTmpF16, gWsO[oBase], ROWS * HEAD_DIM);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);

                if (is_first) {
                    AscendC::Cast(accO, oTmpF16, AscendC::RoundMode::CAST_NONE, ROWS * HEAD_DIM);
                    AscendC::PipeBarrier<PIPE_V>();
                } else {
                    AscendC::Cast(oTmpF32, oTmpF16, AscendC::RoundMode::CAST_NONE, ROWS * HEAD_DIM);
                    auto alphaBrcbSlot = (slot == 0) ? alphaBrcb0 : ((slot == 1) ? alphaBrcb1 : alphaBrcb2);
                    auto betaBrcbSlot  = (slot == 0) ? betaBrcb0  : ((slot == 1) ? betaBrcb1  : betaBrcb2);
                    for (uint32_t st = 0; st < 4; ++st) {
                        AscendC::Mul(accO[st * 64], accO[st * 64], alphaBrcbSlot, 64, static_cast<uint8_t>(ROWS), brcb256_f32);
                    }
                    AscendC::PipeBarrier<PIPE_V>();
                    for (uint32_t st = 0; st < 4; ++st) {
                        AscendC::Mul(oTmpF32[st * 64], oTmpF32[st * 64], betaBrcbSlot, 64, static_cast<uint8_t>(ROWS), brcb256_f32);
                    }
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Add(accO, accO, oTmpF32, ROWS * HEAD_DIM);
                    AscendC::PipeBarrier<PIPE_V>();
                }
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
            };

            gather_kv_tile(0, 0);
            if (num_tiles > 1) gather_kv_tile(1, 1);
            run_softmax_tile(0, 0);
            uint32_t s = 0, s1 = 1, s2 = 2;
            for (int32_t lt = 0; lt < num_tiles; ++lt) {
                if (lt + 2 < num_tiles) gather_kv_tile(lt + 2, s2);
                if (lt + 1 < num_tiles) run_softmax_tile(lt + 1, s1);
                run_accum_tile(s, lt == 0);
                s = s1; s1 = s2; s2 = (s2 == 2u) ? 0u : (s2 + 1u);
            }
            flush_kv_mte3();
            flush_p_mte3();

            // ---- VECTORIZED EPILOGUE ----
            AscendC::Muls(tmpRowUb, rowSumUb, 127.0f, ROWS);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::CompareScalar(rowCmpU8, tmpRowUb, 0.0f, AscendC::CMPMODE::GT, 64);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Maxs(tmpRowUb, tmpRowUb, 1.0e-30f, ROWS);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Reciprocal(alphaUb, tmpRowUb, ROWS);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(betaUb, tmpRowUb, alphaUb, ROWS);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(betaUb, betaUb, -1.0f, ROWS);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Adds(betaUb, betaUb, 2.0f, ROWS);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(alphaUb, alphaUb, betaUb, ROWS);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Select(alphaUb, rowCmpU8, alphaUb, 0.0f, AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, 64);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Brcb(alphaBrcb0, alphaUb, static_cast<uint8_t>(ROWS / 8), AscendC::BrcbRepeatParams(1, 8));
            AscendC::PipeBarrier<PIPE_V>();
            for (uint32_t st = 0; st < 4; ++st) {
                AscendC::Mul(accO[st * 64], accO[st * 64], alphaBrcb0, 64, static_cast<uint8_t>(ROWS), brcb256_f32);
            }
            AscendC::PipeBarrier<PIPE_V>();
            for (uint32_t st = 0; st < 4; ++st) {
                AscendC::Mul(accO[st * 64], accO[st * 64], vScaleUb[st * 64], 64, static_cast<uint8_t>(ROWS), bcast256_f32);
            }
            AscendC::PipeBarrier<PIPE_V>();

            if (p.has_gate) {
                for (int32_t gi = 0; gi < my_valid_g; ++gi) {
                    int64_t gOff = (static_cast<int64_t>(t0 + g_start + gi) * (KV_HEADS * Q_PER_KV) + h_kv * Q_PER_KV) * HEAD_DIM;
                    AscendC::DataCopy(gateBf16Ub[static_cast<uint32_t>(gi) * Q_PER_KV * HEAD_DIM], gGateBf16[gOff], Q_PER_KV * HEAD_DIM);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID3);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID3);
                AscendC::Cast(oTmpF32, gateBf16Ub, AscendC::RoundMode::CAST_NONE, ROWS * HEAD_DIM);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Muls(oTmpF32, oTmpF32, -1.0f, ROWS * HEAD_DIM);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Exp(oTmpF32, oTmpF32, ROWS * HEAD_DIM);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Adds(oTmpF32, oTmpF32, 1.0f, ROWS * HEAD_DIM);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Reciprocal(oTmpF32, oTmpF32, ROWS * HEAD_DIM);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(accO, accO, oTmpF32, ROWS * HEAD_DIM);
                AscendC::PipeBarrier<PIPE_V>();
            }

            AscendC::Cast(oOutBf16, accO, AscendC::RoundMode::CAST_RINT, ROWS * HEAD_DIM);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
            for (int32_t gi = 0; gi < my_valid_g; ++gi) {
                int64_t outOff = (static_cast<int64_t>(t0 + g_start + gi) * (KV_HEADS * Q_PER_KV) + h_kv * Q_PER_KV) * HEAD_DIM;
                AscendC::DataCopy(gOutBf16[outOff], oOutBf16[static_cast<uint32_t>(gi) * Q_PER_KV * HEAD_DIM], Q_PER_KV * HEAD_DIM);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID2);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID2);
        }
    }
#endif
}

void launch_mega_p_qsa_v16_attn(
    void* stream,
    void* q_int8_kh, void* q_scale_kh, void* key_cache, void* value_cache,
    void* key_scales, void* v_scale,
    void* union_meta, void* union_phys_bid, void* union_log_bid, void* union_blk_mask,
    void* output_bf16,
    AttnParamsV16 p)
{
    uint32_t bdim = (static_cast<uint32_t>(p.num_groups) < 24u) ? static_cast<uint32_t>(p.num_groups) : 24u;
    if (bdim == 0) return;
    mega_p_qsa_v16_attn_kernel<<<bdim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(q_int8_kh),
        reinterpret_cast<uint8_t*>(q_scale_kh),
        reinterpret_cast<uint8_t*>(key_cache),
        reinterpret_cast<uint8_t*>(value_cache),
        reinterpret_cast<uint8_t*>(key_scales),
        reinterpret_cast<uint8_t*>(v_scale),
        reinterpret_cast<uint8_t*>(union_meta),
        reinterpret_cast<uint8_t*>(union_phys_bid),
        reinterpret_cast<uint8_t*>(union_log_bid),
        reinterpret_cast<uint8_t*>(union_blk_mask),
        reinterpret_cast<uint8_t*>(output_bf16),
        p);
}
