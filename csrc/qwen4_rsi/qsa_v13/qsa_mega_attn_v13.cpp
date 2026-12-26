#include "kernel_operator.h"

namespace {
constexpr uint32_t TILE_TOKENS = 128;
constexpr uint32_t TILE_BLOCKS = 32;
constexpr uint32_t HEAD_DIM = 256;
constexpr uint32_t KV_HEADS = 2;
constexpr uint32_t Q_PER_KV = 8;
constexpr uint32_t MAX_M = 128;
constexpr uint32_t MAX_ROWS_PER_AIV = 64;
constexpr uint32_t MAX_G = 16;
constexpr uint32_t META_STRIDE = 32;
constexpr uint32_t NUM_SLOTS = 2;
constexpr uint32_t KV_TILE_BYTES = TILE_TOKENS * HEAD_DIM; // 32768 B

constexpr uint16_t FLAG_QK_BASE = 0;   // 0, 1: AIC -> AIV (ws_s ready)
constexpr uint16_t FLAG_P_BASE = 2;    // 2, 3: AIV -> AIC (ws_s read done & ws_p ready)
constexpr uint16_t FLAG_PV_BASE = 4;   // 4, 5: AIC -> AIV (ws_p read done & ws_o ready)
constexpr uint16_t FLAG_DONE_BASE = 6; // 6, 7: AIV -> AIC (ws_o read done)
} // namespace

struct AttnParamsV13 {
    int32_t num_groups;
    int32_t G;
    int32_t M_pad;
    int32_t max_union_blocks;
    int32_t max_pieces;
    int32_t max_tiles;
    int64_t kv_page_stride;
    int64_t kv_head_stride;
    int64_t ks_page_stride;
    int64_t ks_head_stride;
    int32_t kv_layout_mode; // 0 = HND row-major (Nd2Nz), 1 = 8-stripe NZ (DataCopy)
    int32_t split_k;        // 1 = direct output, >1 = Split-K partial output
    int32_t max_split_k;    // allocated stride for partial_o / partial_lse dim 2
    int32_t has_gate;       // 1 = fuse Sigmoid(gate) * o in UB epilogue
    uint64_t ws_s_addr;
    uint64_t ws_p_addr;
    uint64_t ws_o_addr;
    uint64_t ffts_addr;
    uint64_t partial_o_addr;
    uint64_t partial_lse_addr;
    uint64_t gate_bf16_addr;
};

#define LOAD_KV_TILE_V13(dstL1, gSrc, pcsArr, pcntVar) \
    do { \
        if (p.kv_layout_mode == 0) { \
            AscendC::Nd2NzParams _nd2nz; \
            _nd2nz.ndNum = 1; \
            _nd2nz.dValue = HEAD_DIM; \
            _nd2nz.srcNdMatrixStride = 0; \
            _nd2nz.srcDValue = HEAD_DIM; \
            _nd2nz.dstNzC0Stride = TILE_TOKENS; \
            _nd2nz.dstNzNStride = 1; \
            _nd2nz.dstNzMatrixStride = 0; \
            for (int32_t _k = 0; _k < (pcntVar); ++_k) { \
                int64_t _pk = (pcsArr)[_k]; \
                int32_t _pp = static_cast<int32_t>(_pk >> 24); \
                int32_t _bip = static_cast<int32_t>((_pk >> 16) & 0xFF); \
                int32_t _nb = static_cast<int32_t>((_pk >> 8) & 0xFF); \
                uint32_t _toff = static_cast<uint32_t>(_pk & 31) * 4; \
                _nd2nz.nValue = static_cast<uint16_t>(_nb * 4); \
                int64_t _soff = static_cast<int64_t>(_pp) * p.kv_page_stride + \
                                static_cast<int64_t>(h_kv) * p.kv_head_stride + \
                                static_cast<int64_t>(_bip) * 4 * HEAD_DIM; \
                AscendC::DataCopy((dstL1)[_toff * 32], (gSrc)[_soff], _nd2nz); \
            } \
        } else { \
            AscendC::DataCopyParams _cp; \
            _cp.blockCount = 8; \
            for (int32_t _k = 0; _k < (pcntVar); ++_k) { \
                int64_t _pk = (pcsArr)[_k]; \
                int32_t _pp = static_cast<int32_t>(_pk >> 24); \
                int32_t _bip = static_cast<int32_t>((_pk >> 16) & 0xFF); \
                int32_t _nb = static_cast<int32_t>((_pk >> 8) & 0xFF); \
                uint32_t _toff = static_cast<uint32_t>(_pk & 31) * 4; \
                uint16_t _ntok = static_cast<uint16_t>(_nb * 4); \
                _cp.blockLen = _ntok; \
                _cp.srcStride = 128 - _ntok; \
                _cp.dstStride = 128 - _ntok; \
                int64_t _soff = static_cast<int64_t>(_pp) * p.kv_page_stride + \
                                static_cast<int64_t>(h_kv) * p.kv_head_stride + \
                                static_cast<int64_t>(_bip) * 4 * 32; \
                AscendC::DataCopy((dstL1)[_toff * 32], (gSrc)[_soff], _cp); \
            } \
        } \
    } while (0)

// QSA V13 Attention Kernel:
// - True 3-Stage Modulo Software Pipeline:
//     AIC: Prologue(QK_0) -> Loop lt=0..T-1: [QK_{lt+1} || AIV Softmax_{lt}] -> [PV_{lt} || AIV Softmax_{lt+1}]
//     AIV: Prologue(Softmax_0) -> Loop lt=0..T-1: [Softmax_{lt+1} || AIC PV_{lt}] -> [Accum_{lt} || AIC QK_{lt+2}]
// - Supports M_pad up to 128 (G=1..16) within 128KB L0C (shared l0C) & 192KB UB (chunked 32-row Accum).
// - Supports both kv_layout_mode=0 (HND) and kv_layout_mode=1 (in-place 8-Stripe NZ).
extern "C" __global__ __aicore__ void qsa_v13_attn_kernel(
    GM_ADDR q_int8_gm,
    GM_ADDR q_scale_gm,
    GM_ADDR key_cache_gm,
    GM_ADDR value_cache_gm,
    GM_ADDR key_scales_gm,
    GM_ADDR v_scale_gm,
    GM_ADDR group_token_ids_gm,
    GM_ADDR union_meta_gm,
    GM_ADDR piece_info_gm,
    GM_ADDR tile_piece_range_gm,
    GM_ADDR union_blk_mask_gm,
    GM_ADDR union_blk_id_gm,
    GM_ADDR output_bf16_gm,
    AttnParamsV13 p)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    if (p.ffts_addr != 0) {
        AscendC::SetSyncBaseAddr(p.ffts_addr);
    }
    GM_ADDR ws_s_gm = reinterpret_cast<GM_ADDR>(p.ws_s_addr);
    GM_ADDR ws_p_gm = reinterpret_cast<GM_ADDR>(p.ws_p_addr);
    GM_ADDR ws_o_gm = reinterpret_cast<GM_ADDR>(p.ws_o_addr);

    AscendC::GlobalTensor<int32_t> gUnionMeta;
    gUnionMeta.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(union_meta_gm));

    const int32_t sk = (p.split_k > 1) ? p.split_k : 1;
    const int32_t num_tasks = p.num_groups * static_cast<int32_t>(KV_HEADS) * sk;
    const uint32_t M = static_cast<uint32_t>(p.M_pad);

    const int64_t ws_s_slot_elems = static_cast<int64_t>(MAX_M) * TILE_TOKENS;
    const int64_t ws_p_slot_elems = static_cast<int64_t>(MAX_M) * TILE_TOKENS;
    const int64_t ws_o_slot_elems = static_cast<int64_t>(MAX_M) * HEAD_DIM;

#ifdef __DAV_C220_CUBE__
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::A1> l1QBuf;
    AscendC::TBuf<AscendC::TPosition::A1> l1PBuf;
    AscendC::TBuf<AscendC::TPosition::B1> l1KBuf;
    AscendC::TBuf<AscendC::TPosition::B1> l1VBuf;
    AscendC::TBuf<AscendC::TPosition::A2> l0AQBuf;
    AscendC::TBuf<AscendC::TPosition::A2> l0APBuf;
    AscendC::TBuf<AscendC::TPosition::B2> l0BKBuf;
    AscendC::TBuf<AscendC::TPosition::B2> l0BVBuf;
    AscendC::TBuf<AscendC::TPosition::CO1> l0CBuf; // Shared 128KB L0C for QK (<=64KB) & PV (<=128KB)

    pipe.InitBuffer(l1QBuf, MAX_M * HEAD_DIM);       // 32 KB
    pipe.InitBuffer(l1PBuf, MAX_M * TILE_TOKENS);    // 16 KB
    pipe.InitBuffer(l1KBuf, 2 * KV_TILE_BYTES);      // 64 KB (2 slots)
    pipe.InitBuffer(l1VBuf, 2 * KV_TILE_BYTES);      // 64 KB (2 slots)
    pipe.InitBuffer(l0AQBuf, MAX_M * HEAD_DIM);      // 32 KB
    pipe.InitBuffer(l0APBuf, MAX_M * TILE_TOKENS);   // 16 KB
    pipe.InitBuffer(l0BKBuf, TILE_TOKENS * HEAD_DIM);// 32 KB
    pipe.InitBuffer(l0BVBuf, TILE_TOKENS * HEAD_DIM);// 32 KB
    pipe.InitBuffer(l0CBuf, MAX_M * HEAD_DIM * 4);   // 128 KB

    auto l1Q = l1QBuf.Get<int8_t>();
    auto l1P = l1PBuf.Get<int8_t>();
    auto l1KAll = l1KBuf.Get<int8_t>();
    auto l1VAll = l1VBuf.Get<int8_t>();
    auto l0AQ = l0AQBuf.Get<int8_t>();
    auto l0AP = l0APBuf.Get<int8_t>();
    auto l0BK = l0BKBuf.Get<int8_t>();
    auto l0BV = l0BVBuf.Get<int8_t>();
    auto l0C = l0CBuf.Get<int32_t>();

    AscendC::GlobalTensor<int8_t> gQInt8, gKCache, gVCache, gWsP;
    AscendC::GlobalTensor<int64_t> gPieceInfo;
    AscendC::GlobalTensor<int32_t> gTileRange, gWsS, gWsO;

    gQInt8.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(q_int8_gm));
    gKCache.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(key_cache_gm));
    gVCache.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(value_cache_gm));
    gPieceInfo.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(piece_info_gm));
    gTileRange.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tile_piece_range_gm));
    gWsS.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(ws_s_gm));
    gWsP.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(ws_p_gm));
    gWsO.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(ws_o_gm));

    const uint32_t aicId = AscendC::GetBlockIdx();
    const uint32_t aicNum = AscendC::GetBlockNum();
    const int64_t ws_s_core_base = static_cast<int64_t>(aicId) * NUM_SLOTS * ws_s_slot_elems;
    const int64_t ws_p_core_base = static_cast<int64_t>(aicId) * NUM_SLOTS * ws_p_slot_elems;
    const int64_t ws_o_core_base = static_cast<int64_t>(aicId) * NUM_SLOTS * ws_o_slot_elems;

    const auto ev_m2m1_k0 = pipe.AllocEventID<AscendC::HardEvent::MTE2_MTE1>();
    const auto ev_m2m1_k1 = pipe.AllocEventID<AscendC::HardEvent::MTE2_MTE1>();
    const auto ev_m1m2_k0 = pipe.AllocEventID<AscendC::HardEvent::MTE1_MTE2>();
    const auto ev_m1m2_k1 = pipe.AllocEventID<AscendC::HardEvent::MTE1_MTE2>();
    const auto ev_m2m1_v0 = pipe.AllocEventID<AscendC::HardEvent::MTE2_MTE1>();
    const auto ev_m2m1_v1 = pipe.AllocEventID<AscendC::HardEvent::MTE2_MTE1>();
    const auto ev_m1m2_v0 = pipe.AllocEventID<AscendC::HardEvent::MTE1_MTE2>();
    const auto ev_m1m2_v1 = pipe.AllocEventID<AscendC::HardEvent::MTE1_MTE2>();
    const auto ev_mm1_qk = pipe.AllocEventID<AscendC::HardEvent::M_MTE1>();
    const auto ev_mm1_pv = pipe.AllocEventID<AscendC::HardEvent::M_MTE1>();
    const auto ev_fixm = pipe.AllocEventID<AscendC::HardEvent::FIX_M>();
    const auto ev_m2m1_p = pipe.AllocEventID<AscendC::HardEvent::MTE2_MTE1>();
    const auto ev_m1m2_p = pipe.AllocEventID<AscendC::HardEvent::MTE1_MTE2>();

    auto set_m2m1_k = [&](uint32_t s) __aicore__ { if (s == 0) AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(ev_m2m1_k0); else AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(ev_m2m1_k1); };
    auto wait_m2m1_k = [&](uint32_t s) __aicore__ { if (s == 0) AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(ev_m2m1_k0); else AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(ev_m2m1_k1); };
    auto set_m1m2_k = [&](uint32_t s) __aicore__ { if (s == 0) AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(ev_m1m2_k0); else AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(ev_m1m2_k1); };
    auto wait_m1m2_k = [&](uint32_t s) __aicore__ { if (s == 0) AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(ev_m1m2_k0); else AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(ev_m1m2_k1); };
    auto set_m2m1_v = [&](uint32_t s) __aicore__ { if (s == 0) AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(ev_m2m1_v0); else AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(ev_m2m1_v1); };
    auto wait_m2m1_v = [&](uint32_t s) __aicore__ { if (s == 0) AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(ev_m2m1_v0); else AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(ev_m2m1_v1); };
    auto set_m1m2_v = [&](uint32_t s) __aicore__ { if (s == 0) AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(ev_m1m2_v0); else AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(ev_m1m2_v1); };
    auto wait_m1m2_v = [&](uint32_t s) __aicore__ { if (s == 0) AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(ev_m1m2_v0); else AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(ev_m1m2_v1); };

    int64_t slot_pieces[2][TILE_BLOCKS];
    int32_t slot_pcnt[2] = {0, 0};

    for (int32_t task = static_cast<int32_t>(aicId); task < num_tasks; task += static_cast<int32_t>(aicNum)) {
        int32_t sp = task % sk;
        int32_t gh = task / sk;
        int32_t grp = gh / static_cast<int32_t>(KV_HEADS);
        int32_t h_kv = gh % static_cast<int32_t>(KV_HEADS);
        int32_t req_id = gUnionMeta.GetValue(static_cast<int64_t>(grp) * META_STRIDE + 0);
        int32_t U = gUnionMeta.GetValue(static_cast<int64_t>(grp) * META_STRIDE + 1);
        int32_t num_tiles = gUnionMeta.GetValue(static_cast<int64_t>(grp) * META_STRIDE + 4);
        if (req_id < 0 || U <= 0 || num_tiles <= 0) continue;
        int32_t t_begin = (sp * num_tiles) / sk;
        int32_t t_end = ((sp + 1) * num_tiles) / sk;
        int32_t local_tiles = t_end - t_begin;
        if (local_tiles <= 0) continue;

        // Load Q_int8 [M, 256] once -> L1 -> L0A resident
        {
            int64_t qOff = (static_cast<int64_t>(grp) * KV_HEADS + h_kv) * M * HEAD_DIM;
            AscendC::Nd2NzParams qNd2Nz;
            qNd2Nz.ndNum = 1; qNd2Nz.nValue = M; qNd2Nz.dValue = HEAD_DIM;
            qNd2Nz.srcNdMatrixStride = 0; qNd2Nz.srcDValue = HEAD_DIM;
            qNd2Nz.dstNzC0Stride = M; qNd2Nz.dstNzNStride = 1; qNd2Nz.dstNzMatrixStride = 0;
            AscendC::DataCopy(l1Q, gQInt8[qOff], qNd2Nz);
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
        bool qk_m_done = false;
        bool pv_m_done = false;
        bool l0c_fix_done = false;

        auto fetch_k_tile = [&](uint32_t s, int32_t t_id) __aicore__ {
            if (k_mte1_done[s]) {
                wait_m1m2_k(s);
                k_mte1_done[s] = false;
            }
            int64_t trOff = static_cast<int64_t>(grp) * p.max_tiles * 2 + static_cast<int64_t>(t_id) * 2;
            int32_t p_start = gTileRange.GetValue(trOff + 0);
            int32_t p_end = gTileRange.GetValue(trOff + 1);
            int32_t cnt = p_end - p_start;
            if (cnt > static_cast<int32_t>(TILE_BLOCKS)) cnt = static_cast<int32_t>(TILE_BLOCKS);
            slot_pcnt[s] = cnt;
            int64_t piBase = static_cast<int64_t>(grp) * p.max_pieces + p_start;
            for (int32_t k = 0; k < cnt; ++k) slot_pieces[s][k] = gPieceInfo.GetValue(piBase + k);
            auto l1KSlot = l1KAll[s * KV_TILE_BYTES];
            LOAD_KV_TILE_V13(l1KSlot, gKCache, slot_pieces[s], cnt);
            set_m2m1_k(s);
        };

        auto run_qk_and_prefetch_v = [&](uint32_t s) __aicore__ {
            wait_m2m1_k(s);
            if (qk_m_done) {
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(ev_mm1_qk);
                qk_m_done = false;
            }
            {
                auto l1KSlot = l1KAll[s * KV_TILE_BYTES];
                AscendC::LoadData2DParams ldK;
                ldK.startIndex = 0; ldK.repeatTimes = 64; ldK.srcStride = 1;
                ldK.sid = 0; ldK.dstGap = 0; ldK.ifTranspose = false; ldK.addrMode = 0;
                AscendC::LoadData(l0BK, l1KSlot, ldK);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID1);
            set_m1m2_k(s);
            k_mte1_done[s] = true;

            // Async fetch V[s] while QK[s] runs on Cube!
            if (v_mte1_done[s]) {
                wait_m1m2_v(s);
                v_mte1_done[s] = false;
            }
            {
                auto l1VSlot = l1VAll[s * KV_TILE_BYTES];
                LOAD_KV_TILE_V13(l1VSlot, gVCache, slot_pieces[s], slot_pcnt[s]);
                set_m2m1_v(s);
            }

            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID1);
            if (l0c_fix_done) {
                AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(ev_fixm);
                l0c_fix_done = false;
            }
            {
                AscendC::MmadParams mmQk;
                mmQk.m = M; mmQk.n = TILE_TOKENS; mmQk.k = HEAD_DIM; mmQk.cmatrixInitVal = true;
                AscendC::Mmad(l0C, l0AQ, l0BK, mmQk);
                if ((M / 16U) * (TILE_TOKENS / 16U) < 10U) AscendC::PipeBarrier<PIPE_M>();
            }
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(ev_mm1_qk);
            qk_m_done = true;
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
            {
                AscendC::FixpipeParamsV220 fpQk;
                fpQk.mSize = M; fpQk.nSize = TILE_TOKENS; fpQk.srcStride = M; fpQk.dstStride = TILE_TOKENS;
                fpQk.quantPre = QuantMode_t::NoQuant; fpQk.reluEn = false; fpQk.unitFlag = 0;
                AscendC::Fixpipe<int32_t, int32_t, AscendC::CFG_ROW_MAJOR>(
                    gWsS[ws_s_core_base + static_cast<int64_t>(s) * ws_s_slot_elems], l0C, fpQk);
            }
            AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(FLAG_QK_BASE + s);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(ev_fixm);
            l0c_fix_done = true;
        };

        // PROLOGUE: fetch K_0 -> QK_0 (+ prefetch V_0) -> prefetch K_1
        fetch_k_tile(0, t_begin);
        run_qk_and_prefetch_v(0);
        if (local_tiles > 1) {
            fetch_k_tile(1, t_begin + 1);
        }

        // STEADY-STATE 3-STAGE MODULO LOOP:
        // Iteration lt: run QK_{lt+1} (overlaps AIV Softmax_{lt}!) -> run PV_{lt} (overlaps AIV Softmax_{lt+1}!)
        for (int32_t lt = 0; lt < local_tiles; ++lt) {
            uint32_t slot = static_cast<uint32_t>(lt) & 1u;
            uint32_t nslot = slot ^ 1u;

            // Stage A: Run QK_{lt+1} BEFORE stalling on FLAG_P[slot]!
            // ws_s[nslot] is 100% free: for lt=0 unused; for lt>=1, iter lt-1 waited FLAG_P[nslot]!
            if (lt + 1 < local_tiles) {
                run_qk_and_prefetch_v(nslot);
            }

            // Stage B: Prepare V[slot] -> L0B, prefetch K_{lt+2} into l1K[slot], then run PV_{lt}
            wait_m2m1_v(slot);
            if (pv_m_done) {
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(ev_mm1_pv);
                pv_m_done = false;
            }
            {
                auto l1VSlot = l1VAll[slot * KV_TILE_BYTES];
                AscendC::LoadData2dTransposeParams ldV;
                ldV.startIndex = 0; ldV.repeatTimes = HEAD_DIM / 32; ldV.srcStride = TILE_TOKENS / 32;
                ldV.dstGap = 1; ldV.dstFracGap = 0;
                for (uint32_t ki = 0; ki < TILE_TOKENS / 32; ++ki) {
                    AscendC::LoadDataWithTranspose(l0BV[ki * 32 * HEAD_DIM], l1VSlot[ki * 32 * 32], ldV);
                }
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID2);
            set_m1m2_v(slot);
            v_mte1_done[slot] = true;

            if (lt + 2 < local_tiles) {
                fetch_k_tile(slot, t_begin + lt + 2);
            }

            AscendC::CrossCoreWaitFlag(FLAG_P_BASE + slot);
            {
                AscendC::Nd2NzParams pNd2Nz;
                pNd2Nz.ndNum = 1; pNd2Nz.nValue = M; pNd2Nz.dValue = TILE_TOKENS;
                pNd2Nz.srcNdMatrixStride = 0; pNd2Nz.srcDValue = TILE_TOKENS;
                pNd2Nz.dstNzC0Stride = M; pNd2Nz.dstNzNStride = 1; pNd2Nz.dstNzMatrixStride = 0;
                AscendC::DataCopy(l1P, gWsP[ws_p_core_base + static_cast<int64_t>(slot) * ws_p_slot_elems], pNd2Nz);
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

            if (lt >= static_cast<int32_t>(NUM_SLOTS)) {
                AscendC::CrossCoreWaitFlag(FLAG_DONE_BASE + slot);
            }
            if (l0c_fix_done) {
                AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(ev_fixm);
                l0c_fix_done = false;
            }
            {
                AscendC::MmadParams mmPv;
                mmPv.m = M; mmPv.n = HEAD_DIM; mmPv.k = TILE_TOKENS; mmPv.cmatrixInitVal = true;
                AscendC::Mmad(l0C, l0AP, l0BV, mmPv);
                if ((M / 16U) * (HEAD_DIM / 16U) < 10U) AscendC::PipeBarrier<PIPE_M>();
            }
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(ev_mm1_pv);
            pv_m_done = true;
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EVENT_ID1);
            {
                AscendC::FixpipeParamsV220 fpPv;
                fpPv.mSize = M; fpPv.nSize = HEAD_DIM; fpPv.srcStride = M; fpPv.dstStride = HEAD_DIM;
                fpPv.quantPre = QuantMode_t::NoQuant; fpPv.reluEn = false; fpPv.unitFlag = 0;
                AscendC::Fixpipe<int32_t, int32_t, AscendC::CFG_ROW_MAJOR>(
                    gWsO[ws_o_core_base + static_cast<int64_t>(slot) * ws_o_slot_elems], l0C, fpPv);
            }
            AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(FLAG_PV_BASE + slot);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(ev_fixm);
            l0c_fix_done = true;
        }

        // Epilogue drain
        if (k_mte1_done[0]) wait_m1m2_k(0);
        if (k_mte1_done[1]) wait_m1m2_k(1);
        if (v_mte1_done[0]) wait_m1m2_v(0);
        if (v_mte1_done[1]) wait_m1m2_v(1);
        if (qk_m_done) AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(ev_mm1_qk);
        if (pv_m_done) AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(ev_mm1_pv);
        if (l0c_fix_done) AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(ev_fixm);
        int32_t drain_cnt = (local_tiles < static_cast<int32_t>(NUM_SLOTS)) ? local_tiles : static_cast<int32_t>(NUM_SLOTS);
        for (int32_t d = 0; d < drain_cnt; ++d) {
            uint32_t s = static_cast<uint32_t>(local_tiles - drain_cnt + d) & 1u;
            AscendC::CrossCoreWaitFlag(FLAG_DONE_BASE + s);
        }
    }
#endif

#ifdef __DAV_C220_VEC__
    const uint32_t ROWS = M / 2; // <= 64 (supports M=16,32,64,128!)

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> accOBuf;     // 64 KB (64 x 256 f32)
    AscendC::TBuf<AscendC::TPosition::VECCALC> bufA;        // 32 KB (disjoint ping: sF32 / pF16 / oTmpI32 / gateBf16 / oOutBf16)
    AscendC::TBuf<AscendC::TPosition::VECCALC> bufB;        // 32 KB (disjoint pong: sI32 / pF32 / oTmpF32)
    AscendC::TBuf<AscendC::TPosition::VECCALC> pI8Buf;      //  8 KB (64 x 128 int8)
    AscendC::TBuf<AscendC::TPosition::VECCALC> redHalfBuf;  // 16 KB (64 x 64 f32)
    AscendC::TBuf<AscendC::TPosition::VECCALC> kScaleBuf;   // 512 B
    AscendC::TBuf<AscendC::TPosition::VECCALC> ksScratchBuf;// 1024 B
    AscendC::TBuf<AscendC::TPosition::VECCALC> bmaskBuf;    // 64 B (32 uint16)
    AscendC::TBuf<AscendC::TPosition::VECCALC> bidBuf;      // 128 B
    AscendC::TBuf<AscendC::TPosition::VECCALC> vScaleBuf;   // 1024 B
    AscendC::TBuf<AscendC::TPosition::VECCALC> maskU8Buf;   // 1024 B (8*128)
    AscendC::TBuf<AscendC::TPosition::VECCALC> maskF16Buf;  // 2048 B
    AscendC::TBuf<AscendC::TPosition::VECCALC> maskF32Buf;  // 4096 B
    AscendC::TBuf<AscendC::TPosition::VECCALC> maskBiasBuf; // 4096 B
    AscendC::TBuf<AscendC::TPosition::VECCALC> qScaleRowBuf;// 256 B
    AscendC::TBuf<AscendC::TPosition::VECCALC> qScaleBrcbBuf;// 2048 B
    AscendC::TBuf<AscendC::TPosition::VECCALC> tMaxBuf;     // 256 B
    AscendC::TBuf<AscendC::TPosition::VECCALC> tSumBuf;     // 256 B
    AscendC::TBuf<AscendC::TPosition::VECCALC> alphaBuf;    // 256 B
    AscendC::TBuf<AscendC::TPosition::VECCALC> negMaxBuf;   // 256 B
    AscendC::TBuf<AscendC::TPosition::VECCALC> alphaBrcbBuf;// 4096 B (2 slots x 64 x 8 f32!)
    AscendC::TBuf<AscendC::TPosition::VECCALC> negMaxBrcbBuf;// 2048 B
    AscendC::TBuf<AscendC::TPosition::VECCALC> lseOutBuf;   // 512 B

    pipe.InitBuffer(accOBuf, MAX_ROWS_PER_AIV * HEAD_DIM * 4);
    pipe.InitBuffer(bufA, MAX_ROWS_PER_AIV * TILE_TOKENS * 4);
    pipe.InitBuffer(bufB, MAX_ROWS_PER_AIV * TILE_TOKENS * 4);
    pipe.InitBuffer(pI8Buf, MAX_ROWS_PER_AIV * TILE_TOKENS);
    pipe.InitBuffer(redHalfBuf, MAX_ROWS_PER_AIV * 64 * 4);
    pipe.InitBuffer(kScaleBuf, TILE_TOKENS * 4);
    pipe.InitBuffer(ksScratchBuf, 256 * 4);
    pipe.InitBuffer(bmaskBuf, TILE_BLOCKS * 2);
    pipe.InitBuffer(bidBuf, TILE_BLOCKS * 4);
    pipe.InitBuffer(vScaleBuf, HEAD_DIM * 4);
    pipe.InitBuffer(maskU8Buf, (MAX_G / 2) * TILE_TOKENS);
    pipe.InitBuffer(maskF16Buf, (MAX_G / 2) * TILE_TOKENS * 2);
    pipe.InitBuffer(maskF32Buf, (MAX_G / 2) * TILE_TOKENS * 4);
    pipe.InitBuffer(maskBiasBuf, (MAX_G / 2) * TILE_TOKENS * 4);
    pipe.InitBuffer(qScaleRowBuf, MAX_ROWS_PER_AIV * 4);
    pipe.InitBuffer(qScaleBrcbBuf, MAX_ROWS_PER_AIV * 8 * 4);
    pipe.InitBuffer(tMaxBuf, MAX_ROWS_PER_AIV * 4);
    pipe.InitBuffer(tSumBuf, MAX_ROWS_PER_AIV * 4);
    pipe.InitBuffer(alphaBuf, MAX_ROWS_PER_AIV * 4);
    pipe.InitBuffer(negMaxBuf, MAX_ROWS_PER_AIV * 4);
    pipe.InitBuffer(alphaBrcbBuf, 2 * MAX_ROWS_PER_AIV * 8 * 4);
    pipe.InitBuffer(negMaxBrcbBuf, MAX_ROWS_PER_AIV * 8 * 4);
    pipe.InitBuffer(lseOutBuf, MAX_ROWS_PER_AIV * 2 * 4);

    auto accO = accOBuf.Get<float>();
    auto sF32 = bufA.Get<float>();
    auto pF16 = bufA.Get<half>();
    auto oTmpI32 = bufA.Get<int32_t>();
    auto gateBf16Ub = bufA.Get<bfloat16_t>();
    auto oOutBf16 = bufA.Get<bfloat16_t>();

    auto sI32 = bufB.Get<int32_t>();
    auto pF32 = bufB.Get<float>();
    auto oTmpF32 = bufB.Get<float>();

    auto pI8 = pI8Buf.Get<int8_t>();
    auto redHalfUb = redHalfBuf.Get<float>();
    auto kScaleUb = kScaleBuf.Get<float>();
    auto kScaleU64 = kScaleBuf.Get<uint64_t>();
    auto ksScratchUb = ksScratchBuf.Get<float>();
    auto ksScratchU64 = ksScratchBuf.Get<uint64_t>();
    auto bmaskUb = bmaskBuf.Get<uint16_t>();
    auto bidUb = bidBuf.Get<int32_t>();
    auto vScaleUb = vScaleBuf.Get<float>();
    auto maskU8Ub = maskU8Buf.Get<uint8_t>();
    auto maskU32Ub = maskU8Buf.Get<uint32_t>();
    auto maskF16Ub = maskF16Buf.Get<half>();
    auto maskF32Ub = maskF32Buf.Get<float>();
    auto maskBiasUb = maskBiasBuf.Get<float>();
    auto qScaleRowUb = qScaleRowBuf.Get<float>();
    auto qScaleBrcb = qScaleBrcbBuf.Get<float>();
    auto tMaxUb = tMaxBuf.Get<float>();
    auto tSumUb = tSumBuf.Get<float>();
    auto alphaUb = alphaBuf.Get<float>();
    auto negMaxUb = negMaxBuf.Get<float>();
    auto alphaBrcbAll = alphaBrcbBuf.Get<float>();
    auto negMaxBrcb = negMaxBrcbBuf.Get<float>();
    auto lseOutUb = lseOutBuf.Get<float>();

    AscendC::GlobalTensor<float> gQScale, gKeyScales, gVScale, gPartO, gPartLse;
    AscendC::GlobalTensor<int32_t> gGrpToks, gTileRange, gUnionBlkId, gWsS, gWsO;
    AscendC::GlobalTensor<int64_t> gPieceInfo;
    AscendC::GlobalTensor<uint16_t> gUnionBlkMask;
    AscendC::GlobalTensor<int8_t> gWsP;
    AscendC::GlobalTensor<bfloat16_t> gOutBf16, gGateBf16;

    gQScale.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(q_scale_gm));
    gKeyScales.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(key_scales_gm));
    gVScale.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(v_scale_gm));
    gGrpToks.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(group_token_ids_gm));
    gPieceInfo.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(piece_info_gm));
    gTileRange.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tile_piece_range_gm));
    gUnionBlkMask.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(union_blk_mask_gm));
    gUnionBlkId.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(union_blk_id_gm));
    gWsS.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(ws_s_gm));
    gWsP.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(ws_p_gm));
    gWsO.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(ws_o_gm));
    gOutBf16.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output_bf16_gm));
    if (p.has_gate) gGateBf16.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p.gate_bf16_addr));
    if (sk > 1) {
        gPartO.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(p.partial_o_addr));
        gPartLse.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(p.partial_lse_addr));
    }

    const uint32_t aivIdx = AscendC::GetBlockIdx();
    const uint32_t aicId = aivIdx / 2;
    const uint32_t subId = AscendC::GetSubBlockIdx();
    const uint32_t aicNum = AscendC::GetBlockNum();
    const uint32_t row_start = subId * ROWS;
    const int32_t g_start = static_cast<int32_t>(row_start / Q_PER_KV);
    const int32_t g_end = static_cast<int32_t>((row_start + ROWS + Q_PER_KV - 1) / Q_PER_KV);
    const int32_t g_cnt = (g_end <= p.G) ? (g_end - g_start) : ((p.G > g_start) ? (p.G - g_start) : 0);

    const int64_t ws_s_core_base = static_cast<int64_t>(aicId) * NUM_SLOTS * ws_s_slot_elems;
    const int64_t ws_p_core_base = static_cast<int64_t>(aicId) * NUM_SLOTS * ws_p_slot_elems;
    const int64_t ws_o_core_base = static_cast<int64_t>(aicId) * NUM_SLOTS * ws_o_slot_elems;

    AscendC::BinaryRepeatParams bcast128{1, 1, 1, 16, 16, 0};
    AscendC::BinaryRepeatParams fold128to64{1, 1, 1, 8, 16, 16};
    AscendC::BinaryRepeatParams bcast256{1, 1, 1, 32, 32, 0};

    float row_max[MAX_ROWS_PER_AIV];
    float row_sum[MAX_ROWS_PER_AIV];
    float row_alpha[2][MAX_ROWS_PER_AIV];
    uint8_t row_active[2][MAX_ROWS_PER_AIV];
    bool any_exp_slot[2] = {false, false};
    int32_t tok_ids[MAX_G];
    int32_t tok_lim[MAX_G];
    int64_t aiv_pieces[TILE_BLOCKS];
    int32_t aiv_soff[TILE_BLOCKS];

    for (int32_t task = static_cast<int32_t>(aicId); task < num_tasks; task += static_cast<int32_t>(aicNum)) {
        int32_t sp = task % sk;
        int32_t gh = task / sk;
        int32_t grp = gh / static_cast<int32_t>(KV_HEADS);
        int32_t h_kv = gh % static_cast<int32_t>(KV_HEADS);
        int32_t req_id = gUnionMeta.GetValue(static_cast<int64_t>(grp) * META_STRIDE + 0);
        int32_t U = gUnionMeta.GetValue(static_cast<int64_t>(grp) * META_STRIDE + 1);
        int32_t num_tiles = gUnionMeta.GetValue(static_cast<int64_t>(grp) * META_STRIDE + 4);

        for (int32_t g = 0; g < p.G; ++g) {
            tok_ids[g] = gGrpToks.GetValue(static_cast<int64_t>(grp) * p.G + g);
            tok_lim[g] = gUnionMeta.GetValue(static_cast<int64_t>(grp) * META_STRIDE + 8 + g);
        }

        int32_t t_begin = (num_tiles > 0) ? ((sp * num_tiles) / sk) : 0;
        int32_t t_end = (num_tiles > 0) ? (((sp + 1) * num_tiles) / sk) : 0;
        int32_t local_tiles = t_end - t_begin;

        if (req_id < 0 || U <= 0 || local_tiles <= 0) {
            if (sk == 1) {
                AscendC::Duplicate(oOutBf16, static_cast<bfloat16_t>(0.0f), HEAD_DIM);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                for (uint32_t r = 0; r < ROWS; ++r) {
                    uint32_t gr = row_start + r;
                    int32_t g = static_cast<int32_t>(gr / Q_PER_KV);
                    int32_t h_in = static_cast<int32_t>(gr % Q_PER_KV);
                    if (g < p.G && tok_ids[g] >= 0) {
                        int64_t outOff = (static_cast<int64_t>(tok_ids[g]) * (KV_HEADS * Q_PER_KV) + (h_kv * Q_PER_KV + h_in)) * HEAD_DIM;
                        AscendC::DataCopy(gOutBf16[outOff], oOutBf16, HEAD_DIM);
                    }
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            } else {
                AscendC::Duplicate(accO, 0.0f, ROWS * HEAD_DIM);
                for (uint32_t r = 0; r < ROWS; ++r) {
                    lseOutUb.SetValue(r * 2 + 0, -1.0e30f);
                    lseOutUb.SetValue(r * 2 + 1, 0.0f);
                }
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
                int32_t msk = (p.max_split_k >= sk) ? p.max_split_k : sk;
                int64_t partBase = ((static_cast<int64_t>(grp) * KV_HEADS + h_kv) * msk + sp) * M + row_start;
                AscendC::DataCopy(gPartO[partBase * HEAD_DIM], accO, ROWS * HEAD_DIM);
                AscendC::DataCopy(gPartLse[partBase * 2], lseOutUb, ROWS * 2);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            }
            continue;
        }

        AscendC::DataCopy(vScaleUb, gVScale[static_cast<int64_t>(h_kv) * HEAD_DIM], HEAD_DIM);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

        int64_t qsBase = (static_cast<int64_t>(grp) * KV_HEADS + h_kv) * M + row_start;
        for (uint32_t r = 0; r < ROWS; ++r) {
            qScaleRowUb.SetValue(r, gQScale.GetValue(qsBase + r));
            row_max[r] = -1.0e30f;
            row_sum[r] = 0.0f;
            row_alpha[0][r] = 1.0f;
            row_alpha[1][r] = 1.0f;
        }
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::Brcb(qScaleBrcb, qScaleRowUb, static_cast<uint8_t>(ROWS / 8), AscendC::BrcbRepeatParams(1, 8));
        AscendC::Duplicate(accO, 0.0f, ROWS * HEAD_DIM);
        AscendC::PipeBarrier<PIPE_V>();

        auto run_softmax_tile = [&](int32_t t, uint32_t slot) __aicore__ {
            int64_t trOff = static_cast<int64_t>(grp) * p.max_tiles * 2 + static_cast<int64_t>(t) * 2;
            int32_t p_start = gTileRange.GetValue(trOff + 0);
            int32_t p_end = gTileRange.GetValue(trOff + 1);
            int32_t pcnt = p_end - p_start;
            if (pcnt > static_cast<int32_t>(TILE_BLOCKS)) pcnt = static_cast<int32_t>(TILE_BLOCKS);
            int64_t piBase = static_cast<int64_t>(grp) * p.max_pieces + p_start;

            int32_t cur_soff = 0;
            AscendC::DataCopyPadExtParams<float> ksPad{false, 0, 0, 0.0f};
            for (int32_t pi = 0; pi < pcnt; ++pi) {
                int64_t pk = gPieceInfo.GetValue(piBase + pi);
                aiv_pieces[pi] = pk;
                int32_t pp = static_cast<int32_t>(pk >> 24);
                int32_t bip = static_cast<int32_t>((pk >> 16) & 0xFF);
                int32_t nb = static_cast<int32_t>((pk >> 8) & 0xFF);
                aiv_soff[pi] = cur_soff;
                AscendC::DataCopyExtParams ksCp{1, static_cast<uint32_t>(nb * 16), 0, 0, 0};
                int64_t ksSrc = static_cast<int64_t>(pp) * p.ks_page_stride +
                                static_cast<int64_t>(h_kv) * p.ks_head_stride +
                                static_cast<int64_t>(bip) * 4;
                AscendC::DataCopyPad(ksScratchUb[cur_soff], gKeyScales[ksSrc], ksCp, ksPad);
                cur_soff += ((nb * 4 + 7) & (~7));
            }
            int64_t bmOff = static_cast<int64_t>(grp) * p.max_union_blocks + static_cast<int64_t>(t) * TILE_BLOCKS;
            AscendC::DataCopy(bmaskUb, gUnionBlkMask[bmOff], TILE_BLOCKS);
            AscendC::DataCopy(bidUb, gUnionBlkId[bmOff], TILE_BLOCKS);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);

            for (int32_t u = 0; u < 64; ++u) kScaleU64.SetValue(u, 0ULL);
            for (int32_t pi = 0; pi < pcnt; ++pi) {
                int64_t pk = aiv_pieces[pi];
                int32_t nb = static_cast<int32_t>((pk >> 8) & 0xFF);
                int32_t us = static_cast<int32_t>(pk & 31);
                int32_t sU64 = aiv_soff[pi] >> 1;
                int32_t dU64 = us * 2;
                for (int32_t b = 0; b < nb * 2; ++b) {
                    kScaleU64.SetValue(dU64 + b, ksScratchU64.GetValue(sU64 + b));
                }
            }

            // Fast mask with uint16_t group bitmask
            int32_t last_valid_b = -1;
            for (int32_t u = static_cast<int32_t>(TILE_BLOCKS) - 1; u >= 0; --u) {
                int32_t b = bidUb.GetValue(u);
                if (b >= 0) { last_valid_b = b; break; }
            }
            for (int32_t gi = 0; gi < g_cnt; ++gi) {
                int32_t g = g_start + gi;
                uint16_t bit = static_cast<uint16_t>(1u << g);
                int32_t lim = tok_lim[g];
                int32_t lim_blk = (lim >= 0) ? (lim >> 2) : -1;
                uint32_t u32Base = static_cast<uint32_t>(gi) * TILE_BLOCKS;
                if (lim < 0 || last_valid_b < 0) {
                    for (uint32_t u = 0; u < TILE_BLOCKS; ++u) maskU32Ub.SetValue(u32Base + u, 0u);
                } else if (last_valid_b < lim_blk) {
                    for (uint32_t u = 0; u < TILE_BLOCKS; ++u) {
                        uint16_t m = bmaskUb.GetValue(u);
                        maskU32Ub.SetValue(u32Base + u, (m & bit) ? 0x01010101u : 0u);
                    }
                } else {
                    for (uint32_t u = 0; u < TILE_BLOCKS; ++u) {
                        uint16_t m = bmaskUb.GetValue(u);
                        if ((m & bit) == 0) {
                            maskU32Ub.SetValue(u32Base + u, 0u);
                        } else {
                            int32_t b = bidUb.GetValue(u);
                            if (b < 0 || b > lim_blk) {
                                maskU32Ub.SetValue(u32Base + u, 0u);
                            } else if (b < lim_blk) {
                                maskU32Ub.SetValue(u32Base + u, 0x01010101u);
                            } else {
                                int32_t rem = (lim & 3) + 1;
                                uint32_t packed = (rem == 1) ? 0x00000001u :
                                                  (rem == 2) ? 0x00000101u :
                                                  (rem == 3) ? 0x00010101u : 0x01010101u;
                                maskU32Ub.SetValue(u32Base + u, packed);
                            }
                        }
                    }
                }
            }
            AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
            AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID3);

            if (g_cnt > 0) {
                uint32_t mLen = static_cast<uint32_t>(g_cnt) * TILE_TOKENS;
                AscendC::Cast(maskF16Ub, maskU8Ub, AscendC::RoundMode::CAST_NONE, mLen);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(maskF32Ub, maskF16Ub, AscendC::RoundMode::CAST_NONE, mLen);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Adds(maskBiasUb, maskF32Ub, -1.0f, mLen);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Muls(maskBiasUb, maskBiasUb, 1.0e30f, mLen);
            }

            AscendC::CrossCoreWaitFlag(FLAG_QK_BASE + slot);
            int64_t sOff = ws_s_core_base + static_cast<int64_t>(slot) * ws_s_slot_elems +
                           static_cast<int64_t>(row_start) * TILE_TOKENS;
            AscendC::DataCopy(sI32, gWsS[sOff], ROWS * TILE_TOKENS);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);

            // Disjoint Cast: sI32 (bufB) -> sF32 (bufA)
            AscendC::Cast(sF32, sI32, AscendC::RoundMode::CAST_NONE, ROWS * TILE_TOKENS);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);

            AscendC::Mul(sF32[0], sF32[0], kScaleUb[0], 64, static_cast<uint8_t>(ROWS), bcast128);
            AscendC::Mul(sF32[64], sF32[64], kScaleUb[64], 64, static_cast<uint8_t>(ROWS), bcast128);
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::Mul(sF32[0], sF32[0], qScaleBrcb, 64, static_cast<uint8_t>(ROWS),
                         AscendC::BinaryRepeatParams(1, 1, 0, 16, 16, 1));
            AscendC::Mul(sF32[64], sF32[64], qScaleBrcb, 64, static_cast<uint8_t>(ROWS),
                         AscendC::BinaryRepeatParams(1, 1, 0, 16, 16, 1));
            AscendC::PipeBarrier<PIPE_V>();

            for (int32_t gi = 0; gi < g_cnt; ++gi) {
                uint32_t rBase = static_cast<uint32_t>(gi) * Q_PER_KV * TILE_TOKENS;
                uint32_t mBase = static_cast<uint32_t>(gi) * TILE_TOKENS;
                AscendC::Add(sF32[rBase], sF32[rBase], maskBiasUb[mBase], 64, static_cast<uint8_t>(Q_PER_KV), bcast128);
                AscendC::Add(sF32[rBase + 64], sF32[rBase + 64], maskBiasUb[mBase + 64], 64, static_cast<uint8_t>(Q_PER_KV), bcast128);
            }
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::Max(redHalfUb, sF32[0], sF32[64], 64, static_cast<uint8_t>(ROWS), fold128to64);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::WholeReduceMax(tMaxUb, redHalfUb, 64, static_cast<int32_t>(ROWS), 1, 1, 8, AscendC::ReduceOrder::ORDER_ONLY_VALUE);

            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

            bool any_exp = false;
            for (uint32_t r = 0; r < ROWS; ++r) {
                int32_t g = static_cast<int32_t>((row_start + r) / Q_PER_KV);
                if (g >= p.G || tok_ids[g] < 0) {
                    row_active[slot][r] = 0;
                    row_alpha[slot][r] = 1.0f;
                    alphaUb.SetValue(r, 0.0f);
                    negMaxUb.SetValue(r, -1.0e30f);
                    continue;
                }
                float t_max = tMaxUb.GetValue(r);
                if (t_max <= -1.0e20f) {
                    row_active[slot][r] = 0;
                    row_alpha[slot][r] = 1.0f;
                    alphaUb.SetValue(r, 0.0f);
                    negMaxUb.SetValue(r, -1.0e30f);
                } else {
                    row_active[slot][r] = 1;
                    float prev_max = row_max[r];
                    float new_max = (prev_max > t_max) ? prev_max : t_max;
                    row_max[r] = new_max;
                    alphaUb.SetValue(r, (prev_max > -1.0e20f) ? (prev_max - new_max) : -100.0f);
                    negMaxUb.SetValue(r, -new_max);
                    any_exp = true;
                }
            }
            any_exp_slot[slot] = any_exp;

            AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
            if (any_exp) {
                AscendC::Exp(alphaUb, alphaUb, ROWS);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
                AscendC::PipeBarrier<PIPE_V>();
            }
            AscendC::Brcb(negMaxBrcb, negMaxUb, static_cast<uint8_t>(ROWS / 8), AscendC::BrcbRepeatParams(1, 8));
            if (any_exp) {
                auto alphaBrcbSlot = alphaBrcbAll[slot * MAX_ROWS_PER_AIV * 8];
                AscendC::Brcb(alphaBrcbSlot, alphaUb, static_cast<uint8_t>(ROWS / 8), AscendC::BrcbRepeatParams(1, 8));
            }
            AscendC::PipeBarrier<PIPE_V>();

            // Disjoint Add: sF32 (bufA) -> pF32 (bufB)
            AscendC::Add(pF32[0], sF32[0], negMaxBrcb, 64, static_cast<uint8_t>(ROWS),
                         AscendC::BinaryRepeatParams(1, 1, 0, 16, 16, 1));
            AscendC::Add(pF32[64], sF32[64], negMaxBrcb, 64, static_cast<uint8_t>(ROWS),
                         AscendC::BinaryRepeatParams(1, 1, 0, 16, 16, 1));
            AscendC::PipeBarrier<PIPE_V>();
            if (any_exp) {
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
                for (uint32_t r = 0; r < ROWS; ++r) {
                    if (row_active[slot][r]) row_alpha[slot][r] = alphaUb.GetValue(r);
                }
            }
            AscendC::Exp(pF32, pF32, ROWS * TILE_TOKENS);
            AscendC::PipeBarrier<PIPE_V>();

            for (int32_t gi = 0; gi < g_cnt; ++gi) {
                uint32_t rBase = static_cast<uint32_t>(gi) * Q_PER_KV * TILE_TOKENS;
                uint32_t mBase = static_cast<uint32_t>(gi) * TILE_TOKENS;
                AscendC::Mul(pF32[rBase], pF32[rBase], maskF32Ub[mBase], 64, static_cast<uint8_t>(Q_PER_KV), bcast128);
                AscendC::Mul(pF32[rBase + 64], pF32[rBase + 64], maskF32Ub[mBase + 64], 64, static_cast<uint8_t>(Q_PER_KV), bcast128);
            }
            for (uint32_t r = static_cast<uint32_t>(g_cnt) * Q_PER_KV; r < ROWS; ++r) {
                AscendC::Duplicate(pF32[r * TILE_TOKENS], 0.0f, TILE_TOKENS);
            }
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::Add(redHalfUb, pF32[0], pF32[64], 64, static_cast<uint8_t>(ROWS), fold128to64);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::WholeReduceSum(tSumUb, redHalfUb, 64, static_cast<int32_t>(ROWS), 1, 1, 8);

            AscendC::Muls(pF32, pF32, 127.0f, ROWS * TILE_TOKENS);
            AscendC::PipeBarrier<PIPE_V>();
            // Disjoint Cast: pF32 (bufB) -> pF16 (bufA) -> pI8 (pI8Buf)
            AscendC::Cast(pF16, pF32, AscendC::RoundMode::CAST_ODD, ROWS * TILE_TOKENS);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(pI8, pF16, AscendC::RoundMode::CAST_RINT, ROWS * TILE_TOKENS);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);

            int64_t pOff = ws_p_core_base + static_cast<int64_t>(slot) * ws_p_slot_elems +
                           static_cast<int64_t>(row_start) * TILE_TOKENS;
            AscendC::DataCopy(gWsP[pOff], pI8, ROWS * TILE_TOKENS);
            AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(FLAG_P_BASE + slot);
            // Ensure pI8 MTE3 finishes before next Softmax overwrites pI8Buf
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);

            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
            for (uint32_t r = 0; r < ROWS; ++r) {
                if (row_active[slot][r]) {
                    row_sum[r] = row_sum[r] * row_alpha[slot][r] + tSumUb.GetValue(r);
                }
            }
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
        };

        auto run_accum_tile = [&](uint32_t slot) __aicore__ {
            AscendC::CrossCoreWaitFlag(FLAG_PV_BASE + slot);
            int64_t oBase = ws_o_core_base + static_cast<int64_t>(slot) * ws_o_slot_elems +
                            static_cast<int64_t>(row_start) * HEAD_DIM;
            auto alphaBrcbSlot = alphaBrcbAll[slot * MAX_ROWS_PER_AIV * 8];
            const bool do_scale = any_exp_slot[slot];

            // Chunk in <=32-row slices so oTmpI32 (bufA, 32KB) and oTmpF32 (bufB, 32KB) fit even at ROWS=64!
            for (uint32_t rh = 0; rh < ROWS; rh += 32) {
                uint32_t rc = (ROWS - rh < 32u) ? (ROWS - rh) : 32u;
                AscendC::DataCopy(oTmpI32, gWsO[oBase + static_cast<int64_t>(rh) * HEAD_DIM], rc * HEAD_DIM);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
                if (rh + 32 >= ROWS) {
                    AscendC::CrossCoreSetFlag<0x2, PIPE_MTE2>(FLAG_DONE_BASE + slot);
                }
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);

                AscendC::Cast(oTmpF32, oTmpI32, AscendC::RoundMode::CAST_NONE, rc * HEAD_DIM);
                AscendC::PipeBarrier<PIPE_V>();

                AscendC::Mul(oTmpF32[0], oTmpF32[0], vScaleUb[0], 64, static_cast<uint8_t>(rc), bcast256);
                AscendC::Mul(oTmpF32[64], oTmpF32[64], vScaleUb[64], 64, static_cast<uint8_t>(rc), bcast256);
                AscendC::Mul(oTmpF32[128], oTmpF32[128], vScaleUb[128], 64, static_cast<uint8_t>(rc), bcast256);
                AscendC::Mul(oTmpF32[192], oTmpF32[192], vScaleUb[192], 64, static_cast<uint8_t>(rc), bcast256);
                if (do_scale) {
                    uint32_t aOff = rh * HEAD_DIM;
                    uint32_t bOff = rh * 8;
                    AscendC::Mul(accO[aOff + 0], accO[aOff + 0], alphaBrcbSlot[bOff], 64, static_cast<uint8_t>(rc),
                                 AscendC::BinaryRepeatParams(1, 1, 0, 32, 32, 1));
                    AscendC::Mul(accO[aOff + 64], accO[aOff + 64], alphaBrcbSlot[bOff], 64, static_cast<uint8_t>(rc),
                                 AscendC::BinaryRepeatParams(1, 1, 0, 32, 32, 1));
                    AscendC::Mul(accO[aOff + 128], accO[aOff + 128], alphaBrcbSlot[bOff], 64, static_cast<uint8_t>(rc),
                                 AscendC::BinaryRepeatParams(1, 1, 0, 32, 32, 1));
                    AscendC::Mul(accO[aOff + 192], accO[aOff + 192], alphaBrcbSlot[bOff], 64, static_cast<uint8_t>(rc),
                                 AscendC::BinaryRepeatParams(1, 1, 0, 32, 32, 1));
                }
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(accO[rh * HEAD_DIM], accO[rh * HEAD_DIM], oTmpF32, rc * HEAD_DIM);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID2);
            }
        };

        // PROLOGUE: Softmax_0 (overlaps AIC QK_1!)
        run_softmax_tile(t_begin, 0);

        // STEADY-STATE 3-STAGE MODULO LOOP:
        // Softmax_{lt+1} (overlaps AIC PV_{lt}!) -> Accum_{lt} (overlaps AIC QK_{lt+2}!)
        for (int32_t lt = 0; lt < local_tiles; ++lt) {
            uint32_t slot = static_cast<uint32_t>(lt) & 1u;
            uint32_t nslot = slot ^ 1u;
            if (lt + 1 < local_tiles) {
                run_softmax_tile(t_begin + lt + 1, nslot);
            }
            run_accum_tile(slot);
        }

        if (sk == 1) {
            for (uint32_t r = 0; r < ROWS; ++r) {
                float denom = row_sum[r] * 127.0f;
                float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
                AscendC::Muls(accO[r * HEAD_DIM], accO[r * HEAD_DIM], inv, HEAD_DIM);
            }
            AscendC::PipeBarrier<PIPE_V>();

            // Chunked <=32-row gate + BF16 cast + store (fits bufA/bufB even at ROWS=64!)
            for (uint32_t rh = 0; rh < ROWS; rh += 32) {
                uint32_t rc = (ROWS - rh < 32u) ? (ROWS - rh) : 32u;
                if (p.has_gate) {
                    for (uint32_t r = 0; r < rc; ++r) {
                        uint32_t gr = row_start + rh + r;
                        int32_t g = static_cast<int32_t>(gr / Q_PER_KV);
                        int32_t h_in = static_cast<int32_t>(gr % Q_PER_KV);
                        if (g < p.G && tok_ids[g] >= 0) {
                            int64_t gOff = (static_cast<int64_t>(tok_ids[g]) * (KV_HEADS * Q_PER_KV) + (h_kv * Q_PER_KV + h_in)) * HEAD_DIM;
                            AscendC::DataCopy(gateBf16Ub[r * HEAD_DIM], gGateBf16[gOff], HEAD_DIM);
                        }
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID3);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID3);

                    AscendC::Cast(oTmpF32, gateBf16Ub, AscendC::RoundMode::CAST_NONE, rc * HEAD_DIM);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Muls(oTmpF32, oTmpF32, -1.0f, rc * HEAD_DIM);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Exp(oTmpF32, oTmpF32, rc * HEAD_DIM);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Adds(oTmpF32, oTmpF32, 1.0f, rc * HEAD_DIM);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Reciprocal(oTmpF32, oTmpF32, rc * HEAD_DIM);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Mul(accO[rh * HEAD_DIM], accO[rh * HEAD_DIM], oTmpF32, rc * HEAD_DIM);
                    AscendC::PipeBarrier<PIPE_V>();
                }
                AscendC::Cast(oOutBf16, accO[rh * HEAD_DIM], AscendC::RoundMode::CAST_RINT, rc * HEAD_DIM);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
                for (uint32_t r = 0; r < rc; ++r) {
                    uint32_t gr = row_start + rh + r;
                    int32_t g = static_cast<int32_t>(gr / Q_PER_KV);
                    int32_t h_in = static_cast<int32_t>(gr % Q_PER_KV);
                    if (g < p.G && tok_ids[g] >= 0) {
                        int64_t outOff = (static_cast<int64_t>(tok_ids[g]) * (KV_HEADS * Q_PER_KV) + (h_kv * Q_PER_KV + h_in)) * HEAD_DIM;
                        AscendC::DataCopy(gOutBf16[outOff], oOutBf16[r * HEAD_DIM], HEAD_DIM);
                    }
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID2);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID2);
            }
        } else {
            for (uint32_t r = 0; r < ROWS; ++r) {
                lseOutUb.SetValue(r * 2 + 0, row_max[r]);
                lseOutUb.SetValue(r * 2 + 1, row_sum[r]);
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID2);
            int32_t msk = (p.max_split_k >= sk) ? p.max_split_k : sk;
            int64_t partBase = ((static_cast<int64_t>(grp) * KV_HEADS + h_kv) * msk + sp) * M + row_start;
            AscendC::DataCopy(gPartO[partBase * HEAD_DIM], accO, ROWS * HEAD_DIM);
            AscendC::DataCopy(gPartLse[partBase * 2], lseOutUb, ROWS * 2);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID2);
        }
    }
#endif
}

// Fast 48-AIV Split-K LSE Combine + Optional Fused Sigmoid Gate Epilogue
extern "C" __global__ __aicore__ void qsa_v13_splitk_combine_kernel(
    GM_ADDR partial_o_gm,
    GM_ADDR partial_lse_gm,
    GM_ADDR group_token_ids_gm,
    GM_ADDR gate_bf16_gm,
    GM_ADDR output_bf16_gm,
    int32_t num_groups,
    int32_t G,
    int32_t M_pad,
    int32_t split_k,
    int32_t max_split_k,
    int32_t has_gate)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> accBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> expBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> outBf16Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> gateBf16Buf;

    pipe.InitBuffer(accBuf, HEAD_DIM * 4);
    pipe.InitBuffer(tmpBuf, HEAD_DIM * 4);
    pipe.InitBuffer(expBuf, 64);
    pipe.InitBuffer(outBf16Buf, HEAD_DIM * 2);
    pipe.InitBuffer(gateBf16Buf, HEAD_DIM * 2);

    auto accUb = accBuf.Get<float>();
    auto tmpUb = tmpBuf.Get<float>();
    auto expUb = expBuf.Get<float>();
    auto outBf16Ub = outBf16Buf.Get<bfloat16_t>();
    auto gateBf16Ub = gateBf16Buf.Get<bfloat16_t>();

    AscendC::GlobalTensor<float> gPartO, gPartLse;
    AscendC::GlobalTensor<int32_t> gGrpToks;
    AscendC::GlobalTensor<bfloat16_t> gGateBf16, gOutBf16;

    gPartO.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(partial_o_gm));
    gPartLse.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(partial_lse_gm));
    gGrpToks.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(group_token_ids_gm));
    if (has_gate) gGateBf16.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(gate_bf16_gm));
    gOutBf16.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output_bf16_gm));

    const uint32_t coreIdx = AscendC::GetBlockIdx();
    const uint32_t coreNum = AscendC::GetBlockNum();
    const int32_t total_rows = num_groups * static_cast<int32_t>(KV_HEADS) * G * static_cast<int32_t>(Q_PER_KV);
    const int32_t msk = (max_split_k >= split_k) ? max_split_k : split_k;

    for (int32_t item = static_cast<int32_t>(coreIdx); item < total_rows; item += static_cast<int32_t>(coreNum)) {
        int32_t h_in = item % static_cast<int32_t>(Q_PER_KV);
        int32_t rem = item / static_cast<int32_t>(Q_PER_KV);
        int32_t g = rem % G;
        rem /= G;
        int32_t h_kv = rem % static_cast<int32_t>(KV_HEADS);
        int32_t grp = rem / static_cast<int32_t>(KV_HEADS);

        int32_t tid = gGrpToks.GetValue(static_cast<int64_t>(grp) * G + g);
        if (tid < 0) continue;
        int32_t r = g * static_cast<int32_t>(Q_PER_KV) + h_in;

        float g_max = -1.0e30f;
        float sp_max[16];
        float sp_sum[16];
        for (int32_t sp = 0; sp < split_k; ++sp) {
            int64_t idx = ((static_cast<int64_t>(grp) * KV_HEADS + h_kv) * msk + sp) * M_pad + r;
            float m = gPartLse.GetValue(idx * 2 + 0);
            float s = gPartLse.GetValue(idx * 2 + 1);
            sp_max[sp] = m;
            sp_sum[sp] = s;
            if (s > 0.0f && m > g_max) g_max = m;
        }

        AscendC::Duplicate(accUb, 0.0f, HEAD_DIM);
        AscendC::PipeBarrier<PIPE_V>();
        float total_sum = 0.0f;
        if (g_max > -1.0e20f) {
            for (int32_t sp = 0; sp < split_k; ++sp) {
                expUb.SetValue(sp, (sp_sum[sp] > 0.0f) ? (sp_max[sp] - g_max) : -100.0f);
            }
            for (int32_t sp = split_k; sp < 16; ++sp) expUb.SetValue(sp, -100.0f);
            AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
            AscendC::Exp(expUb, expUb, 16);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

            for (int32_t sp = 0; sp < split_k; ++sp) {
                if (sp_sum[sp] <= 0.0f) continue;
                float w = expUb.GetValue(sp);
                total_sum += sp_sum[sp] * w;
                int64_t idx = ((static_cast<int64_t>(grp) * KV_HEADS + h_kv) * msk + sp) * M_pad + r;
                AscendC::DataCopy(tmpUb, gPartO[idx * HEAD_DIM], HEAD_DIM);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                AscendC::Axpy(accUb, tmpUb, w, HEAD_DIM);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            }
            float denom = total_sum * 127.0f;
            float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
            AscendC::Muls(accUb, accUb, inv, HEAD_DIM);
            AscendC::PipeBarrier<PIPE_V>();
        }

        int64_t outOff = (static_cast<int64_t>(tid) * (KV_HEADS * Q_PER_KV) + (h_kv * Q_PER_KV + h_in)) * HEAD_DIM;
        if (has_gate) {
            AscendC::DataCopy(gateBf16Ub, gGateBf16[outOff], HEAD_DIM);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
            AscendC::Cast(tmpUb, gateBf16Ub, AscendC::RoundMode::CAST_NONE, HEAD_DIM);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(tmpUb, tmpUb, -1.0f, HEAD_DIM);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Exp(tmpUb, tmpUb, HEAD_DIM);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Adds(tmpUb, tmpUb, 1.0f, HEAD_DIM);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Reciprocal(tmpUb, tmpUb, HEAD_DIM);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(accUb, accUb, tmpUb, HEAD_DIM);
            AscendC::PipeBarrier<PIPE_V>();
        }

        AscendC::Cast(outBf16Ub, accUb, AscendC::RoundMode::CAST_RINT, HEAD_DIM);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::DataCopy(gOutBf16[outOff], outBf16Ub, HEAD_DIM);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    }
#endif
}

void launch_qsa_v13_attn(
    uint32_t blockDim, void* stream,
    void* q_int8, void* q_scale, void* key_cache, void* value_cache,
    void* key_scales, void* v_scale, void* group_token_ids,
    void* union_meta, void* piece_info, void* tile_piece_range,
    void* union_blk_mask, void* union_blk_id, void* output_bf16,
    AttnParamsV13 p)
{
    uint32_t num_tasks = static_cast<uint32_t>(p.num_groups) * KV_HEADS * ((p.split_k > 1) ? static_cast<uint32_t>(p.split_k) : 1u);
    uint32_t launch_bdim = (num_tasks < blockDim) ? num_tasks : blockDim;
    if (launch_bdim == 0) return;
    qsa_v13_attn_kernel<<<launch_bdim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(q_int8),
        reinterpret_cast<uint8_t*>(q_scale),
        reinterpret_cast<uint8_t*>(key_cache),
        reinterpret_cast<uint8_t*>(value_cache),
        reinterpret_cast<uint8_t*>(key_scales),
        reinterpret_cast<uint8_t*>(v_scale),
        reinterpret_cast<uint8_t*>(group_token_ids),
        reinterpret_cast<uint8_t*>(union_meta),
        reinterpret_cast<uint8_t*>(piece_info),
        reinterpret_cast<uint8_t*>(tile_piece_range),
        reinterpret_cast<uint8_t*>(union_blk_mask),
        reinterpret_cast<uint8_t*>(union_blk_id),
        reinterpret_cast<uint8_t*>(output_bf16),
        p);
}

void launch_qsa_v13_splitk_combine(
    uint32_t blockDim, void* stream,
    void* partial_o, void* partial_lse, void* group_token_ids,
    void* gate_bf16, void* output_bf16,
    int32_t num_groups, int32_t G, int32_t M_pad, int32_t split_k, int32_t max_split_k, int32_t has_gate)
{
    if (num_groups <= 0) return;
    qsa_v13_splitk_combine_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(partial_o),
        reinterpret_cast<uint8_t*>(partial_lse),
        reinterpret_cast<uint8_t*>(group_token_ids),
        reinterpret_cast<uint8_t*>(gate_bf16),
        reinterpret_cast<uint8_t*>(output_bf16),
        num_groups, G, M_pad, split_k, max_split_k, has_gate);
}
