#include "kernel_operator.h"

#ifndef ENABLE_L1_DBUF
#define ENABLE_L1_DBUF 0
#endif

#ifndef ENABLE_FAST_MASK
#define ENABLE_FAST_MASK 0
#endif

namespace {
constexpr uint32_t TILE_TOKENS = 128;
constexpr uint32_t TILE_BLOCKS = 32;
constexpr uint32_t HEAD_DIM = 256;
constexpr uint32_t KV_HEADS = 2;
constexpr uint32_t Q_PER_KV = 8;
constexpr uint32_t MAX_M = 64;
constexpr uint32_t MAX_ROWS_PER_AIV = 32;
constexpr uint32_t MAX_G = 8;
constexpr uint32_t NUM_SLOTS = 2;

constexpr uint16_t FLAG_QK_BASE = 0;   // 0, 1: AIC -> AIV (ws_s ready)
constexpr uint16_t FLAG_P_BASE = 2;    // 2, 3: AIV -> AIC (ws_p ready)
constexpr uint16_t FLAG_PV_BASE = 4;   // 4, 5: AIC -> AIV (ws_o ready)
constexpr uint16_t FLAG_DONE_BASE = 6; // 6, 7: AIV -> AIC (ws_o read complete)
} // namespace

struct AttnParamsV2 {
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

#define LOAD_KV_TILE_BUF(dstL1, gSrc, pcsArr, pcntVar) \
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

extern "C" __global__ __aicore__ void qsa_c8_union_attn_v2_kernel(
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
    AttnParamsV2 p)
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
    AscendC::TBuf<AscendC::TPosition::CO1> l0CQkBuf;
    AscendC::TBuf<AscendC::TPosition::CO1> l0CPvBuf;

    pipe.InitBuffer(l1QBuf, MAX_M * HEAD_DIM);
    pipe.InitBuffer(l1PBuf, MAX_M * TILE_TOKENS);
#if ENABLE_L1_DBUF
    pipe.InitBuffer(l1KBuf, 2 * TILE_TOKENS * HEAD_DIM); // 64 KB (2 slots)
    pipe.InitBuffer(l1VBuf, 2 * TILE_TOKENS * HEAD_DIM); // 64 KB (2 slots)
#else
    pipe.InitBuffer(l1KBuf, TILE_TOKENS * HEAD_DIM);
    pipe.InitBuffer(l1VBuf, TILE_TOKENS * HEAD_DIM);
#endif
    pipe.InitBuffer(l0AQBuf, MAX_M * HEAD_DIM);
    pipe.InitBuffer(l0APBuf, MAX_M * TILE_TOKENS);
    pipe.InitBuffer(l0BKBuf, TILE_TOKENS * HEAD_DIM);
    pipe.InitBuffer(l0BVBuf, TILE_TOKENS * HEAD_DIM);
    pipe.InitBuffer(l0CQkBuf, MAX_M * TILE_TOKENS * 4);
    pipe.InitBuffer(l0CPvBuf, MAX_M * HEAD_DIM * 4);

    auto l1Q = l1QBuf.Get<int8_t>();
    auto l1P = l1PBuf.Get<int8_t>();
    auto l1KAll = l1KBuf.Get<int8_t>();
    auto l1VAll = l1VBuf.Get<int8_t>();
    auto l0AQ = l0AQBuf.Get<int8_t>();
    auto l0AP = l0APBuf.Get<int8_t>();
    auto l0BK = l0BKBuf.Get<int8_t>();
    auto l0BV = l0BVBuf.Get<int8_t>();
    auto l0CQk = l0CQkBuf.Get<int32_t>();
    auto l0CPv = l0CPvBuf.Get<int32_t>();

    AscendC::GlobalTensor<int8_t> gQInt8;
    AscendC::GlobalTensor<int8_t> gKCache;
    AscendC::GlobalTensor<int8_t> gVCache;
    AscendC::GlobalTensor<int64_t> gPieceInfo;
    AscendC::GlobalTensor<int32_t> gTileRange;
    AscendC::GlobalTensor<int32_t> gWsS;
    AscendC::GlobalTensor<int8_t> gWsP;
    AscendC::GlobalTensor<int32_t> gWsO;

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

    int64_t slot_pieces[2][TILE_BLOCKS];
    int32_t slot_pcnt[2] = {0, 0};

    for (int32_t task = static_cast<int32_t>(aicId); task < num_tasks; task += static_cast<int32_t>(aicNum)) {
        int32_t sp = task % sk;
        int32_t gh = task / sk;
        int32_t grp = gh / static_cast<int32_t>(KV_HEADS);
        int32_t h_kv = gh % static_cast<int32_t>(KV_HEADS);
        int32_t req_id = gUnionMeta.GetValue(static_cast<int64_t>(grp) * 16 + 0);
        int32_t U = gUnionMeta.GetValue(static_cast<int64_t>(grp) * 16 + 1);
        int32_t num_tiles = gUnionMeta.GetValue(static_cast<int64_t>(grp) * 16 + 4);
        if (req_id < 0 || U <= 0 || num_tiles <= 0) {
            continue;
        }
        int32_t t_begin = (sp * num_tiles) / sk;
        int32_t t_end = ((sp + 1) * num_tiles) / sk;
        int32_t local_tiles = t_end - t_begin;
        if (local_tiles <= 0) {
            continue;
        }

        // Load Q_int8 [M, 256] once -> L1 -> L0A resident
        {
            int64_t qOff = (static_cast<int64_t>(grp) * KV_HEADS + h_kv) * M * HEAD_DIM;
            AscendC::Nd2NzParams qNd2Nz;
            qNd2Nz.ndNum = 1;
            qNd2Nz.nValue = M;
            qNd2Nz.dValue = HEAD_DIM;
            qNd2Nz.srcNdMatrixStride = 0;
            qNd2Nz.srcDValue = HEAD_DIM;
            qNd2Nz.dstNzC0Stride = M;
            qNd2Nz.dstNzNStride = 1;
            qNd2Nz.dstNzMatrixStride = 0;
            AscendC::DataCopy(l1Q, gQInt8[qOff], qNd2Nz);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID5);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID5);

            AscendC::LoadData2DParams ldQ;
            ldQ.startIndex = 0;
            ldQ.repeatTimes = HEAD_DIM / 32;
            ldQ.srcStride = M / 16;
            ldQ.sid = 0;
            ldQ.dstGap = 0;
            ldQ.ifTranspose = false;
            ldQ.addrMode = 0;
            for (uint32_t mi = 0; mi < M / 16; ++mi) {
                AscendC::LoadData(l0AQ[mi * 16 * HEAD_DIM], l1Q[mi * 16 * 32], ldQ);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID5);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID5);
        }

#if ENABLE_L1_DBUF
        constexpr uint32_t KV_TILE_BYTES = TILE_TOKENS * HEAD_DIM; // 32768 B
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
        const auto ev_fixm_qk = pipe.AllocEventID<AscendC::HardEvent::FIX_M>();
        const auto ev_fixm_pv = pipe.AllocEventID<AscendC::HardEvent::FIX_M>();
        const auto ev_m2m1_p = pipe.AllocEventID<AscendC::HardEvent::MTE2_MTE1>();
        const auto ev_m1m2_p = pipe.AllocEventID<AscendC::HardEvent::MTE1_MTE2>();

        auto set_mte2_mte1_k = [&](uint32_t s) __aicore__ {
            if (s == 0) AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(ev_m2m1_k0);
            else AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(ev_m2m1_k1);
        };
        auto wait_mte2_mte1_k = [&](uint32_t s) __aicore__ {
            if (s == 0) AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(ev_m2m1_k0);
            else AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(ev_m2m1_k1);
        };
        auto set_mte1_mte2_k = [&](uint32_t s) __aicore__ {
            if (s == 0) AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(ev_m1m2_k0);
            else AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(ev_m1m2_k1);
        };
        auto wait_mte1_mte2_k = [&](uint32_t s) __aicore__ {
            if (s == 0) AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(ev_m1m2_k0);
            else AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(ev_m1m2_k1);
        };
        auto set_mte2_mte1_v = [&](uint32_t s) __aicore__ {
            if (s == 0) AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(ev_m2m1_v0);
            else AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(ev_m2m1_v1);
        };
        auto wait_mte2_mte1_v = [&](uint32_t s) __aicore__ {
            if (s == 0) AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(ev_m2m1_v0);
            else AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(ev_m2m1_v1);
        };
        auto set_mte1_mte2_v = [&](uint32_t s) __aicore__ {
            if (s == 0) AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(ev_m1m2_v0);
            else AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(ev_m1m2_v1);
        };
        auto wait_mte1_mte2_v = [&](uint32_t s) __aicore__ {
            if (s == 0) AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(ev_m1m2_v0);
            else AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(ev_m1m2_v1);
        };

        auto fetch_k_tile = [&](uint32_t s, int32_t t_id) __aicore__ {
            int64_t trOff = static_cast<int64_t>(grp) * p.max_tiles * 2 + static_cast<int64_t>(t_id) * 2;
            int32_t p_start = gTileRange.GetValue(trOff + 0);
            int32_t p_end = gTileRange.GetValue(trOff + 1);
            int32_t cnt = p_end - p_start;
            if (cnt > static_cast<int32_t>(TILE_BLOCKS)) cnt = static_cast<int32_t>(TILE_BLOCKS);
            slot_pcnt[s] = cnt;
            int64_t piBase = static_cast<int64_t>(grp) * p.max_pieces + p_start;
            for (int32_t k = 0; k < cnt; ++k) slot_pieces[s][k] = gPieceInfo.GetValue(piBase + k);
            auto l1KSlot = l1KAll[s * KV_TILE_BYTES];
            LOAD_KV_TILE_BUF(l1KSlot, gKCache, slot_pieces[s], cnt);
            set_mte2_mte1_k(s);
        };

        fetch_k_tile(0, t_begin);

        bool k_mte1_done[2] = {false, false};
        bool v_mte1_done[2] = {false, false};
        bool qk_m_done = false;
        bool pv_m_done = false;
        bool qk_fix_done = false;
        bool pv_fix_done = false;

        for (int32_t lt = 0; lt < local_tiles; ++lt) {
            int32_t t = t_begin + lt;
            uint32_t slot = static_cast<uint32_t>(lt) & 1u;
            uint32_t nslot = slot ^ 1u;
            if (lt >= static_cast<int32_t>(NUM_SLOTS)) {
                AscendC::CrossCoreWaitFlag(FLAG_DONE_BASE + slot);
            }

            wait_mte2_mte1_k(slot);
            if (qk_m_done) {
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(ev_mm1_qk);
                qk_m_done = false;
            }
            {
                auto l1KSlot = l1KAll[slot * KV_TILE_BYTES];
                AscendC::LoadData2DParams ldK;
                ldK.startIndex = 0;
                ldK.repeatTimes = 64;
                ldK.srcStride = 1;
                ldK.sid = 0;
                ldK.dstGap = 0;
                ldK.ifTranspose = false;
                ldK.addrMode = 0;
                AscendC::LoadData(l0BK, l1KSlot, ldK);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID1);
            set_mte1_mte2_k(slot);
            k_mte1_done[slot] = true;

            if (v_mte1_done[slot]) {
                wait_mte1_mte2_v(slot);
                v_mte1_done[slot] = false;
            }
            {
                auto l1VSlot = l1VAll[slot * KV_TILE_BYTES];
                LOAD_KV_TILE_BUF(l1VSlot, gVCache, slot_pieces[slot], slot_pcnt[slot]);
                set_mte2_mte1_v(slot);
            }

            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID1);
            if (qk_fix_done) {
                AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(ev_fixm_qk);
                qk_fix_done = false;
            }
            {
                AscendC::MmadParams mmQk;
                mmQk.m = M;
                mmQk.n = TILE_TOKENS;
                mmQk.k = HEAD_DIM;
                mmQk.cmatrixInitVal = true;
                AscendC::Mmad(l0CQk, l0AQ, l0BK, mmQk);
                if ((M / 16U) * (TILE_TOKENS / 16U) < 10U) {
                    AscendC::PipeBarrier<PIPE_M>();
                }
            }
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(ev_mm1_qk);
            qk_m_done = true;
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
            {
                AscendC::FixpipeParamsV220 fpQk;
                fpQk.mSize = M;
                fpQk.nSize = TILE_TOKENS;
                fpQk.srcStride = M;
                fpQk.dstStride = TILE_TOKENS;
                fpQk.quantPre = QuantMode_t::NoQuant;
                fpQk.reluEn = false;
                fpQk.unitFlag = 0;
                AscendC::Fixpipe<int32_t, int32_t, AscendC::CFG_ROW_MAJOR>(
                    gWsS[ws_s_core_base + static_cast<int64_t>(slot) * ws_s_slot_elems], l0CQk, fpQk);
            }
            AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(FLAG_QK_BASE + slot);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(ev_fixm_qk);
            qk_fix_done = true;

            wait_mte2_mte1_v(slot);
            if (pv_m_done) {
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(ev_mm1_pv);
                pv_m_done = false;
            }
            {
                auto l1VSlot = l1VAll[slot * KV_TILE_BYTES];
                AscendC::LoadData2dTransposeParams ldV;
                ldV.startIndex = 0;
                ldV.repeatTimes = HEAD_DIM / 32;
                ldV.srcStride = TILE_TOKENS / 32;
                ldV.dstGap = 1;
                ldV.dstFracGap = 0;
                for (uint32_t ki = 0; ki < TILE_TOKENS / 32; ++ki) {
                    AscendC::LoadDataWithTranspose(l0BV[ki * 32 * HEAD_DIM], l1VSlot[ki * 32 * 32], ldV);
                }
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID2);
            set_mte1_mte2_v(slot);
            v_mte1_done[slot] = true;

            if (lt + 1 < local_tiles) {
                if (k_mte1_done[nslot]) {
                    wait_mte1_mte2_k(nslot);
                    k_mte1_done[nslot] = false;
                }
                fetch_k_tile(nslot, t + 1);
            }

            AscendC::CrossCoreWaitFlag(FLAG_P_BASE + slot);
            {
                AscendC::Nd2NzParams pNd2Nz;
                pNd2Nz.ndNum = 1;
                pNd2Nz.nValue = M;
                pNd2Nz.dValue = TILE_TOKENS;
                pNd2Nz.srcNdMatrixStride = 0;
                pNd2Nz.srcDValue = TILE_TOKENS;
                pNd2Nz.dstNzC0Stride = M;
                pNd2Nz.dstNzNStride = 1;
                pNd2Nz.dstNzMatrixStride = 0;
                AscendC::DataCopy(
                    l1P, gWsP[ws_p_core_base + static_cast<int64_t>(slot) * ws_p_slot_elems], pNd2Nz);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(ev_m2m1_p);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(ev_m2m1_p);

                AscendC::LoadData2DParams ldP;
                ldP.startIndex = 0;
                ldP.repeatTimes = TILE_TOKENS / 32;
                ldP.srcStride = M / 16;
                ldP.sid = 0;
                ldP.dstGap = 0;
                ldP.ifTranspose = false;
                ldP.addrMode = 0;
                for (uint32_t mi = 0; mi < M / 16; ++mi) {
                    AscendC::LoadData(l0AP[mi * 16 * TILE_TOKENS], l1P[mi * 16 * 32], ldP);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(ev_m1m2_p);
                AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(ev_m1m2_p);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID3);
            if (pv_fix_done) {
                AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(ev_fixm_pv);
                pv_fix_done = false;
            }
            {
                AscendC::MmadParams mmPv;
                mmPv.m = M;
                mmPv.n = HEAD_DIM;
                mmPv.k = TILE_TOKENS;
                mmPv.cmatrixInitVal = true;
                AscendC::Mmad(l0CPv, l0AP, l0BV, mmPv);
                if ((M / 16U) * (HEAD_DIM / 16U) < 10U) {
                    AscendC::PipeBarrier<PIPE_M>();
                }
            }
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(ev_mm1_pv);
            pv_m_done = true;
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EVENT_ID1);
            {
                AscendC::FixpipeParamsV220 fpPv;
                fpPv.mSize = M;
                fpPv.nSize = HEAD_DIM;
                fpPv.srcStride = M;
                fpPv.dstStride = HEAD_DIM;
                fpPv.quantPre = QuantMode_t::NoQuant;
                fpPv.reluEn = false;
                fpPv.unitFlag = 0;
                AscendC::Fixpipe<int32_t, int32_t, AscendC::CFG_ROW_MAJOR>(
                    gWsO[ws_o_core_base + static_cast<int64_t>(slot) * ws_o_slot_elems], l0CPv, fpPv);
            }
            AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(FLAG_PV_BASE + slot);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(ev_fixm_pv);
            pv_fix_done = true;
        }

        if (qk_m_done) AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(ev_mm1_qk);
        if (pv_m_done) AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(ev_mm1_pv);
        if (qk_fix_done) AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(ev_fixm_qk);
        if (pv_fix_done) AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(ev_fixm_pv);
        for (uint32_t s = 0; s < 2; ++s) {
            if (k_mte1_done[s]) wait_mte1_mte2_k(s);
            if (v_mte1_done[s]) wait_mte1_mte2_v(s);
        }
        pipe.ReleaseEventID<AscendC::HardEvent::MTE2_MTE1>(ev_m2m1_k0);
        pipe.ReleaseEventID<AscendC::HardEvent::MTE2_MTE1>(ev_m2m1_k1);
        pipe.ReleaseEventID<AscendC::HardEvent::MTE1_MTE2>(ev_m1m2_k0);
        pipe.ReleaseEventID<AscendC::HardEvent::MTE1_MTE2>(ev_m1m2_k1);
        pipe.ReleaseEventID<AscendC::HardEvent::MTE2_MTE1>(ev_m2m1_v0);
        pipe.ReleaseEventID<AscendC::HardEvent::MTE2_MTE1>(ev_m2m1_v1);
        pipe.ReleaseEventID<AscendC::HardEvent::MTE1_MTE2>(ev_m1m2_v0);
        pipe.ReleaseEventID<AscendC::HardEvent::MTE1_MTE2>(ev_m1m2_v1);
        pipe.ReleaseEventID<AscendC::HardEvent::M_MTE1>(ev_mm1_qk);
        pipe.ReleaseEventID<AscendC::HardEvent::M_MTE1>(ev_mm1_pv);
        pipe.ReleaseEventID<AscendC::HardEvent::FIX_M>(ev_fixm_qk);
        pipe.ReleaseEventID<AscendC::HardEvent::FIX_M>(ev_fixm_pv);
        pipe.ReleaseEventID<AscendC::HardEvent::MTE2_MTE1>(ev_m2m1_p);
        pipe.ReleaseEventID<AscendC::HardEvent::MTE1_MTE2>(ev_m1m2_p);
#else
        for (int32_t lt = 0; lt < local_tiles; ++lt) {
            int32_t t = t_begin + lt;
            uint32_t slot = static_cast<uint32_t>(lt) & 1u;
            if (lt >= static_cast<int32_t>(NUM_SLOTS)) {
                AscendC::CrossCoreWaitFlag(FLAG_DONE_BASE + slot);
            }

            int64_t trOff = static_cast<int64_t>(grp) * p.max_tiles * 2 + static_cast<int64_t>(t) * 2;
            int32_t p_start = gTileRange.GetValue(trOff + 0);
            int32_t p_end = gTileRange.GetValue(trOff + 1);
            int32_t cur_pcnt = p_end - p_start;
            if (cur_pcnt > static_cast<int32_t>(TILE_BLOCKS)) cur_pcnt = static_cast<int32_t>(TILE_BLOCKS);
            int64_t piBase = static_cast<int64_t>(grp) * p.max_pieces + p_start;
            for (int32_t k = 0; k < cur_pcnt; ++k) slot_pieces[0][k] = gPieceInfo.GetValue(piBase + k);

            LOAD_KV_TILE_BUF(l1KAll, gKCache, slot_pieces[0], cur_pcnt);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID1);
            {
                AscendC::LoadData2DParams ldK;
                ldK.startIndex = 0;
                ldK.repeatTimes = 64;
                ldK.srcStride = 1;
                ldK.sid = 0;
                ldK.dstGap = 0;
                ldK.ifTranspose = false;
                ldK.addrMode = 0;
                AscendC::LoadData(l0BK, l1KAll, ldK);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID1);

            {
                AscendC::MmadParams mmQk;
                mmQk.m = M;
                mmQk.n = TILE_TOKENS;
                mmQk.k = HEAD_DIM;
                mmQk.cmatrixInitVal = true;
                AscendC::Mmad(l0CQk, l0AQ, l0BK, mmQk);
                if ((M / 16U) * (TILE_TOKENS / 16U) < 10U) {
                    AscendC::PipeBarrier<PIPE_M>();
                }
            }
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);

            {
                AscendC::FixpipeParamsV220 fpQk;
                fpQk.mSize = M;
                fpQk.nSize = TILE_TOKENS;
                fpQk.srcStride = M;
                fpQk.dstStride = TILE_TOKENS;
                fpQk.quantPre = QuantMode_t::NoQuant;
                fpQk.reluEn = false;
                fpQk.unitFlag = 0;
                AscendC::Fixpipe<int32_t, int32_t, AscendC::CFG_ROW_MAJOR>(
                    gWsS[ws_s_core_base + static_cast<int64_t>(slot) * ws_s_slot_elems], l0CQk, fpQk);
            }
            AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(FLAG_QK_BASE + slot);

            LOAD_KV_TILE_BUF(l1VAll, gVCache, slot_pieces[0], cur_pcnt);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID2);
            {
                AscendC::LoadData2dTransposeParams ldV;
                ldV.startIndex = 0;
                ldV.repeatTimes = HEAD_DIM / 32;
                ldV.srcStride = TILE_TOKENS / 32;
                ldV.dstGap = 1;
                ldV.dstFracGap = 0;
                for (uint32_t ki = 0; ki < TILE_TOKENS / 32; ++ki) {
                    AscendC::LoadDataWithTranspose(l0BV[ki * 32 * HEAD_DIM], l1VAll[ki * 32 * 32], ldV);
                }
            }

            AscendC::CrossCoreWaitFlag(FLAG_P_BASE + slot);

            {
                AscendC::Nd2NzParams pNd2Nz;
                pNd2Nz.ndNum = 1;
                pNd2Nz.nValue = M;
                pNd2Nz.dValue = TILE_TOKENS;
                pNd2Nz.srcNdMatrixStride = 0;
                pNd2Nz.srcDValue = TILE_TOKENS;
                pNd2Nz.dstNzC0Stride = M;
                pNd2Nz.dstNzNStride = 1;
                pNd2Nz.dstNzMatrixStride = 0;
                AscendC::DataCopy(
                    l1P, gWsP[ws_p_core_base + static_cast<int64_t>(slot) * ws_p_slot_elems], pNd2Nz);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID3);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID3);

                AscendC::LoadData2DParams ldP;
                ldP.startIndex = 0;
                ldP.repeatTimes = TILE_TOKENS / 32;
                ldP.srcStride = M / 16;
                ldP.sid = 0;
                ldP.dstGap = 0;
                ldP.ifTranspose = false;
                ldP.addrMode = 0;
                for (uint32_t mi = 0; mi < M / 16; ++mi) {
                    AscendC::LoadData(l0AP[mi * 16 * TILE_TOKENS], l1P[mi * 16 * 32], ldP);
                }
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID2);

            {
                AscendC::MmadParams mmPv;
                mmPv.m = M;
                mmPv.n = HEAD_DIM;
                mmPv.k = TILE_TOKENS;
                mmPv.cmatrixInitVal = true;
                AscendC::Mmad(l0CPv, l0AP, l0BV, mmPv);
                if ((M / 16U) * (HEAD_DIM / 16U) < 10U) {
                    AscendC::PipeBarrier<PIPE_M>();
                }
            }
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EVENT_ID1);

            {
                AscendC::FixpipeParamsV220 fpPv;
                fpPv.mSize = M;
                fpPv.nSize = HEAD_DIM;
                fpPv.srcStride = M;
                fpPv.dstStride = HEAD_DIM;
                fpPv.quantPre = QuantMode_t::NoQuant;
                fpPv.reluEn = false;
                fpPv.unitFlag = 0;
                AscendC::Fixpipe<int32_t, int32_t, AscendC::CFG_ROW_MAJOR>(
                    gWsO[ws_o_core_base + static_cast<int64_t>(slot) * ws_o_slot_elems], l0CPv, fpPv);
            }
            AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(FLAG_PV_BASE + slot);

            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
        }
#endif

        int32_t drain_start = (local_tiles >= static_cast<int32_t>(NUM_SLOTS)) ? (local_tiles - static_cast<int32_t>(NUM_SLOTS)) : 0;
        for (int32_t dt = drain_start; dt < local_tiles; ++dt) {
            AscendC::CrossCoreWaitFlag(FLAG_DONE_BASE + (static_cast<uint32_t>(dt) & 1u));
        }
    }
#endif

#ifdef __DAV_C220_VEC__
    AscendC::TPipe pipe;
    const uint32_t ROWS = M / 2;

    AscendC::TBuf<AscendC::TPosition::VECCALC> accOBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> oTmpBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> sBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> pF32Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> pF16Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> pI8Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> vScaleBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> kScaleBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ksScratchBuf; // 1 KB for shadow k_scale gather
    AscendC::TBuf<AscendC::TPosition::VECCALC> bmaskBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bidBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> maskU8Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> maskF16Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> maskF32Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> maskBiasBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> redHalfBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> statsBuf;

    pipe.InitBuffer(accOBuf, MAX_ROWS_PER_AIV * HEAD_DIM * 4);    // 32 KB
    pipe.InitBuffer(oTmpBuf, MAX_ROWS_PER_AIV * HEAD_DIM * 4);    // 32 KB (also gateF32 in epilogue)
    pipe.InitBuffer(sBuf, MAX_ROWS_PER_AIV * TILE_TOKENS * 4);    // 16 KB (also gateBf16 in epilogue!)
    pipe.InitBuffer(pF32Buf, MAX_ROWS_PER_AIV * TILE_TOKENS * 4); // 16 KB
    pipe.InitBuffer(pF16Buf, MAX_ROWS_PER_AIV * TILE_TOKENS * 2); // 8 KB
    pipe.InitBuffer(pI8Buf, MAX_ROWS_PER_AIV * TILE_TOKENS);      // 4 KB
    pipe.InitBuffer(vScaleBuf, HEAD_DIM * 4);                     // 1 KB
    pipe.InitBuffer(kScaleBuf, TILE_TOKENS * 4);                  // 512 B
    pipe.InitBuffer(ksScratchBuf, 256 * 4);                       // 1 KB
    pipe.InitBuffer(bmaskBuf, 32);                                // 32 B
    pipe.InitBuffer(bidBuf, TILE_BLOCKS * 4);                     // 128 B
    pipe.InitBuffer(maskU8Buf, MAX_G * TILE_TOKENS);              // 1 KB
    pipe.InitBuffer(maskF16Buf, MAX_G * TILE_TOKENS * 2);         // 2 KB
    pipe.InitBuffer(maskF32Buf, MAX_G * TILE_TOKENS * 4);         // 4 KB
    pipe.InitBuffer(maskBiasBuf, MAX_G * TILE_TOKENS * 4);        // 4 KB
    pipe.InitBuffer(redHalfBuf, MAX_ROWS_PER_AIV * 64 * 4);       // 8 KB
    pipe.InitBuffer(statsBuf, 4096);                              // 4 KB (stats + brcb vectors!)

    auto accO = accOBuf.Get<float>();
    auto oTmpI32 = oTmpBuf.Get<int32_t>();
    auto oTmpF32 = oTmpBuf.Get<float>();
    auto oOutBf16 = oTmpBuf.Get<bfloat16_t>();
    auto sI32 = sBuf.Get<int32_t>();
    auto sF32 = sBuf.Get<float>();
    auto gateBf16Ub = sBuf.Get<bfloat16_t>(); // zero-extra-UB alias used ONLY after tile loop!
    auto pF32 = pF32Buf.Get<float>();
    auto pF16 = pF16Buf.Get<half>();
    auto pI8 = pI8Buf.Get<int8_t>();
    auto vScaleUb = vScaleBuf.Get<float>();
    auto kScaleUb = kScaleBuf.Get<float>();
    auto kScaleU64 = kScaleBuf.Get<uint64_t>();
    auto ksScratchUb = ksScratchBuf.Get<float>();
    auto ksScratchU64 = ksScratchBuf.Get<uint64_t>();
    auto bmaskUb = bmaskBuf.Get<uint8_t>();
    auto bidUb = bidBuf.Get<int32_t>();
    auto maskU8Ub = maskU8Buf.Get<uint8_t>();
    auto maskU32Ub = maskU8Buf.Get<uint32_t>();
    auto maskF16Ub = maskF16Buf.Get<half>();
    auto maskF32Ub = maskF32Buf.Get<float>();
    auto maskBiasUb = maskBiasBuf.Get<float>();
    auto redHalfUb = redHalfBuf.Get<float>();
    auto statsUb = statsBuf.Get<float>();
    auto tMaxUb = statsUb[0];           // [0..31]
    auto alphaUb = statsUb[32];         // [32..63]
    auto tSumUb = statsUb[64];          // [64..95]
    auto negMaxUb = statsUb[96];        // [96..127]
    auto lseOutUb = statsUb[128];       // [128..191]
    auto qScaleRowUb = statsUb[192];    // [192..223]
    auto qScaleBrcb = statsUb[256];     // [256..511] (32x8)
    auto negMaxBrcb = statsUb[512];     // [512..767] (32x8)
    auto alphaBrcb = statsUb[768];      // [768..1023] (32x8)

    AscendC::GlobalTensor<float> gQScale;
    AscendC::GlobalTensor<float> gKeyScales;
    AscendC::GlobalTensor<float> gVScale;
    AscendC::GlobalTensor<int32_t> gGrpToks;
    AscendC::GlobalTensor<int64_t> gPieceInfo;
    AscendC::GlobalTensor<int32_t> gTileRange;
    AscendC::GlobalTensor<uint8_t> gUnionBlkMask;
    AscendC::GlobalTensor<int32_t> gUnionBlkId;
    AscendC::GlobalTensor<int32_t> gWsS;
    AscendC::GlobalTensor<int8_t> gWsP;
    AscendC::GlobalTensor<int32_t> gWsO;
    AscendC::GlobalTensor<bfloat16_t> gOutBf16;
    AscendC::GlobalTensor<bfloat16_t> gGateBf16;
    AscendC::GlobalTensor<float> gPartO;
    AscendC::GlobalTensor<float> gPartLse;

    gQScale.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(q_scale_gm));
    gKeyScales.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(key_scales_gm));
    gVScale.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(v_scale_gm));
    gGrpToks.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(group_token_ids_gm));
    gPieceInfo.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(piece_info_gm));
    gTileRange.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tile_piece_range_gm));
    gUnionBlkMask.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(union_blk_mask_gm));
    gUnionBlkId.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(union_blk_id_gm));
    gWsS.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(ws_s_gm));
    gWsP.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(ws_p_gm));
    gWsO.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(ws_o_gm));
    gOutBf16.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output_bf16_gm));
    if (p.has_gate) {
        gGateBf16.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p.gate_bf16_addr));
    }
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

    AscendC::BinaryRepeatParams bcast128;
    bcast128.dstBlkStride = 1;
    bcast128.src0BlkStride = 1;
    bcast128.src1BlkStride = 1;
    bcast128.dstRepStride = 16;
    bcast128.src0RepStride = 16;
    bcast128.src1RepStride = 0;

    AscendC::BinaryRepeatParams fold128to64;
    fold128to64.dstBlkStride = 1;
    fold128to64.src0BlkStride = 1;
    fold128to64.src1BlkStride = 1;
    fold128to64.dstRepStride = 8;
    fold128to64.src0RepStride = 16;
    fold128to64.src1RepStride = 16;

    AscendC::BinaryRepeatParams bcast256;
    bcast256.dstBlkStride = 1;
    bcast256.src0BlkStride = 1;
    bcast256.src1BlkStride = 1;
    bcast256.dstRepStride = 32;
    bcast256.src0RepStride = 32;
    bcast256.src1RepStride = 0;

    float row_max[MAX_ROWS_PER_AIV];
    float row_sum[MAX_ROWS_PER_AIV];
    float row_alpha[MAX_ROWS_PER_AIV];
    float row_qscale[MAX_ROWS_PER_AIV];
    float row_new_max[MAX_ROWS_PER_AIV];
    uint8_t row_active[MAX_ROWS_PER_AIV];
    int32_t tok_ids[MAX_G];
    int32_t tok_lim[MAX_G];
    int64_t aiv_pieces[TILE_BLOCKS];
    int32_t aiv_soff[TILE_BLOCKS];

    for (int32_t task = static_cast<int32_t>(aicId); task < num_tasks; task += static_cast<int32_t>(aicNum)) {
        int32_t sp = task % sk;
        int32_t gh = task / sk;
        int32_t grp = gh / static_cast<int32_t>(KV_HEADS);
        int32_t h_kv = gh % static_cast<int32_t>(KV_HEADS);
        int32_t req_id = gUnionMeta.GetValue(static_cast<int64_t>(grp) * 16 + 0);
        int32_t U = gUnionMeta.GetValue(static_cast<int64_t>(grp) * 16 + 1);
        int32_t num_tiles = gUnionMeta.GetValue(static_cast<int64_t>(grp) * 16 + 4);

        for (int32_t g = 0; g < p.G; ++g) {
            tok_ids[g] = gGrpToks.GetValue(static_cast<int64_t>(grp) * p.G + g);
            tok_lim[g] = gUnionMeta.GetValue(static_cast<int64_t>(grp) * 16 + 8 + g);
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
            float qs = gQScale.GetValue(qsBase + r);
            row_qscale[r] = qs;
            qScaleRowUb.SetValue(r, qs);
            row_max[r] = -1.0e30f;
            row_sum[r] = 0.0f;
            row_alpha[r] = 1.0f;
        }
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::Brcb(qScaleBrcb, qScaleRowUb, static_cast<uint8_t>(ROWS / 8), AscendC::BrcbRepeatParams(1, 8));
        AscendC::Duplicate(accO, 0.0f, ROWS * HEAD_DIM);
        AscendC::PipeBarrier<PIPE_V>();

        for (int32_t lt = 0; lt < local_tiles; ++lt) {
            int32_t t = t_begin + lt;
            uint32_t slot = static_cast<uint32_t>(lt) & 1u;

            // SHADOW AIV k_scale GATHER: 100% hidden while AIC loads 32KB K + Mmad + Fixpipe!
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

#if ENABLE_FAST_MASK
            // Fast path: check max block id in this tile (tiles are sorted ascending by block id!)
            int32_t last_valid_b = -1;
            for (int32_t u = static_cast<int32_t>(TILE_BLOCKS) - 1; u >= 0; --u) {
                int32_t b = bidUb.GetValue(u);
                if (b >= 0) { last_valid_b = b; break; }
            }
            for (int32_t gi = 0; gi < g_cnt; ++gi) {
                int32_t g = g_start + gi;
                uint8_t bit = static_cast<uint8_t>(1u << g);
                int32_t lim = tok_lim[g];
                int32_t lim_blk = (lim >= 0) ? (lim >> 2) : -1;
                uint32_t u32Base = static_cast<uint32_t>(gi) * TILE_BLOCKS;
                if (lim < 0 || last_valid_b < 0) {
                    for (uint32_t u = 0; u < TILE_BLOCKS; ++u) maskU32Ub.SetValue(u32Base + u, 0u);
                } else if (last_valid_b < lim_blk) {
                    // 98%+ of tiles: ALL blocks strictly < lim_blk! Zero bidUb reads or causal branches!
                    for (uint32_t u = 0; u < TILE_BLOCKS; ++u) {
                        uint8_t m = bmaskUb.GetValue(u);
                        maskU32Ub.SetValue(u32Base + u, (m & bit) ? 0x01010101u : 0u);
                    }
                } else {
                    for (uint32_t u = 0; u < TILE_BLOCKS; ++u) {
                        uint8_t m = bmaskUb.GetValue(u);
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
#else
            for (int32_t gi = 0; gi < g_cnt; ++gi) {
                int32_t g = g_start + gi;
                uint8_t bit = static_cast<uint8_t>(1u << g);
                int32_t lim = tok_lim[g];
                int32_t lim_blk = (lim >= 0) ? (lim >> 2) : -1;
                uint32_t u32Base = static_cast<uint32_t>(gi) * TILE_BLOCKS;
                for (uint32_t u = 0; u < TILE_BLOCKS; ++u) {
                    uint8_t m = bmaskUb.GetValue(u);
                    if ((m & bit) == 0 || lim < 0) {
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
#endif
            // Ensure S writes to kScaleUb & maskU32Ub are visible to PIPE_V, and ksScratch/bmask/bid freed for next MTE2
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

            AscendC::Cast(sF32, sI32, AscendC::RoundMode::CAST_NONE, ROWS * TILE_TOKENS);
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::Mul(sF32[0], sF32[0], kScaleUb[0], 64, static_cast<uint8_t>(ROWS), bcast128);
            AscendC::Mul(sF32[64], sF32[64], kScaleUb[64], 64, static_cast<uint8_t>(ROWS), bcast128);
            AscendC::PipeBarrier<PIPE_V>();

            // 2-instruction vectorized sF32 *= row_qscale (eliminates 32-iter Muls loop!)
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
                    row_active[r] = 0;
                    row_alpha[r] = 1.0f;
                    alphaUb.SetValue(r, 0.0f);
                    negMaxUb.SetValue(r, -1.0e30f);
                    continue;
                }
                float t_max = tMaxUb.GetValue(r);
                if (t_max <= -1.0e20f) {
                    row_active[r] = 0;
                    row_alpha[r] = 1.0f;
                    alphaUb.SetValue(r, 0.0f);
                    negMaxUb.SetValue(r, -1.0e30f);
                } else {
                    row_active[r] = 1;
                    float prev_max = row_max[r];
                    float new_max = (prev_max > t_max) ? prev_max : t_max;
                    row_new_max[r] = new_max;
                    row_max[r] = new_max;
                    alphaUb.SetValue(r, (prev_max > -1.0e20f) ? (prev_max - new_max) : -100.0f);
                    negMaxUb.SetValue(r, -new_max);
                    any_exp = true;
                }
            }

            AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
            if (any_exp) {
                AscendC::Exp(alphaUb, alphaUb, ROWS);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
                AscendC::PipeBarrier<PIPE_V>();
            }
            AscendC::Brcb(negMaxBrcb, negMaxUb, static_cast<uint8_t>(ROWS / 8), AscendC::BrcbRepeatParams(1, 8));
            if (any_exp) {
                AscendC::Brcb(alphaBrcb, alphaUb, static_cast<uint8_t>(ROWS / 8), AscendC::BrcbRepeatParams(1, 8));
            }
            AscendC::PipeBarrier<PIPE_V>();
            // 2-instruction vectorized pF32 = sF32 - row_new_max!
            AscendC::Add(pF32[0], sF32[0], negMaxBrcb, 64, static_cast<uint8_t>(ROWS),
                         AscendC::BinaryRepeatParams(1, 1, 0, 16, 16, 1));
            AscendC::Add(pF32[64], sF32[64], negMaxBrcb, 64, static_cast<uint8_t>(ROWS),
                         AscendC::BinaryRepeatParams(1, 1, 0, 16, 16, 1));
            AscendC::PipeBarrier<PIPE_V>();
            if (any_exp) {
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
                for (uint32_t r = 0; r < ROWS; ++r) {
                    if (row_active[r]) {
                        row_alpha[r] = alphaUb.GetValue(r);
                    }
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

            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
            for (uint32_t r = 0; r < ROWS; ++r) {
                if (row_active[r]) {
                    row_sum[r] = row_sum[r] * row_alpha[r] + tSumUb.GetValue(r);
                }
            }

            AscendC::CrossCoreWaitFlag(FLAG_PV_BASE + slot);
            int64_t oOff = ws_o_core_base + static_cast<int64_t>(slot) * ws_o_slot_elems +
                           static_cast<int64_t>(row_start) * HEAD_DIM;
            AscendC::DataCopy(oTmpI32, gWsO[oOff], ROWS * HEAD_DIM);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
            AscendC::CrossCoreSetFlag<0x2, PIPE_MTE2>(FLAG_DONE_BASE + slot);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);

            AscendC::Cast(oTmpF32, oTmpI32, AscendC::RoundMode::CAST_NONE, ROWS * HEAD_DIM);
            AscendC::PipeBarrier<PIPE_V>();

            AscendC::Mul(oTmpF32[0], oTmpF32[0], vScaleUb[0], 64, static_cast<uint8_t>(ROWS), bcast256);
            AscendC::Mul(oTmpF32[64], oTmpF32[64], vScaleUb[64], 64, static_cast<uint8_t>(ROWS), bcast256);
            AscendC::Mul(oTmpF32[128], oTmpF32[128], vScaleUb[128], 64, static_cast<uint8_t>(ROWS), bcast256);
            AscendC::Mul(oTmpF32[192], oTmpF32[192], vScaleUb[192], 64, static_cast<uint8_t>(ROWS), bcast256);
            // 4-instruction vectorized accO *= alpha (eliminates 32-iter Muls loop!)
            if (any_exp) {
                AscendC::Mul(accO[0], accO[0], alphaBrcb, 64, static_cast<uint8_t>(ROWS),
                             AscendC::BinaryRepeatParams(1, 1, 0, 32, 32, 1));
                AscendC::Mul(accO[64], accO[64], alphaBrcb, 64, static_cast<uint8_t>(ROWS),
                             AscendC::BinaryRepeatParams(1, 1, 0, 32, 32, 1));
                AscendC::Mul(accO[128], accO[128], alphaBrcb, 64, static_cast<uint8_t>(ROWS),
                             AscendC::BinaryRepeatParams(1, 1, 0, 32, 32, 1));
                AscendC::Mul(accO[192], accO[192], alphaBrcb, 64, static_cast<uint8_t>(ROWS),
                             AscendC::BinaryRepeatParams(1, 1, 0, 32, 32, 1));
            }
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(accO, accO, oTmpF32, ROWS * HEAD_DIM);
            AscendC::PipeBarrier<PIPE_V>();
        }

        if (sk == 1) {
            for (uint32_t r = 0; r < ROWS; ++r) {
                float denom = row_sum[r] * 127.0f;
                float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
                AscendC::Muls(accO[r * HEAD_DIM], accO[r * HEAD_DIM], inv, HEAD_DIM);
            }
            AscendC::PipeBarrier<PIPE_V>();

            // Zero-extra-UB Fused Epilogue: Select + Sigmoid(gate) * o using hardware vrec!
            if (p.has_gate) {
                // Load gate rows into dead sBuf (gateBf16Ub, <=16KB)
                for (uint32_t r = 0; r < ROWS; ++r) {
                    uint32_t gr = row_start + r;
                    int32_t g = static_cast<int32_t>(gr / Q_PER_KV);
                    int32_t h_in = static_cast<int32_t>(gr % Q_PER_KV);
                    if (g < p.G && tok_ids[g] >= 0) {
                        int64_t gOff = (static_cast<int64_t>(tok_ids[g]) * (KV_HEADS * Q_PER_KV) + (h_kv * Q_PER_KV + h_in)) * HEAD_DIM;
                        AscendC::DataCopy(gateBf16Ub[r * HEAD_DIM], gGateBf16[gOff], HEAD_DIM);
                    }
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

            for (uint32_t r = 0; r < ROWS; ++r) {
                uint32_t gr = row_start + r;
                int32_t g = static_cast<int32_t>(gr / Q_PER_KV);
                int32_t h_in = static_cast<int32_t>(gr % Q_PER_KV);
                if (g < p.G && tok_ids[g] >= 0) {
                    int64_t outOff = (static_cast<int64_t>(tok_ids[g]) * (KV_HEADS * Q_PER_KV) + (h_kv * Q_PER_KV + h_in)) * HEAD_DIM;
                    AscendC::DataCopy(gOutBf16[outOff], oOutBf16[r * HEAD_DIM], HEAD_DIM);
                }
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID2);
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
extern "C" __global__ __aicore__ void qsa_c8_splitk_combine_v2_kernel(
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

    AscendC::GlobalTensor<float> gPartO;
    AscendC::GlobalTensor<float> gPartLse;
    AscendC::GlobalTensor<int32_t> gGrpToks;
    AscendC::GlobalTensor<bfloat16_t> gGateBf16;
    AscendC::GlobalTensor<bfloat16_t> gOutBf16;

    gPartO.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(partial_o_gm));
    gPartLse.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(partial_lse_gm));
    gGrpToks.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(group_token_ids_gm));
    if (has_gate) {
        gGateBf16.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(gate_bf16_gm));
    }
    gOutBf16.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output_bf16_gm));

    const uint32_t coreIdx = AscendC::GetBlockIdx();
    const uint32_t coreNum = AscendC::GetBlockNum();
    const int32_t total_rows = num_groups * static_cast<int32_t>(KV_HEADS) * G * static_cast<int32_t>(Q_PER_KV);

    for (int32_t idx = static_cast<int32_t>(coreIdx); idx < total_rows; idx += static_cast<int32_t>(coreNum)) {
        int32_t row_in_kv = idx % (G * static_cast<int32_t>(Q_PER_KV));
        int32_t gh = idx / (G * static_cast<int32_t>(Q_PER_KV));
        int32_t grp = gh / static_cast<int32_t>(KV_HEADS);
        int32_t h_kv = gh % static_cast<int32_t>(KV_HEADS);
        int32_t g = row_in_kv / static_cast<int32_t>(Q_PER_KV);
        int32_t h_in = row_in_kv % static_cast<int32_t>(Q_PER_KV);

        int32_t tid = gGrpToks.GetValue(static_cast<int64_t>(grp) * G + g);
        if (tid < 0) continue;

        float ms[8];
        float ss[8];
        float max_m = -1.0e30f;
        int32_t msk = (max_split_k >= split_k) ? max_split_k : split_k;
        for (int32_t s = 0; s < split_k; ++s) {
            int64_t lseIdx = (((static_cast<int64_t>(grp) * KV_HEADS + h_kv) * msk + s) * M_pad + row_in_kv) * 2;
            ms[s] = gPartLse.GetValue(lseIdx + 0);
            ss[s] = gPartLse.GetValue(lseIdx + 1);
            if (ss[s] > 0.0f && ms[s] > max_m) max_m = ms[s];
        }

        int64_t outOff = (static_cast<int64_t>(tid) * (KV_HEADS * Q_PER_KV) + (h_kv * Q_PER_KV + h_in)) * HEAD_DIM;

        if (max_m <= -1.0e20f) {
            AscendC::Duplicate(outBf16Ub, static_cast<bfloat16_t>(0.0f), HEAD_DIM);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::DataCopy(gOutBf16[outOff], outBf16Ub, HEAD_DIM);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            continue;
        }

        for (int32_t s = 0; s < split_k; ++s) {
            expUb.SetValue(s, (ss[s] > 0.0f) ? (ms[s] - max_m) : -100.0f);
        }
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::Exp(expUb, expUb, 8);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

        AscendC::Duplicate(accUb, 0.0f, HEAD_DIM);
        AscendC::PipeBarrier<PIPE_V>();
        float total_sum = 0.0f;
        for (int32_t s = 0; s < split_k; ++s) {
            if (ss[s] <= 0.0f) continue;
            float w = expUb.GetValue(s);
            total_sum += w * ss[s];
            int64_t oOff = (((static_cast<int64_t>(grp) * KV_HEADS + h_kv) * msk + s) * M_pad + row_in_kv) * HEAD_DIM;
            AscendC::DataCopy(tmpUb, gPartO[oOff], HEAD_DIM);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::Axpy(accUb, tmpUb, w, HEAD_DIM);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        }

        float denom = total_sum * 127.0f;
        float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
        AscendC::Muls(accUb, accUb, inv, HEAD_DIM);
        AscendC::PipeBarrier<PIPE_V>();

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

extern "C" int rtGetC2cCtrlAddr(uint64_t* addr, uint32_t* len);

void launch_qsa_c8_union_attn_v2(
    uint32_t blockDim, void* stream,
    void* q_int8, void* q_scale, void* key_cache, void* value_cache, void* key_scales, void* v_scale,
    void* group_token_ids, void* union_meta, void* piece_info, void* tile_piece_range,
    void* union_blk_mask, void* union_blk_id,
    void* ws_s, void* ws_p, void* ws_o, void* output_bf16,
    void* partial_o, void* partial_lse, void* gate_bf16,
    AttnParamsV2 p)
{
    p.ws_s_addr = reinterpret_cast<uint64_t>(ws_s);
    p.ws_p_addr = reinterpret_cast<uint64_t>(ws_p);
    p.ws_o_addr = reinterpret_cast<uint64_t>(ws_o);
    p.partial_o_addr = reinterpret_cast<uint64_t>(partial_o);
    p.partial_lse_addr = reinterpret_cast<uint64_t>(partial_lse);
    p.gate_bf16_addr = reinterpret_cast<uint64_t>(gate_bf16);
    uint64_t ffts_addr = 0;
    uint32_t ffts_len = 0;
    rtGetC2cCtrlAddr(&ffts_addr, &ffts_len);
    p.ffts_addr = ffts_addr;

    qsa_c8_union_attn_v2_kernel<<<blockDim, nullptr, stream>>>(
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

    if (p.split_k > 1) {
        uint32_t combine_bdim = 48;
        qsa_c8_splitk_combine_v2_kernel<<<combine_bdim, nullptr, stream>>>(
            reinterpret_cast<uint8_t*>(partial_o),
            reinterpret_cast<uint8_t*>(partial_lse),
            reinterpret_cast<uint8_t*>(group_token_ids),
            reinterpret_cast<uint8_t*>(gate_bf16),
            reinterpret_cast<uint8_t*>(output_bf16),
            p.num_groups, p.G, p.M_pad, p.split_k, p.max_split_k, p.has_gate);
    }
}
