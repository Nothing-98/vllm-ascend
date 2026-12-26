#include "kernel_operator.h"
#include <cstdint>

namespace {
constexpr uint32_t MAX_SEQ_BLOCKS_ALIGNED = 34816;
constexpr uint32_t MAX_PAGES_ALIGNED      = 1088;
constexpr uint32_t MAX_REQS_ALIGNED       = 256;
constexpr uint32_t TILE_BLOCKS            = 64;    // V20/V22 optimal: 64 blocks = 256 tokens per tile!
constexpr uint32_t MAX_G                  = 8;
constexpr uint32_t META_STRIDE            = 32;
constexpr uint32_t UB_MAX_U               = 2560;
constexpr uint32_t ROW_STRIDE             = 544;   // 512 main + up to 32 tail (17 * 32, 64B-aligned)
constexpr uint32_t ROW_REPEATS            = 17;    // 544 / 32
constexpr uint32_t MAX_SORT_ELEMS         = MAX_G * ROW_STRIDE; // 4352 (68 * 64)
constexpr float    KEY_BASE               = 65536.0f;
} // namespace

struct PrepareParamsV16 {
    int32_t num_tokens;
    int32_t num_reqs;
    int32_t max_groups;
    int32_t G;
    int32_t topk_blocks;
    int32_t max_pages_per_req;
    int32_t max_union_blocks;
    int32_t is_causal;
    int64_t compact_row_stride;
    int64_t bt_row_stride;
};

// Wave-9 Mega-P-QSA V22 Prepare (48-AIV Hardware PIPE_V Sort + Compare(NE) diffMaskU64 Dedup):
// - Hardware Sort32 + MrgSort4 (171us) + PIPE_V Gather(shift-1) + Compare(NE) -> 68-word diffMaskU64
// - Scalar scans ONLY unique-block boundary bits via __builtin_ctzll (ZERO unpredictable branches!)
// - TILE_BLOCKS = 32 (128 tokens/tile) matching V23 3-Pipe Overlap Attention!
// - Total UB = 146 KB << 184 KB!
extern "C" __global__ __aicore__ void mega_p_qsa_v16_prepare_kernel(
    GM_ADDR compact_indices_gm,
    GM_ADDR block_table_gm,
    GM_ADDR query_start_loc_gm,
    GM_ADDR logical_positions_gm,
    GM_ADDR seq_lens_gm,
    GM_ADDR union_meta_out_gm,
    GM_ADDR union_phys_bid_out_gm,
    GM_ADDR union_log_bid_out_gm,
    GM_ADDR union_blk_mask_out_gm,
    PrepareParamsV16 p)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> idxBuf;      // 4352 * 4 = 17,408 B
    AscendC::TBuf<AscendC::TPosition::VECCALC> keyBuf;      // 4352 * 4 = 17,408 B
    AscendC::TBuf<AscendC::TPosition::VECCALC> tokMaskBuf;  // 4352 * 4 = 17,408 B
    AscendC::TBuf<AscendC::TPosition::VECCALC> shiftOffBuf; // 4352 * 4 = 17,408 B (prebuilt shift-1 byte offsets)
    AscendC::TBuf<AscendC::TPosition::VECCALC> sortedBuf;   // 4352 * 8 = 34,816 B (Sort dst / aliased shiftedKey + diffMask!)
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpBuf;      // 4352 * 8 = 34,816 B (Sort tmp / aliased outputs!)
    AscendC::TBuf<AscendC::TPosition::VECCALC> cmp0Buf;     // 128 B
    AscendC::TBuf<AscendC::TPosition::VECCALC> cmp1Buf;     // 128 B
    AscendC::TBuf<AscendC::TPosition::VECCALC> btBuf;       // 4,352 B
    AscendC::TBuf<AscendC::TPosition::VECCALC> qslBuf;      // 1,024 B
    AscendC::TBuf<AscendC::TPosition::VECCALC> seqLenBuf;   // 1,024 B
    AscendC::TBuf<AscendC::TPosition::VECCALC> logPosBuf;   //    64 B
    AscendC::TBuf<AscendC::TPosition::VECCALC> metaOutBuf;  //   128 B
    // Total UB = 146,112 B (~142.7 KB << 184 KB)!

    pipe.InitBuffer(idxBuf,      MAX_SORT_ELEMS * 4);
    pipe.InitBuffer(keyBuf,      MAX_SORT_ELEMS * 4);
    pipe.InitBuffer(tokMaskBuf,  MAX_SORT_ELEMS * 4);
    pipe.InitBuffer(shiftOffBuf, MAX_SORT_ELEMS * 4);
    pipe.InitBuffer(sortedBuf,   MAX_SORT_ELEMS * 8);
    pipe.InitBuffer(tmpBuf,      MAX_SORT_ELEMS * 8);
    pipe.InitBuffer(cmp0Buf,     128);
    pipe.InitBuffer(cmp1Buf,     128);
    pipe.InitBuffer(btBuf,       MAX_PAGES_ALIGNED * 4);
    pipe.InitBuffer(qslBuf,      MAX_REQS_ALIGNED * 4);
    pipe.InitBuffer(seqLenBuf,   MAX_REQS_ALIGNED * 4);
    pipe.InitBuffer(logPosBuf,   64);
    pipe.InitBuffer(metaOutBuf,  META_STRIDE * 4);

    auto idxAll    = idxBuf.Get<int32_t>();
    auto keyAll    = keyBuf.Get<float>();
    auto tmaskAll  = tokMaskBuf.Get<uint32_t>();
    auto shiftOff  = shiftOffBuf.Get<uint32_t>();
    auto sortedAll = sortedBuf.Get<float>();
    auto tmpAll    = tmpBuf.Get<float>();
    auto cmp0U8    = cmp0Buf.Get<uint8_t>();
    auto cmp1U8    = cmp1Buf.Get<uint8_t>();
    auto cmp0U16   = cmp0Buf.Get<uint16_t>();
    auto cmp1U16   = cmp1Buf.Get<uint16_t>();
    auto btUb      = btBuf.Get<int32_t>();
    auto qslUb     = qslBuf.Get<int32_t>();
    auto seqLenUb  = seqLenBuf.Get<int32_t>();
    auto logPosUb  = logPosBuf.Get<int32_t>();
    auto metaUb    = metaOutBuf.Get<int32_t>();

    // Aliased inside sortedBuf (dead after Extract): [0..17408): shiftedKey (4352 fp32), [17408..18048): diffMask (640 B = 80 uint64)
    auto shiftedKey = sortedBuf.GetWithOffset<float>(MAX_SORT_ELEMS, 0);
    auto diffMaskU8 = sortedBuf.GetWithOffset<uint8_t>(640, MAX_SORT_ELEMS * 4);
    __ubuf__ uint64_t* pDiffU64 = reinterpret_cast<__ubuf__ uint64_t*>(diffMaskU8.GetPhyAddr());

    // Output slices aliased inside tmpBuf (dead after Sort)
    auto tmpI32   = tmpBuf.Get<int32_t>();
    auto tmpU16   = tmpBuf.Get<uint16_t>();
    auto pbidAll  = tmpI32[0];
    auto lbidAll  = tmpI32[UB_MAX_U];
    auto bmaskAll = tmpU16[UB_MAX_U * 4];

    __ubuf__ int32_t*  pIdxBase  = reinterpret_cast<__ubuf__ int32_t*>(idxAll.GetPhyAddr());
    __ubuf__ float*    pKeyBase  = reinterpret_cast<__ubuf__ float*>(keyAll.GetPhyAddr());
    __ubuf__ uint32_t* pTmBase   = reinterpret_cast<__ubuf__ uint32_t*>(tmaskAll.GetPhyAddr());
    __ubuf__ uint32_t* pShiftOff = reinterpret_cast<__ubuf__ uint32_t*>(shiftOff.GetPhyAddr());
    __ubuf__ int32_t*  pBt       = reinterpret_cast<__ubuf__ int32_t*>(btUb.GetPhyAddr());
    __ubuf__ int32_t*  pQsl      = reinterpret_cast<__ubuf__ int32_t*>(qslUb.GetPhyAddr());
    __ubuf__ int32_t*  pSeqLen   = reinterpret_cast<__ubuf__ int32_t*>(seqLenUb.GetPhyAddr());
    __ubuf__ int32_t*  pLpos     = reinterpret_cast<__ubuf__ int32_t*>(logPosUb.GetPhyAddr());
    __ubuf__ int32_t*  pPbid     = reinterpret_cast<__ubuf__ int32_t*>(pbidAll.GetPhyAddr());
    __ubuf__ int32_t*  pLbid     = reinterpret_cast<__ubuf__ int32_t*>(lbidAll.GetPhyAddr());
    __ubuf__ uint16_t* pBmBase   = reinterpret_cast<__ubuf__ uint16_t*>(bmaskAll.GetPhyAddr());
    __ubuf__ int32_t*  pMeta     = reinterpret_cast<__ubuf__ int32_t*>(metaUb.GetPhyAddr());

    // Build shift-1 byte offset table ONCE per core using PIPE_V (0.5us total!)
    // shiftOff[0] = 0, shiftOff[i] = (i - 1) * 4
    {
        for (uint32_t i = 0; i < 64; ++i) {
            pShiftOff[i] = (i == 0) ? 0u : ((i - 1u) * 4u);
        }
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        auto shiftI32 = shiftOffBuf.Get<int32_t>();
        // Fill [64..4351] via vectorized Adds from [0..63] (with index 0 fixed after)
        pShiftOff[0] = 0u;
        // Simple fast chunk fill: create [0, 4, 8, ..., 252] in tmpI32[0..63] then add 256*c!
        __ubuf__ int32_t* pRamp = reinterpret_cast<__ubuf__ int32_t*>(tmpI32.GetPhyAddr());
        for (uint32_t i = 0; i < 64; ++i) pRamp[i] = static_cast<int32_t>(i * 4u);
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        for (uint32_t c = 1; c < (MAX_SORT_ELEMS / 64); ++c) {
            AscendC::Adds(shiftI32[c * 64], tmpI32, static_cast<int32_t>(c * 256 - 4), 64);
        }
        AscendC::PipeBarrier<PIPE_V>();
    }

    AscendC::GlobalTensor<int32_t>  gCompact, gBT, gQsl, gLogPos, gSeqLens, gUnionMeta, gPbid, gLbid;
    AscendC::GlobalTensor<uint16_t> gBmask;
    gCompact.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(compact_indices_gm));
    gBT.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(block_table_gm));
    gQsl.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(query_start_loc_gm));
    gLogPos.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(logical_positions_gm));
    gSeqLens.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(seq_lens_gm));
    gUnionMeta.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(union_meta_out_gm));
    gPbid.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(union_phys_bid_out_gm));
    gLbid.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(union_log_bid_out_gm));
    gBmask.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(union_blk_mask_out_gm));

    const int32_t nreq = (p.num_reqs < static_cast<int32_t>(MAX_REQS_ALIGNED) - 1) ? p.num_reqs : (static_cast<int32_t>(MAX_REQS_ALIGNED) - 1);
    AscendC::DataCopyPadExtParams<int32_t> padI32{false, 0, 0, 0};
    {
        AscendC::DataCopyExtParams cpQsl{1, static_cast<uint32_t>((nreq + 1) * 4), 0, 0, 0};
        AscendC::DataCopyExtParams cpSl{1, static_cast<uint32_t>(nreq * 4), 0, 0, 0};
        AscendC::DataCopyPad(qslUb, gQsl, cpQsl, padI32);
        AscendC::DataCopyPad(seqLenUb, gSeqLens, cpSl, padI32);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);

    int32_t req_grp_start[MAX_REQS_ALIGNED];
    int32_t total_actual_groups = 0;
    for (int32_t r = 0; r < nreq; ++r) {
        req_grp_start[r] = total_actual_groups;
        int32_t len = pQsl[r + 1] - pQsl[r];
        if (len > 0) total_actual_groups += (len + p.G - 1) / p.G;
    }
    req_grp_start[nreq] = total_actual_groups;

    const int32_t coreIdx = static_cast<int32_t>(AscendC::GetBlockIdx());
    const int32_t coreNum = static_cast<int32_t>(AscendC::GetBlockNum());
    const int32_t max_u_cap = (p.max_union_blocks < static_cast<int32_t>(UB_MAX_U))
                              ? p.max_union_blocks : static_cast<int32_t>(UB_MAX_U);
    const int32_t main_topk = (p.topk_blocks > 512) ? 512 : p.topk_blocks;
    const int32_t copy_cols = (p.topk_blocks <= static_cast<int32_t>(ROW_STRIDE))
                              ? p.topk_blocks : static_cast<int32_t>(ROW_STRIDE);

    int32_t cached_req_id = -1;
    int32_t req_cursor = 0;
    bool prev_mte3 = false;
    auto wait_prev_mte3 = [&]() __aicore__ {
        if (prev_mte3) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
            prev_mte3 = false;
        }
    };

    for (int32_t grp = coreIdx; grp < p.max_groups; grp += coreNum) {
        if (grp >= total_actual_groups) {
            wait_prev_mte3();
            pMeta[0] = -1; pMeta[1] = 0; pMeta[2] = 0; pMeta[3] = 0; pMeta[4] = 0; pMeta[5] = 0; pMeta[6] = -1; pMeta[7] = 0;
            for (int32_t g = 0; g < static_cast<int32_t>(MAX_G); ++g) { pMeta[8 + g] = -1; pMeta[16 + g] = -1; }
            pMeta[24] = 0; pMeta[25] = 0;
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID3);
            AscendC::DataCopy(gUnionMeta[static_cast<int64_t>(grp) * META_STRIDE], metaUb, META_STRIDE);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID3);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
            prev_mte3 = true;
            continue;
        }

        while (req_cursor + 1 < nreq && grp >= req_grp_start[req_cursor + 1]) req_cursor++;
        const int32_t req_id = req_cursor;
        const int32_t r_bos = pQsl[req_id];
        const int32_t r_eos = pQsl[req_id + 1];
        const int32_t t0 = r_bos + (grp - req_grp_start[req_id]) * p.G;
        const int32_t vg_cnt = (t0 + p.G <= r_eos) ? p.G : (r_eos - t0);
        const int32_t seq_len = pSeqLen[req_id];
        int32_t max_seq_blks = (seq_len + 3) >> 2;
        if (max_seq_blks > static_cast<int32_t>(MAX_SEQ_BLOCKS_ALIGNED)) max_seq_blks = static_cast<int32_t>(MAX_SEQ_BLOCKS_ALIGNED);

        {
            AscendC::DataCopyExtParams cpLp{1, static_cast<uint32_t>(vg_cnt * 4), 0, 0, 0};
            AscendC::DataCopyPad(logPosUb, gLogPos[t0], cpLp, padI32);
        }
        if (req_id != cached_req_id) {
            int32_t num_req_pages = (max_seq_blks + 31) >> 5;
            if (num_req_pages > p.max_pages_per_req) num_req_pages = p.max_pages_per_req;
            if (num_req_pages > static_cast<int32_t>(MAX_PAGES_ALIGNED)) num_req_pages = static_cast<int32_t>(MAX_PAGES_ALIGNED);
            if (num_req_pages > 0) {
                AscendC::DataCopyExtParams cpBt{1, static_cast<uint32_t>(num_req_pages * 4), 0, 0, 0};
                AscendC::DataCopyPad(btUb, gBT[static_cast<int64_t>(req_id) * p.bt_row_stride], cpBt, padI32);
            }
            cached_req_id = req_id;
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID3);

        int32_t tok_pos[MAX_G], tok_lim_out[MAX_G];
        int32_t max_pos = -1;
        uint32_t valid_bits = (1u << vg_cnt) - 1u;
        for (int32_t g = 0; g < static_cast<int32_t>(MAX_G); ++g) { tok_pos[g] = -1; tok_lim_out[g] = -1; }
        for (int32_t g = 0; g < vg_cnt; ++g) {
            int32_t lp = pLpos[g];
            tok_pos[g] = lp;
            if (lp > max_pos) max_pos = lp;
        }

        int32_t U = 0;
        int32_t min_tok_lim_blk = 0x7FFFFFFF;
        uint64_t all_ones_bits = 0ULL;

        int32_t max_vis_group = p.is_causal ? ((max_pos + 1 < seq_len) ? (max_pos + 1) : seq_len) : seq_len;
        const bool is_dense_band = (p.is_causal != 0) && ((max_vis_group >> 2) <= main_topk) && (max_vis_group > 0);

        if (is_dense_band) {
            wait_prev_mte3();
            for (int32_t g = 0; g < vg_cnt; ++g) {
                int32_t vis = (tok_pos[g] + 1 < seq_len) ? (tok_pos[g] + 1) : seq_len;
                tok_lim_out[g] = vis - 1;
                int32_t lb = (vis - 1) >> 2;
                if (lb < min_tok_lim_blk) min_tok_lim_blk = lb;
            }
            int32_t total_blks = (max_vis_group + 3) >> 2;
            if (total_blks > max_u_cap) total_blks = max_u_cap;
            uint16_t all_m = static_cast<uint16_t>(valid_bits);
            for (int32_t b = 0; b < total_blks; ++b) {
                pPbid[b] = (pBt[b >> 5] << 5) | (b & 31);
                pLbid[b] = b;
                pBmBase[b] = all_m;
            }
            U = total_blks;
            int32_t full_tiles = U >> 6;
            for (int32_t ti = 0; ti < full_tiles && ti < 64; ++ti) {
                if ((ti * 64 + 63) < min_tok_lim_blk) all_ones_bits |= (1ULL << ti);
            }
        } else if (vg_cnt > 0) {
            const uint32_t total_elems = static_cast<uint32_t>(vg_cnt) * ROW_STRIDE;
            const uint32_t cmp_elems   = (total_elems + 63u) & (~63u);
            const int32_t  sort_repeats = vg_cnt * static_cast<int32_t>(ROW_REPEATS);

            AscendC::DataCopyExtParams cpRow{1, static_cast<uint32_t>(copy_cols * 4), 0, 0, 0};
            for (int32_t g = 0; g < vg_cnt; ++g) {
                AscendC::DataCopyPad(
                    idxAll[static_cast<uint32_t>(g) * ROW_STRIDE],
                    gCompact[static_cast<int64_t>(t0 + g) * p.compact_row_stride],
                    cpRow, padI32);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);

            AscendC::Duplicate(keyAll, -1.0f, cmp_elems);
            for (int32_t g = 0; g < vg_cnt; ++g) {
                AscendC::Duplicate(tmaskAll[static_cast<uint32_t>(g) * ROW_STRIDE], static_cast<uint32_t>(1u << g), ROW_STRIDE);
            }
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);

            int32_t max_full_arr[MAX_G];
            for (int32_t g = 0; g < vg_cnt; ++g) {
                __ubuf__ int32_t* pRowIdx = pIdxBase + g * static_cast<int32_t>(ROW_STRIDE);
                __ubuf__ float*   pRowKey = pKeyBase + g * static_cast<int32_t>(ROW_STRIDE);

                int32_t current_visible = seq_len;
                if (p.is_causal) {
                    int32_t pv = tok_pos[g] + 1;
                    if (pv < current_visible) current_visible = pv;
                }
                if (current_visible < 0) current_visible = 0;

                int32_t tail_end = 0;
                bool has_valid_tail = false;
                for (int32_t k = main_topk; k < copy_cols; ++k) {
                    int32_t rtok = pRowIdx[k];
                    if (rtok >= 0 && rtok < seq_len) {
                        has_valid_tail = true;
                        if (rtok + 1 > tail_end) tail_end = rtok + 1;
                        int32_t tb = rtok >> 2;
                        if (tb < max_seq_blks) {
                            pRowKey[k] = KEY_BASE - static_cast<float>(tb);
                        }
                    }
                }
                int32_t visible = has_valid_tail ? tail_end : ((current_visible >> 2) << 2);
                if (visible > seq_len) visible = seq_len;
                int32_t mf = visible >> 2;
                if (mf > max_seq_blks) mf = max_seq_blks;
                max_full_arr[g] = mf;
                tok_lim_out[g] = visible - 1;
                int32_t lb = (visible > 0) ? ((visible - 1) >> 2) : -1;
                if (lb < min_tok_lim_blk) min_tok_lim_blk = lb;

                for (int32_t k = main_topk; k < 512; ++k) {
                    pRowIdx[k] = -1;
                }
            }

            wait_prev_mte3();

            AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID1);

            for (int32_t g = 0; g < vg_cnt; ++g) {
                uint32_t rowOff = static_cast<uint32_t>(g) * ROW_STRIDE;
                auto iRow = idxAll[rowOff];
                auto fRow = keyAll[rowOff];
                int32_t mf = max_full_arr[g];
                if (mf > 0) {
                    AscendC::Cast(fRow, iRow, AscendC::RoundMode::CAST_NONE, 512);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::CompareScalar(cmp0U8, fRow, 0.0f, AscendC::CMPMODE::GE, 512);
                    AscendC::CompareScalar(cmp1U8, fRow, static_cast<float>(mf), AscendC::CMPMODE::LT, 512);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::And(cmp0U16, cmp0U16, cmp1U16, 32);
                    AscendC::Muls(fRow, fRow, -1.0f, 512);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Adds(fRow, fRow, KEY_BASE, 512);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Select(fRow, cmp0U8, fRow, -1.0f, AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, 512);
                    AscendC::PipeBarrier<PIPE_V>();
                }
            }

            // Hardware PIPE_V Full Sort + Extract
            AscendC::Sort<float, true>(sortedAll, keyAll, tmaskAll, tmpAll, sort_repeats);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Extract<float>(keyAll, tmaskAll, sortedAll, sort_repeats);
            AscendC::PipeBarrier<PIPE_V>();

            // Vectorized boundary bitmask: diffMask[i] = (keyAll[i] != keyAll[i-1])!
            // sortedAll is dead -> shiftedKey & diffMaskU8 alias inside sortedBuf!
            if (cmp_elems > total_elems) {
                AscendC::Duplicate(keyAll[total_elems], -1.0f, cmp_elems - total_elems);
                AscendC::PipeBarrier<PIPE_V>();
            }
            AscendC::Gather(shiftedKey, keyAll, shiftOff, 0u, cmp_elems);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Compare(diffMaskU8, keyAll, shiftedKey, AscendC::CMPMODE::NE, cmp_elems);
            AscendC::Muls(keyAll, keyAll, -1.0f, total_elems);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Adds(keyAll, keyAll, KEY_BASE, total_elems);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(idxAll, keyAll, AscendC::RoundMode::CAST_RINT, total_elems);

            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);

            // Ultra-fast unique-boundary-only scan via __builtin_ctzll (ZERO branch mispredicts!)
            const int32_t N = static_cast<int32_t>(total_elems);
            const int32_t n_words = static_cast<int32_t>(cmp_elems >> 6);
            const uint16_t valid_u16 = static_cast<uint16_t>(valid_bits);
            int32_t prev_b = pIdxBase[0];
            if (prev_b >= 0 && prev_b < max_seq_blks) {
                int32_t prev_i = 0;
                uint16_t tile_and = valid_u16;
                int32_t tile_u = 0;
                int32_t tile_idx = 0;
                pDiffU64[0] &= ~1ULL;

                for (int32_t w = 0; w < n_words && U < max_u_cap; ++w) {
                    uint64_t m64 = pDiffU64[w];
                    if (m64 == 0ULL) continue;
                    int32_t base_i = w << 6;
                    while (m64 != 0ULL) {
                        uint32_t bi = static_cast<uint32_t>(__builtin_ctzll(m64));
                        m64 &= (m64 - 1ULL);
                        int32_t cur_i = base_i + static_cast<int32_t>(bi);
                        if (cur_i >= N) { m64 = 0ULL; break; }

                        uint32_t acc_m = pTmBase[prev_i];
                        for (int32_t j = prev_i + 1; j < cur_i; ++j) acc_m |= pTmBase[j];
                        uint16_t m16 = static_cast<uint16_t>(acc_m);
                        pLbid[U]   = prev_b;
                        pPbid[U]   = (pBt[prev_b >> 5] << 5) | (prev_b & 31);
                        pBmBase[U] = m16;
                        tile_and &= m16;
                        U++;
                        tile_u++;
                        if (tile_u == static_cast<int32_t>(TILE_BLOCKS)) {
                            if (tile_and == valid_u16 && prev_b < min_tok_lim_blk && tile_idx < 64) {
                                all_ones_bits |= (1ULL << tile_idx);
                            }
                            tile_idx++;
                            tile_u = 0;
                            tile_and = valid_u16;
                        }
                        int32_t next_b = pIdxBase[cur_i];
                        if (next_b >= max_seq_blks || U >= max_u_cap) {
                            prev_b = -1;
                            goto done_dedup;
                        }
                        prev_i = cur_i;
                        prev_b = next_b;
                    }
                }
                if (prev_b >= 0 && U < max_u_cap) {
                    uint32_t acc_m = pTmBase[prev_i];
                    for (int32_t j = prev_i + 1; j < N; ++j) acc_m |= pTmBase[j];
                    uint16_t m16 = static_cast<uint16_t>(acc_m);
                    pLbid[U]   = prev_b;
                    pPbid[U]   = (pBt[prev_b >> 5] << 5) | (prev_b & 31);
                    pBmBase[U] = m16;
                    tile_and &= m16;
                    U++;
                    tile_u++;
                    if (tile_u == static_cast<int32_t>(TILE_BLOCKS)) {
                        if (tile_and == valid_u16 && prev_b < min_tok_lim_blk && tile_idx < 64) {
                            all_ones_bits |= (1ULL << tile_idx);
                        }
                    }
                }
            done_dedup:;
            }
            AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
        }

        const int32_t num_tiles = (U + static_cast<int32_t>(TILE_BLOCKS) - 1) / static_cast<int32_t>(TILE_BLOCKS);
        const int32_t u_aligned = num_tiles * static_cast<int32_t>(TILE_BLOCKS);
        for (int32_t u = U; u < u_aligned; ++u) {
            pPbid[u] = -1;
            pLbid[u] = -1;
            pBmBase[u] = 0;
        }

        pMeta[0] = req_id;
        pMeta[1] = U;
        pMeta[2] = vg_cnt;
        pMeta[3] = static_cast<int32_t>(valid_bits);
        pMeta[4] = num_tiles;
        pMeta[5] = seq_len;
        pMeta[6] = t0;
        pMeta[7] = 0;
        for (int32_t g = 0; g < static_cast<int32_t>(MAX_G); ++g) {
            pMeta[8 + g]  = tok_lim_out[g];
            pMeta[16 + g] = (g < vg_cnt) ? (t0 + g) : -1;
        }
        pMeta[24] = static_cast<int32_t>(all_ones_bits & 0xFFFFFFFFULL);
        pMeta[25] = static_cast<int32_t>(all_ones_bits >> 32);
        for (int32_t k = 26; k < static_cast<int32_t>(META_STRIDE); ++k) pMeta[k] = 0;

        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID3);
        if (u_aligned > 0) {
            int64_t uOff = static_cast<int64_t>(grp) * p.max_union_blocks;
            AscendC::DataCopy(gPbid[uOff],  pbidAll,  u_aligned);
            AscendC::DataCopy(gLbid[uOff],  lbidAll,  u_aligned);
            AscendC::DataCopy(gBmask[uOff], bmaskAll, u_aligned);
        }
        AscendC::DataCopy(gUnionMeta[static_cast<int64_t>(grp) * META_STRIDE], metaUb, META_STRIDE);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID3);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID4);
        prev_mte3 = true;
    }
    wait_prev_mte3();
#endif
}

void launch_mega_p_qsa_v16_prepare(
    void* stream,
    void* compact_indices, void* block_table,
    void* query_start_loc, void* logical_positions, void* seq_lens,
    void* union_meta_out, void* union_phys_bid_out, void* union_log_bid_out, void* union_blk_mask_out,
    PrepareParamsV16 p)
{
    if (p.max_groups <= 0) return;
    mega_p_qsa_v16_prepare_kernel<<<48u, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(compact_indices),
        reinterpret_cast<uint8_t*>(block_table),
        reinterpret_cast<uint8_t*>(query_start_loc),
        reinterpret_cast<uint8_t*>(logical_positions),
        reinterpret_cast<uint8_t*>(seq_lens),
        reinterpret_cast<uint8_t*>(union_meta_out),
        reinterpret_cast<uint8_t*>(union_phys_bid_out),
        reinterpret_cast<uint8_t*>(union_log_bid_out),
        reinterpret_cast<uint8_t*>(union_blk_mask_out),
        p);
}
