#include "kernel_operator.h"

namespace {
constexpr uint32_t TILE_TOKENS = 128;
constexpr uint32_t TILE_BLOCKS = 32;
constexpr uint32_t HEAD_DIM = 256;
constexpr uint32_t KV_HEADS = 2;
constexpr uint32_t Q_PER_KV = 8;
constexpr uint32_t MAX_M = 32;
constexpr uint32_t MAX_ROWS_PER_AIV = 16;
constexpr uint32_t MAX_G = 4;
constexpr uint32_t META_STRIDE = 32;
constexpr uint32_t NUM_SLOTS = 2;
constexpr uint32_t KV_TILE_BYTES = TILE_TOKENS * HEAD_DIM; // 32768 B

constexpr uint16_t FLAG_QK_BASE = 0;   // 0, 1: AIC -> AIV (ws_s ready)
constexpr uint16_t FLAG_P_BASE = 2;    // 2, 3: AIV -> AIC (ws_s read done & ws_p ready)
constexpr uint16_t FLAG_PV_BASE = 4;   // 4, 5: AIC -> AIV (ws_p read done & ws_o ready)
constexpr uint16_t FLAG_DONE_BASE = 6; // 6, 7: AIV -> AIC (ws_o read done)
} // namespace

#include "kernel_operator.h"

namespace {
constexpr uint32_t MAX_SEQ_BLOCKS_ALIGNED = 34816;
constexpr uint32_t PRESENT_WORDS = 544;
constexpr uint32_t MAX_PAGES_ALIGNED = 1088;
constexpr uint32_t BLK_TOKENS = 4;
constexpr uint32_t PAGE_BLOCKS = 32;






constexpr uint32_t UB_MAX_U = 2560;       // 2560 blocks = 80 tiles = 10,240 tokens union cap
constexpr uint32_t UB_MAX_PIECES = 2560;  // one per union entry, including partial tails
constexpr float Q_SCALE_EPS = 1.1920928955078125e-7f;
} // namespace

struct PrepareParamsV13 {
    uint64_t slots, row_owners, fault; int32_t capacity;
    int32_t source_width;
    int32_t num_groups;
    int32_t G;
    int32_t M_pad;
    int32_t topk_blocks;
    int32_t max_pages_per_req;
    int32_t max_union_blocks;
    int32_t max_pieces;
    int32_t max_tiles;
    int32_t is_causal;
    float sm_scale;
    int64_t ks_page_stride;
    int64_t ks_head_stride;
};

// QSA V13 Mega-Prepare:
// 1. Supports G=1..16 (M_pad=16..128) via uint16_t group bitmask (enables Prefill G=16 full Cube width!).
// 2. Exact gbsa_input_preparation.py tail_end contract for BOTH normal and reuse_selection=True (MTP Step 1/2):
//      valid_tail = (rtok >= 0) && (rtok < seq_len)
//      visible    = has_valid_tail ? max(rtok + 1) : ((current_visible / 4) * 4)
//      full_groups_end = visible >> 2;  tok_lim = visible - 1;
// 3. Keeps V12's 4-way decoupled bitmap + page-hoisted CTZ scan + ONE-SHOT UB-buffered MTE3 burst.
__aicore__ inline void build_union(AscendC::TPipe& pipe,
    GM_ADDR q_bf16_gm,
    GM_ADDR compact_indices_gm,
    GM_ADDR block_table_gm,
    GM_ADDR token_to_req_gm,
    GM_ADDR logical_positions_gm,
    GM_ADDR seq_lens_gm,
    GM_ADDR group_token_ids_gm,
    GM_ADDR q_int8_out_gm,
    GM_ADDR q_scale_out_gm,
    GM_ADDR union_meta_out_gm,
    GM_ADDR piece_info_out_gm,
    GM_ADDR tile_piece_range_out_gm,
    GM_ADDR union_blk_mask_out_gm,
    GM_ADDR union_blk_id_out_gm,
    PrepareParamsV13 p)
{

#ifdef __DAV_C220_VEC__

    AscendC::TBuf<AscendC::TPosition::VECCALC> bitmapBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> presentBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> idxBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> btBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> qBf16Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> qF32Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> qAbsBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> qF16Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> qI8Buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> qMaxBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> qScaleBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bmaskAllBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bidAllBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> pieceAllBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> metaOutBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tileRangeBuf;

    AscendC::TBuf<AscendC::TPosition::VECCALC> slotsBuf;
    pipe.InitBuffer(slotsBuf,35840);
    auto slotsUb=slotsBuf.Get<int16_t>();
    __ubuf__ int16_t* pSlotsUb=reinterpret_cast<__ubuf__ int16_t*>(slotsUb.GetPhyAddr());
    AscendC::GlobalTensor<int16_t> gSlots;
    gSlots.SetGlobalBuffer(reinterpret_cast<__gm__ int16_t*>(p.slots));
    pipe.InitBuffer(bitmapBuf, MAX_SEQ_BLOCKS_ALIGNED * 2);  // 69.6 KB (uint16_t per block!)
    pipe.InitBuffer(presentBuf, PRESENT_WORDS * 8);          //  4.4 KB
    pipe.InitBuffer(idxBuf, 2 * 2080);                       //  4.2 KB
    pipe.InitBuffer(btBuf, MAX_PAGES_ALIGNED * 4);           //  4.4 KB
    pipe.InitBuffer(qBf16Buf, 2 * Q_PER_KV * HEAD_DIM * 2);  //  8.2 KB
    pipe.InitBuffer(qF32Buf, Q_PER_KV * HEAD_DIM * 4);       //  8.2 KB
    pipe.InitBuffer(qAbsBuf, Q_PER_KV * HEAD_DIM * 4);       //  8.2 KB
    pipe.InitBuffer(qF16Buf, Q_PER_KV * HEAD_DIM * 2);       //  4.1 KB
    pipe.InitBuffer(qI8Buf, 2 * Q_PER_KV * HEAD_DIM);        //  4.1 KB
    pipe.InitBuffer(qMaxBuf, 64);
    pipe.InitBuffer(qScaleBuf, 512);                         // 128 floats (M_pad <= 128)
    pipe.InitBuffer(bmaskAllBuf, UB_MAX_U * 2);              //  5.1 KB (uint16_t)
    pipe.InitBuffer(bidAllBuf, UB_MAX_U * 4);                // 10.2 KB
    pipe.InitBuffer(pieceAllBuf, UB_MAX_PIECES * 8);         // 24.6 KB
    pipe.InitBuffer(metaOutBuf, META_STRIDE * 4);            //  128 B
    pipe.InitBuffer(tileRangeBuf, 2048);                     //  2.0 KB
    // Total UB = ~157.8 KB < 192 KB!

    auto bitmap = bitmapBuf.Get<uint16_t>();
    auto bitmapU32 = bitmapBuf.Get<uint32_t>();
    auto presentUb = presentBuf.Get<uint64_t>();
    auto presentU32 = presentBuf.Get<uint32_t>();
    auto idxAll = idxBuf.Get<int32_t>();
    auto btUb = btBuf.Get<int32_t>();
    auto qBf16All = qBf16Buf.Get<bfloat16_t>();
    auto qF32Ub = qF32Buf.Get<float>();
    auto qAbsUb = qAbsBuf.Get<float>();
    auto qF16Ub = qF16Buf.Get<half>();
    auto qI8All = qI8Buf.Get<int8_t>();
    auto qI8I32All = qI8Buf.Get<int32_t>();
    auto qMaxUb = qMaxBuf.Get<float>();
    auto qScaleUb = qScaleBuf.Get<float>();
    auto bmaskAll = bmaskAllBuf.Get<uint16_t>();
    auto bidAll = bidAllBuf.Get<int32_t>();
    auto pieceAll = pieceAllBuf.Get<int64_t>();
    auto metaUb = metaOutBuf.Get<int32_t>();
    auto tileRangeUb = tileRangeBuf.Get<int32_t>();

    __ubuf__ uint16_t* pBmp = reinterpret_cast<__ubuf__ uint16_t*>(bitmap.GetPhyAddr());
    __ubuf__ uint64_t* pPres = reinterpret_cast<__ubuf__ uint64_t*>(presentUb.GetPhyAddr());
    __ubuf__ int32_t* pIdxBase = reinterpret_cast<__ubuf__ int32_t*>(idxAll.GetPhyAddr());
    __ubuf__ int32_t* pBt = reinterpret_cast<__ubuf__ int32_t*>(btUb.GetPhyAddr());
    __ubuf__ uint16_t* pBmBase = reinterpret_cast<__ubuf__ uint16_t*>(bmaskAll.GetPhyAddr());
    __ubuf__ int32_t* pBiBase = reinterpret_cast<__ubuf__ int32_t*>(bidAll.GetPhyAddr());
    __ubuf__ int64_t* pPcBase = reinterpret_cast<__ubuf__ int64_t*>(pieceAll.GetPhyAddr());
    __ubuf__ int32_t* pTr = reinterpret_cast<__ubuf__ int32_t*>(tileRangeUb.GetPhyAddr());

    AscendC::GlobalTensor<bfloat16_t> gQ;
    AscendC::GlobalTensor<int32_t> gCompact, gBT, gTok2Req, gLogPos, gSeqLens, gGrpToks, gUnionMeta, gTileRange, gUnionBlkId;
    AscendC::GlobalTensor<int8_t> gQInt8Out;
    AscendC::GlobalTensor<float> gQScaleOut;
    AscendC::GlobalTensor<int64_t> gPieceInfo;
    AscendC::GlobalTensor<uint16_t> gUnionBlkMask;

    gQ.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(q_bf16_gm));
    gCompact.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(compact_indices_gm));
    gBT.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(block_table_gm));
    gTok2Req.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(token_to_req_gm));
    gLogPos.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(logical_positions_gm));
    gSeqLens.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(seq_lens_gm));
    gGrpToks.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(group_token_ids_gm));
    gQInt8Out.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(q_int8_out_gm));
    gQScaleOut.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(q_scale_out_gm));
    gUnionMeta.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(union_meta_out_gm));
    gPieceInfo.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(piece_info_out_gm));
    gTileRange.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tile_piece_range_out_gm));
    gUnionBlkMask.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(union_blk_mask_out_gm));
    gUnionBlkId.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(union_blk_id_out_gm));

    AscendC::BinaryRepeatParams fold256{1, 1, 1, 32, 32, 32};

    const int32_t coreIdx = static_cast<int32_t>(AscendC::GetBlockIdx());
    const int32_t coreNum = static_cast<int32_t>(AscendC::GetBlockNum());
    const bool split_mode = (p.num_groups <= 32 && coreNum > p.num_groups);
    const int32_t g_slots = p.M_pad / static_cast<int32_t>(Q_PER_KV);
    constexpr uint32_t Q_ELEMS = Q_PER_KV * HEAD_DIM;

    auto resolve_group_tokens = [&](int32_t grp, int32_t* tok_ids, int32_t* tok_pos, int32_t& req_id, uint32_t& valid_bits) __aicore__ {
        req_id = -1;
        valid_bits = 0;
        for (int32_t g = 0; g < p.G; ++g) {
            int32_t tid = gGrpToks.GetValue(static_cast<int64_t>(grp) * p.G + g);
            tok_ids[g] = tid;
            tok_pos[g] = -1;
            if (tid >= 0) {
                int32_t r = gTok2Req.GetValue(tid);
                int32_t lp = gLogPos.GetValue(tid);
                if (r >= 0 && lp >= 0) {
                    if (req_id < 0) req_id = r;
                    if (r == req_id) {
                        tok_pos[g] = lp;
                        valid_bits |= (1u << g);
                    } else {
                        tok_ids[g] = -1;
                    }
                } else {
                    tok_ids[g] = -1;
                }
            }
        }
    };

    auto do_q_quant_for_group = [&](int32_t grp, const int32_t* tok_ids) __aicore__ {
        for (int32_t h_kv = 0; h_kv < static_cast<int32_t>(KV_HEADS); ++h_kv) {
            AscendC::Duplicate(qScaleUb, 0.0f, p.M_pad);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            bool qi8_in_flight[2] = {false, false};
            for (int32_t g = 0; g < g_slots; ++g) {
                uint32_t slot = static_cast<uint32_t>(g) & 1u;
                if (qi8_in_flight[slot]) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0 + slot);
                    qi8_in_flight[slot] = false;
                }
                int64_t qOutOff = ((static_cast<int64_t>(grp) * KV_HEADS + h_kv) * p.M_pad + g * Q_PER_KV) * HEAD_DIM;
                if (g < p.G && tok_ids[g] >= 0) {
                    int64_t qInOff = (static_cast<int64_t>(tok_ids[g]) * (KV_HEADS * Q_PER_KV) + h_kv * Q_PER_KV) * HEAD_DIM;
                    AscendC::DataCopy(qBf16All[slot * Q_ELEMS], gQ[qInOff], Q_ELEMS);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0 + slot);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0 + slot);
                    AscendC::Cast(qF32Ub, qBf16All[slot * Q_ELEMS], AscendC::RoundMode::CAST_NONE, Q_ELEMS);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Abs(qAbsUb, qF32Ub, Q_ELEMS);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Max(qAbsUb[0], qAbsUb[0], qAbsUb[128], 64, static_cast<uint8_t>(Q_PER_KV), fold256);
                    AscendC::Max(qAbsUb[64], qAbsUb[64], qAbsUb[192], 64, static_cast<uint8_t>(Q_PER_KV), fold256);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Max(qAbsUb[0], qAbsUb[0], qAbsUb[64], 64, static_cast<uint8_t>(Q_PER_KV), fold256);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::WholeReduceMax(qMaxUb, qAbsUb[0], 64, static_cast<int32_t>(Q_PER_KV), 1, 1, 32, AscendC::ReduceOrder::ORDER_ONLY_VALUE);
                    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                    for (int32_t h = 0; h < static_cast<int32_t>(Q_PER_KV); ++h) {
                        float absmax = qMaxUb.GetValue(h);
                        float scale = absmax * (1.0f / 127.0f);
                        if (scale < Q_SCALE_EPS) scale = Q_SCALE_EPS;
                        qScaleUb.SetValue(g * Q_PER_KV + h, scale * p.sm_scale);
                        AscendC::Muls(qF32Ub[h * HEAD_DIM], qF32Ub[h * HEAD_DIM], 1.0f / scale, HEAD_DIM);
                    }
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Cast(qF16Ub, qF32Ub, AscendC::RoundMode::CAST_RINT, Q_ELEMS);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Cast(qI8All[slot * Q_ELEMS], qF16Ub, AscendC::RoundMode::CAST_RINT, Q_ELEMS);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0 + slot);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0 + slot);
                    AscendC::DataCopy(gQInt8Out[qOutOff], qI8All[slot * Q_ELEMS], Q_ELEMS);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0 + slot);
                    qi8_in_flight[slot] = true;
                } else {
                    AscendC::Duplicate(qI8I32All[slot * (Q_ELEMS / 4)], static_cast<int32_t>(0), Q_ELEMS / 4);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0 + slot);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0 + slot);
                    AscendC::DataCopy(gQInt8Out[qOutOff], qI8All[slot * Q_ELEMS], Q_ELEMS);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0 + slot);
                    qi8_in_flight[slot] = true;
                }
            }
            for (uint32_t s = 0; s < 2; ++s) {
                if (qi8_in_flight[s]) AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0 + s);
            }
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            int64_t qsOutOff = (static_cast<int64_t>(grp) * KV_HEADS + h_kv) * p.M_pad;
            AscendC::DataCopy(gQScaleOut[qsOutOff], qScaleUb, p.M_pad);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
        }
    };

    if (split_mode && coreIdx >= p.num_groups) {
        int32_t q_workers = coreNum - p.num_groups;
        int32_t q_wid = coreIdx - p.num_groups;
        for (int32_t grp = q_wid; grp < p.num_groups; grp += q_workers) {
            int32_t tok_ids[MAX_G], tok_pos[MAX_G], req_id = -1;
            uint32_t valid_bits = 0;
            resolve_group_tokens(grp, tok_ids, tok_pos, req_id, valid_bits);
            do_q_quant_for_group(grp, tok_ids);
        }
        return;
    }

    const int32_t max_u_cap = (p.max_union_blocks < static_cast<int32_t>(UB_MAX_U))
                              ? p.max_union_blocks : static_cast<int32_t>(UB_MAX_U);
    int32_t grp_stride = split_mode ? p.num_groups : coreNum;
    bool prev_grp_mte3 = false;

    for (int32_t grp = coreIdx; grp < p.num_groups; grp += grp_stride) {
        int32_t tok_ids[MAX_G], tok_pos[MAX_G], tok_lim_out[MAX_G], req_id = -1;
        for (int32_t g = 0; g < static_cast<int32_t>(MAX_G); ++g) tok_lim_out[g] = -1;
        uint32_t valid_bits = 0;
        resolve_group_tokens(grp, tok_ids, tok_pos, req_id, valid_bits);

        int32_t seq_len = 0, max_seq_blks = 0;
        int cachedOwner=-1;
        bool bt_in_flight = false;
        if (req_id >= 0 && valid_bits != 0) {
            seq_len = gSeqLens.GetValue(req_id);
            max_seq_blks = (seq_len + static_cast<int32_t>(BLK_TOKENS) - 1) / static_cast<int32_t>(BLK_TOKENS);
            if (max_seq_blks > static_cast<int32_t>(MAX_SEQ_BLOCKS_ALIGNED)) max_seq_blks = static_cast<int32_t>(MAX_SEQ_BLOCKS_ALIGNED);
            int32_t num_req_pages = (max_seq_blks + static_cast<int32_t>(PAGE_BLOCKS) - 1) / static_cast<int32_t>(PAGE_BLOCKS);
            if (num_req_pages > p.max_pages_per_req) num_req_pages = p.max_pages_per_req;
            int32_t bt_copy_elems = ((num_req_pages + 7) / 8) * 8;
            if (bt_copy_elems > static_cast<int32_t>(MAX_PAGES_ALIGNED)) bt_copy_elems = static_cast<int32_t>(MAX_PAGES_ALIGNED);
            if (bt_copy_elems > 0) {
                AscendC::DataCopyExtParams cpBt{1,static_cast<uint32_t>(num_req_pages*4),0,0,0};
                AscendC::DataCopyPadExtParams<int32_t> padBt{false,0,0,0};
                AscendC::DataCopyPad(btUb,gBT[static_cast<int64_t>(req_id)*p.max_pages_per_req],cpBt,padBt);
                int first=gBT.GetValue(static_cast<int64_t>(req_id)*p.max_pages_per_req);
                if ((unsigned)first<65536u)cachedOwner=reinterpret_cast<__gm__ int32_t*>(p.row_owners)[first];
                if ((unsigned)cachedOwner<(unsigned)p.capacity) {
                    AscendC::DataCopy(slotsUb,gSlots[cachedOwner*27696],17920);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID3);
                bt_in_flight = true;
            }
        }
        if (!split_mode) do_q_quant_for_group(grp, tok_ids);

        if (req_id < 0 || valid_bits == 0) {
            if (bt_in_flight) AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID3);
            if (prev_grp_mte3) { AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID3); prev_grp_mte3 = false; }
            for (int32_t k = 0; k < static_cast<int32_t>(META_STRIDE); ++k) {
                metaUb.SetValue(k, (k == 0 || (k >= 8 && k < 24)) ? -1 : 0);
            }
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID3);
            AscendC::DataCopy(gUnionMeta[static_cast<int64_t>(grp) * META_STRIDE], metaUb, META_STRIDE);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID3);
            prev_grp_mte3 = true;
            continue;
        }

        uint64_t l0_bits[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
        const int32_t main_topk = (p.topk_blocks > 512) ? 512 : p.topk_blocks;
        int32_t clear_u32_words = ((max_seq_blks * 2 + 31) / 32) * 8; // uint16_t -> bytes -> u32 words (32B aligned)
        if (clear_u32_words < 8) clear_u32_words = 8;
        int32_t clear_u64_words = ((max_seq_blks + 63) / 64 + 3) & (~3);
        if (clear_u64_words < 4) clear_u64_words = 4;
        if (clear_u64_words > static_cast<int32_t>(PRESENT_WORDS)) clear_u64_words = static_cast<int32_t>(PRESENT_WORDS);

        auto load_compact_async = [&](int32_t g_idx, uint32_t slot) __aicore__ {
            int64_t cOff = static_cast<int64_t>(tok_ids[g_idx]) * p.source_width;
            auto dst = idxAll[slot * 520];
            if ((p.source_width & 7) == 0) {
                AscendC::DataCopy(dst, gCompact[cOff], p.source_width);
            } else {
                AscendC::DataCopyExtParams cpIdx{1, static_cast<uint32_t>(p.source_width * 4), 0, 0, 0};
                AscendC::DataCopyPadExtParams<int32_t> padIdx{false, 0, 0, 0};
                AscendC::DataCopyPad(dst, gCompact[cOff], cpIdx, padIdx);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0 + slot);
        };

        // Helper: compute exact gbsa_input_preparation.py visible & full_groups_end for token g
        auto resolve_visible = [&](int32_t g, __ubuf__ int32_t* pIdx, int32_t& out_visible, int32_t& out_full_groups_end) __aicore__ {
            // Fresh QLI returns 512 block IDs. Synthesize V14 tail in this UB bank.
            // Draft reuse must supply all 515 original columns, even for an empty tail.
            if(p.source_width==512) {
                int q1=tok_pos[g]+1;
                int gp=q1>=0?q1/4:(q1-3)/4;
                int count=gp<seq_len/4?gp:seq_len/4;
                if(count<0)count=0;
                for(int j=count;j<512;++j)pIdx[j]=-1;
                for(int t=0;t<3;++t){
                    int id=gp*4+t;
                    pIdx[512+t]=(id>=0 && id<q1 && id<seq_len)?id:-1;
                }
            }
            int32_t current_visible = seq_len;
            if (p.is_causal) {
                int32_t pv = tok_pos[g] + 1;
                if (pv < current_visible) current_visible = pv;
            }
            if (current_visible < 0) current_visible = 0;
            int32_t tail_end = 0;
            bool has_valid_tail = false;
            for (int32_t k = main_topk; k < p.topk_blocks; ++k) {
                int32_t rtok = pIdx[k];
                if (rtok >= 0 && rtok < seq_len) {
                    has_valid_tail = true;
                    if (rtok + 1 > tail_end) tail_end = rtok + 1;
                }
            }
            out_visible = has_valid_tail ? tail_end : ((current_visible >> 2) << 2);
            if (out_visible > seq_len) out_visible = seq_len;
            out_full_groups_end = out_visible >> 2;
            tok_lim_out[g] = out_visible - 1;
        };

        if (p.G > 1) {
            int32_t vg_list[MAX_G];
            int32_t vg_cnt = 0;
            for (int32_t g = 0; g < p.G; ++g) {
                if (tok_ids[g] >= 0) vg_list[vg_cnt++] = g;
            }
            if (vg_cnt > 0) load_compact_async(vg_list[0], 0);
            AscendC::Duplicate(bitmapU32, static_cast<uint32_t>(0), clear_u32_words);
            AscendC::Duplicate(presentU32, static_cast<uint32_t>(0), clear_u64_words * 2);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);

            for (int32_t vi = 0; vi < vg_cnt; ++vi) {
                uint32_t cur_s = static_cast<uint32_t>(vi) & 1u;
                if (vi + 1 < vg_cnt) load_compact_async(vg_list[vi + 1], cur_s ^ 1u);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0 + cur_s);
                int32_t g = vg_list[vi];
                __ubuf__ int32_t* pIdx = pIdxBase + cur_s * 520;

                int32_t visible = 0, full_groups_end = 0;
                resolve_visible(g, pIdx, visible, full_groups_end);
                uint32_t max_full_u = static_cast<uint32_t>(full_groups_end); // valid iff (uint32_t)b < max_full_u
                uint16_t bit = static_cast<uint16_t>(1u << g);

                if (max_full_u > 0) {
                    if (max_seq_blks <= 4096) {
                        uint64_t l0_0 = l0_bits[0];
                        if (vi == 0) {
                            for (int32_t k = 0; k < main_topk; k += 4) {
                                uint32_t b0 = static_cast<uint32_t>(pIdx[k]);
                                uint32_t b1 = static_cast<uint32_t>(pIdx[k + 1]);
                                uint32_t b2 = static_cast<uint32_t>(pIdx[k + 2]);
                                uint32_t b3 = static_cast<uint32_t>(pIdx[k + 3]);
                                if ((b0 < max_full_u) & (b1 < max_full_u) & (b2 < max_full_u) & (b3 < max_full_u)) {
                                    pBmp[b0] = bit; pBmp[b1] = bit; pBmp[b2] = bit; pBmp[b3] = bit;
                                    uint32_t w0 = b0 >> 6, w1 = b1 >> 6, w2 = b2 >> 6, w3 = b3 >> 6;
                                    pPres[w0] |= (1ULL << (b0 & 63));
                                    pPres[w1] |= (1ULL << (b1 & 63));
                                    pPres[w2] |= (1ULL << (b2 & 63));
                                    pPres[w3] |= (1ULL << (b3 & 63));
                                    l0_0 |= (1ULL << w0) | (1ULL << w1) | (1ULL << w2) | (1ULL << w3);
                                } else {
                                    if (b0 < max_full_u) { pBmp[b0] = bit; uint32_t w = b0 >> 6; pPres[w] |= (1ULL << (b0 & 63)); l0_0 |= (1ULL << w); }
                                    if (b1 < max_full_u) { pBmp[b1] = bit; uint32_t w = b1 >> 6; pPres[w] |= (1ULL << (b1 & 63)); l0_0 |= (1ULL << w); }
                                    if (b2 < max_full_u) { pBmp[b2] = bit; uint32_t w = b2 >> 6; pPres[w] |= (1ULL << (b2 & 63)); l0_0 |= (1ULL << w); }
                                    if (b3 < max_full_u) { pBmp[b3] = bit; uint32_t w = b3 >> 6; pPres[w] |= (1ULL << (b3 & 63)); l0_0 |= (1ULL << w); }
                                }
                            }
                        } else {
                            for (int32_t k = 0; k < main_topk; k += 4) {
                                uint32_t b0 = static_cast<uint32_t>(pIdx[k]);
                                uint32_t b1 = static_cast<uint32_t>(pIdx[k + 1]);
                                uint32_t b2 = static_cast<uint32_t>(pIdx[k + 2]);
                                uint32_t b3 = static_cast<uint32_t>(pIdx[k + 3]);
                                if ((b0 < max_full_u) & (b1 < max_full_u) & (b2 < max_full_u) & (b3 < max_full_u)) {
                                    uint16_t o0 = pBmp[b0], o1 = pBmp[b1], o2 = pBmp[b2], o3 = pBmp[b3];
                                    pBmp[b0] = static_cast<uint16_t>(o0 | bit);
                                    pBmp[b1] = static_cast<uint16_t>(o1 | bit);
                                    pBmp[b2] = static_cast<uint16_t>(o2 | bit);
                                    pBmp[b3] = static_cast<uint16_t>(o3 | bit);
                                    if ((o0 == 0) | (o1 == 0) | (o2 == 0) | (o3 == 0)) {
                                        if (o0 == 0) { uint32_t w = b0 >> 6; pPres[w] |= (1ULL << (b0 & 63)); l0_0 |= (1ULL << w); }
                                        if (o1 == 0) { uint32_t w = b1 >> 6; pPres[w] |= (1ULL << (b1 & 63)); l0_0 |= (1ULL << w); }
                                        if (o2 == 0) { uint32_t w = b2 >> 6; pPres[w] |= (1ULL << (b2 & 63)); l0_0 |= (1ULL << w); }
                                        if (o3 == 0) { uint32_t w = b3 >> 6; pPres[w] |= (1ULL << (b3 & 63)); l0_0 |= (1ULL << w); }
                                    }
                                } else {
                                    if (b0 < max_full_u) { uint16_t o = pBmp[b0]; pBmp[b0] = o | bit; if (!o) { uint32_t w = b0 >> 6; pPres[w] |= (1ULL << (b0 & 63)); l0_0 |= (1ULL << w); } }
                                    if (b1 < max_full_u) { uint16_t o = pBmp[b1]; pBmp[b1] = o | bit; if (!o) { uint32_t w = b1 >> 6; pPres[w] |= (1ULL << (b1 & 63)); l0_0 |= (1ULL << w); } }
                                    if (b2 < max_full_u) { uint16_t o = pBmp[b2]; pBmp[b2] = o | bit; if (!o) { uint32_t w = b2 >> 6; pPres[w] |= (1ULL << (b2 & 63)); l0_0 |= (1ULL << w); } }
                                    if (b3 < max_full_u) { uint16_t o = pBmp[b3]; pBmp[b3] = o | bit; if (!o) { uint32_t w = b3 >> 6; pPres[w] |= (1ULL << (b3 & 63)); l0_0 |= (1ULL << w); } }
                                }
                            }
                        }
                        l0_bits[0] = l0_0;
                    } else if (vi == 0) {
                        for (int32_t k = 0; k < main_topk; k += 4) {
                            uint32_t b0 = static_cast<uint32_t>(pIdx[k]);
                            uint32_t b1 = static_cast<uint32_t>(pIdx[k + 1]);
                            uint32_t b2 = static_cast<uint32_t>(pIdx[k + 2]);
                            uint32_t b3 = static_cast<uint32_t>(pIdx[k + 3]);
                            if (b0 < max_full_u) { pBmp[b0] = bit; uint32_t w = b0 >> 6; pPres[w] |= (1ULL << (b0 & 63)); l0_bits[w >> 6] |= (1ULL << (w & 63)); }
                            if (b1 < max_full_u) { pBmp[b1] = bit; uint32_t w = b1 >> 6; pPres[w] |= (1ULL << (b1 & 63)); l0_bits[w >> 6] |= (1ULL << (w & 63)); }
                            if (b2 < max_full_u) { pBmp[b2] = bit; uint32_t w = b2 >> 6; pPres[w] |= (1ULL << (b2 & 63)); l0_bits[w >> 6] |= (1ULL << (w & 63)); }
                            if (b3 < max_full_u) { pBmp[b3] = bit; uint32_t w = b3 >> 6; pPres[w] |= (1ULL << (b3 & 63)); l0_bits[w >> 6] |= (1ULL << (w & 63)); }
                        }
                    } else {
                        for (int32_t k = 0; k < main_topk; k += 4) {
                            uint32_t b0 = static_cast<uint32_t>(pIdx[k]);
                            uint32_t b1 = static_cast<uint32_t>(pIdx[k + 1]);
                            uint32_t b2 = static_cast<uint32_t>(pIdx[k + 2]);
                            uint32_t b3 = static_cast<uint32_t>(pIdx[k + 3]);
                            if ((b0 < max_full_u) & (b1 < max_full_u) & (b2 < max_full_u) & (b3 < max_full_u)) {
                                uint16_t o0 = pBmp[b0], o1 = pBmp[b1], o2 = pBmp[b2], o3 = pBmp[b3];
                                pBmp[b0] = static_cast<uint16_t>(o0 | bit);
                                pBmp[b1] = static_cast<uint16_t>(o1 | bit);
                                pBmp[b2] = static_cast<uint16_t>(o2 | bit);
                                pBmp[b3] = static_cast<uint16_t>(o3 | bit);
                                if ((o0 == 0) | (o1 == 0) | (o2 == 0) | (o3 == 0)) {
                                    if (o0 == 0) { uint32_t w = b0 >> 6; pPres[w] |= (1ULL << (b0 & 63)); l0_bits[w >> 6] |= (1ULL << (w & 63)); }
                                    if (o1 == 0) { uint32_t w = b1 >> 6; pPres[w] |= (1ULL << (b1 & 63)); l0_bits[w >> 6] |= (1ULL << (w & 63)); }
                                    if (o2 == 0) { uint32_t w = b2 >> 6; pPres[w] |= (1ULL << (b2 & 63)); l0_bits[w >> 6] |= (1ULL << (w & 63)); }
                                    if (o3 == 0) { uint32_t w = b3 >> 6; pPres[w] |= (1ULL << (b3 & 63)); l0_bits[w >> 6] |= (1ULL << (w & 63)); }
                                }
                            } else {
                                if (b0 < max_full_u) { uint16_t o = pBmp[b0]; pBmp[b0] = o | bit; if (!o) { uint32_t w = b0 >> 6; pPres[w] |= (1ULL << (b0 & 63)); l0_bits[w >> 6] |= (1ULL << (w & 63)); } }
                                if (b1 < max_full_u) { uint16_t o = pBmp[b1]; pBmp[b1] = o | bit; if (!o) { uint32_t w = b1 >> 6; pPres[w] |= (1ULL << (b1 & 63)); l0_bits[w >> 6] |= (1ULL << (w & 63)); } }
                                if (b2 < max_full_u) { uint16_t o = pBmp[b2]; pBmp[b2] = o | bit; if (!o) { uint32_t w = b2 >> 6; pPres[w] |= (1ULL << (b2 & 63)); l0_bits[w >> 6] |= (1ULL << (w & 63)); } }
                                if (b3 < max_full_u) { uint16_t o = pBmp[b3]; pBmp[b3] = o | bit; if (!o) { uint32_t w = b3 >> 6; pPres[w] |= (1ULL << (b3 & 63)); l0_bits[w >> 6] |= (1ULL << (w & 63)); } }
                            }
                        }
                    }
                }
                // Residual tail block (implicit partial block in GBSA): always included if valid_tail
                for (int32_t k = main_topk; k < p.topk_blocks; ++k) {
                    int32_t rtok = pIdx[k];
                    if (rtok >= 0 && rtok < seq_len) {
                        uint32_t b = static_cast<uint32_t>(rtok) >> 2;
                        if (b < static_cast<uint32_t>(max_seq_blks)) {
                            uint16_t o = pBmp[b];
                            pBmp[b] = static_cast<uint16_t>(o | bit);
                            if (o == 0) {
                                uint32_t w = b >> 6;
                                pPres[w] |= (1ULL << (b & 63));
                                l0_bits[w >> 6] |= (1ULL << (w & 63));
                            }
                        }
                    }
                }
                AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0 + cur_s);
                AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0 + cur_s);
            }
        }

        if (bt_in_flight) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID3);
            bt_in_flight = false;
        }
        if (prev_grp_mte3) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID3);
            prev_grp_mte3 = false;
        }

        int32_t U = 0, total_pieces = 0, tile_idx = 0, tile_u_cnt = 0;
        int32_t tile_piece_start = 0, piece_cursor = 0;
        int32_t cur_phys_page = -1, cur_blk_in_page = -1, cur_n_blks = 0, cur_u_start = 0;

        auto pack_piece = [](int32_t pp, int32_t bip, int32_t nb, int32_t us) __aicore__ -> int64_t {
            return (static_cast<int64_t>(pp) << 24) |
                   (static_cast<int64_t>(bip & 0xFF) << 16) |
                   (static_cast<int64_t>(nb & 0xFF) << 8) |
                   static_cast<int64_t>(us & 31);
        };

        auto close_tile_ub = [&]() __aicore__ {
            if (cur_n_blks > 0 && piece_cursor < static_cast<int32_t>(UB_MAX_PIECES)) {
                pPcBase[piece_cursor++] = pack_piece(cur_phys_page, cur_blk_in_page, cur_n_blks, cur_u_start);
                cur_n_blks = 0;
            }
            if (tile_idx < p.max_tiles) {
                pTr[tile_idx * 2 + 0] = tile_piece_start;
                pTr[tile_idx * 2 + 1] = piece_cursor;
            }
            tile_piece_start = piece_cursor;
            total_pieces = piece_cursor;
            tile_idx++;
            tile_u_cnt = 0;
            cur_phys_page = -1;
            cur_blk_in_page = -1;
        };

        auto emit_block = [&](int32_t b, int32_t phys_page, int32_t bip, uint16_t m) __aicore__ {

            // Keep causal positions/logical block IDs intact. Only redirect K, V and scale loads.
            if (b>=14720 && b<32640) {
                int owner=cachedOwner;
                if (owner>=0) {
                    int slot=owner<p.capacity ? pSlotsUb[b-14720]-1 : -1;
                    if ((unsigned)slot<3072u) {
                        phys_page=1048576+owner*96+(slot>>5);
                        bip=slot&31;
                    } else {
                        reinterpret_cast<__gm__ int32_t*>(p.fault)[req_id*8]=1;
                        phys_page=0; bip=0;
                    }
                }
            }
            if (cur_n_blks > 0 && phys_page == cur_phys_page && bip == (cur_blk_in_page + cur_n_blks)) {
                cur_n_blks++;
            } else {
                if (cur_n_blks > 0 && piece_cursor < static_cast<int32_t>(UB_MAX_PIECES)) {
                    pPcBase[piece_cursor++] = pack_piece(cur_phys_page, cur_blk_in_page, cur_n_blks, cur_u_start);
                }
                cur_phys_page = phys_page;
                cur_blk_in_page = bip;
                cur_n_blks = 1;
                cur_u_start = U;
            }
            pBmBase[U] = m;
            pBiBase[U] = b;
            U++;
            tile_u_cnt++;
            if (tile_u_cnt == static_cast<int32_t>(TILE_BLOCKS)) {
                close_tile_ub();
            }
        };

        if (p.G == 1) {
            if (tok_ids[0] >= 0) {
                load_compact_async(0, 0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
                __ubuf__ int32_t* pIdx = pIdxBase;
                int32_t visible = 0, full_groups_end = 0;
                resolve_visible(0, pIdx, visible, full_groups_end);
                uint32_t max_full_u = static_cast<uint32_t>(full_groups_end);
                for (int32_t k = 0; k < main_topk && U < max_u_cap; ++k) {
                    int32_t b = pIdx[k];
                    if (static_cast<uint32_t>(b) < max_full_u) {
                        emit_block(b, pBt[b >> 5], b & 31, 1u);
                    }
                }
                int32_t tail_blk = -1;
                for (int32_t k = main_topk; k < p.topk_blocks && U < max_u_cap; ++k) {
                    int32_t rtok = pIdx[k];
                    if (rtok >= 0 && rtok < seq_len) {
                        int32_t b = rtok >> 2;
                        if (b < max_seq_blks && b >= full_groups_end && b != tail_blk) {
                            emit_block(b, pBt[b >> 5], b & 31, 1u);
                            tail_blk = b;
                        }
                    }
                }
            }
        } else {
            const int32_t max_lw = (max_seq_blks + 4095) >> 12;
            for (int32_t lw = 0; lw < max_lw; ++lw) {
                uint64_t l0 = l0_bits[lw];
                while (l0 != 0 && U < max_u_cap) {
                    uint32_t wi = static_cast<uint32_t>(__builtin_ctzll(l0));
                    l0 &= (l0 - 1ULL);
                    int32_t w = (lw << 6) + static_cast<int32_t>(wi);
                    uint64_t m64 = pPres[w];
                    uint32_t lo = static_cast<uint32_t>(m64);
                    uint32_t hi = static_cast<uint32_t>(m64 >> 32);
                    int32_t base_b = w << 6;
                    if (lo != 0) {
                        int32_t pp0 = pBt[w << 1];
                        while (lo != 0 && U < max_u_cap) {
                            uint32_t bi = static_cast<uint32_t>(__builtin_ctz(lo));
                            lo &= (lo - 1u);
                            int32_t b = base_b + static_cast<int32_t>(bi);
                            emit_block(b, pp0, static_cast<int32_t>(bi), pBmp[b]);
                        }
                    }
                    if (hi != 0 && U < max_u_cap) {
                        int32_t pp1 = pBt[(w << 1) + 1];
                        int32_t base_hi = base_b + 32;
                        while (hi != 0 && U < max_u_cap) {
                            uint32_t bi = static_cast<uint32_t>(__builtin_ctz(hi));
                            hi &= (hi - 1u);
                            int32_t b = base_hi + static_cast<int32_t>(bi);
                            emit_block(b, pp1, static_cast<int32_t>(bi), pBmp[b]);
                        }
                    }
                }
            }
        }

        if (tile_u_cnt > 0) {
            int32_t pad_end = (tile_idx + 1) * static_cast<int32_t>(TILE_BLOCKS);
            for (int32_t u = U; u < pad_end; ++u) {
                pBmBase[u] = 0;
                pBiBase[u] = -1;
            }
            close_tile_ub();
        }

        int32_t u_aligned = tile_idx * static_cast<int32_t>(TILE_BLOCKS);
        int32_t pieces_aligned = (total_pieces + 3) & (~3);
        if (pieces_aligned > p.max_pieces) pieces_aligned = p.max_pieces;
        for (int32_t k = total_pieces; k < pieces_aligned; ++k) pPcBase[k] = 0;

        int32_t tr_elems = ((tile_idx * 2 + 7) / 8) * 8;
        for (int32_t k = tile_idx * 2; k < tr_elems; ++k) pTr[k] = 0;

        metaUb.SetValue(0, req_id);
        metaUb.SetValue(1, U);
        metaUb.SetValue(2, total_pieces);
        metaUb.SetValue(3, static_cast<int32_t>(valid_bits));
        metaUb.SetValue(4, tile_idx);
        metaUb.SetValue(5, seq_len);
        metaUb.SetValue(6, 0);
        metaUb.SetValue(7, 0);
        for (int32_t g = 0; g < static_cast<int32_t>(MAX_G); ++g) {
            metaUb.SetValue(8 + g, tok_lim_out[g]);
        }
        for (int32_t k = 8 + MAX_G; k < static_cast<int32_t>(META_STRIDE); ++k) {
            metaUb.SetValue(k, 0);
        }

        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID3);
        if (pieces_aligned > 0) {
            AscendC::DataCopy(gPieceInfo[static_cast<int64_t>(grp) * p.max_pieces], pieceAll, pieces_aligned);
        }
        if (u_aligned > 0) {
            int64_t bmDstOff = static_cast<int64_t>(grp) * p.max_union_blocks;
            AscendC::DataCopy(gUnionBlkMask[bmDstOff], bmaskAll, u_aligned);
            AscendC::DataCopy(gUnionBlkId[bmDstOff], bidAll, u_aligned);
        }
        if (tr_elems > 0) {
            AscendC::DataCopy(gTileRange[static_cast<int64_t>(grp) * p.max_tiles * 2], tileRangeUb, tr_elems);
        }
        AscendC::DataCopy(gUnionMeta[static_cast<int64_t>(grp) * META_STRIDE], metaUb, META_STRIDE);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID3);
        prev_grp_mte3 = true;
    }
    if (prev_grp_mte3) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID3);
    }
#endif
}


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
    uint64_t gate_bf16_addr, hot_k, hot_v, hot_scale;
};

#define LOAD_KV_TILE_V13(dstL1, gSrc, gSide, pcsArr, pcntVar) \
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
                if (_pp>=1048576) { \
                    int64_t _hotOff=static_cast<int64_t>(_pp-1048576)*65536+h_kv*32768+_bip*1024; \
                    AscendC::DataCopy((dstL1)[_toff * 32], (gSide)[_hotOff], _nd2nz); \
                } else AscendC::DataCopy((dstL1)[_toff * 32], (gSrc)[_soff], _nd2nz); \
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
extern "C" __global__ __aicore__ void dqa_prepare(
    GM_ADDR q, GM_ADDR picks, GM_ADDR table, GM_ADDR req, GM_ADDR pos, GM_ADDR lens, PrepareParamsV13 pp,
    GM_ADDR q_int8_gm, GM_ADDR q_scale_gm, GM_ADDR group_token_ids_gm,
    GM_ADDR union_meta_gm, GM_ADDR piece_info_gm, GM_ADDR tile_piece_range_gm,
    GM_ADDR union_blk_mask_gm, GM_ADDR union_blk_id_gm)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    AscendC::TPipe pipe;
#ifdef __DAV_C220_VEC__
    build_union(pipe,q,picks,table,req,pos,lens,group_token_ids_gm,q_int8_gm,q_scale_gm,
                union_meta_gm,piece_info_gm,tile_piece_range_gm,union_blk_mask_gm,union_blk_id_gm,pp);
#endif
}

extern "C" __global__ __aicore__ void dqa_attn(
    GM_ADDR q, GM_ADDR picks, GM_ADDR table, GM_ADDR req, GM_ADDR pos, GM_ADDR lens, PrepareParamsV13 pp,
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
    AscendC::TPipe pipe;
    GM_ADDR ws_s_gm = reinterpret_cast<GM_ADDR>(p.ws_s_addr);
    GM_ADDR ws_p_gm = reinterpret_cast<GM_ADDR>(p.ws_p_addr);
    GM_ADDR ws_o_gm = reinterpret_cast<GM_ADDR>(p.ws_o_addr);

    AscendC::GlobalTensor<int32_t> gUnionMeta;
    gUnionMeta.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(union_meta_gm));

    const int32_t split = p.split_k;
    const int32_t prefix = (p.num_groups > 36 && p.num_groups <= 42) ? 72 : 0;
    const int32_t num_tasks = prefix + (p.num_groups * static_cast<int32_t>(KV_HEADS) - prefix) * split;
    const uint32_t M = static_cast<uint32_t>(p.M_pad);

    const int64_t ws_s_slot_elems = static_cast<int64_t>(MAX_M) * TILE_TOKENS;
    const int64_t ws_p_slot_elems = static_cast<int64_t>(MAX_M) * TILE_TOKENS;
    const int64_t ws_o_slot_elems = static_cast<int64_t>(MAX_M) * HEAD_DIM;

#ifdef __DAV_C220_CUBE__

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

    AscendC::GlobalTensor<int8_t> gQInt8, gKCache, gVCache, gWsP, hotK, hotV;
    AscendC::GlobalTensor<int64_t> gPieceInfo;
    AscendC::GlobalTensor<int32_t> gTileRange; AscendC::GlobalTensor<half> gWsS, gWsO;

    gQInt8.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(q_int8_gm));
    hotK.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(p.hot_k));
    hotV.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(p.hot_v));
    gKCache.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(key_cache_gm));
    gVCache.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(value_cache_gm));
    gPieceInfo.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(piece_info_gm));
    gTileRange.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tile_piece_range_gm));
    gWsS.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(ws_s_gm));
    gWsP.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(ws_p_gm));
    gWsO.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(ws_o_gm));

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
        const int32_t sk = task < prefix ? 1 : split;
        const int32_t sp = task < prefix ? 0 : (task-prefix) % sk;
        const int32_t gh = task < prefix ? task : prefix + (task-prefix) / sk;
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
            LOAD_KV_TILE_V13(l1KSlot, gKCache, hotK, slot_pieces[s], cnt);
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
                LOAD_KV_TILE_V13(l1VSlot, gVCache, hotV, slot_pieces[s], slot_pcnt[s]);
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
                fpQk.quantPre = QuantMode_t::DEQF16; fpQk.deqScalar = 0x3c000000ULL; fpQk.reluEn = false; fpQk.unitFlag = 0;
                AscendC::Fixpipe<half, int32_t, AscendC::CFG_ROW_MAJOR>(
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
                fpPv.quantPre = QuantMode_t::DEQF16; fpPv.deqScalar = 0x3c800000ULL; fpPv.reluEn = false; fpPv.unitFlag = 0;
                AscendC::Fixpipe<half, int32_t, AscendC::CFG_ROW_MAJOR>(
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
    pipe.InitBuffer(bufA, MAX_ROWS_PER_AIV * HEAD_DIM * 4);
    pipe.InitBuffer(bufB, MAX_ROWS_PER_AIV * HEAD_DIM * 4);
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

    AscendC::TBuf<AscendC::TPosition::VECCALC> allPiece, allTile;
    pipe.InitBuffer(allPiece,3072*8);
    pipe.InitBuffer(allTile,80*2*4);
    auto pieces=allPiece.Get<int64_t>();
    auto ranges=allTile.Get<int32_t>();
    auto accO = accOBuf.Get<float>();
    auto sF32 = bufA.Get<float>();
    auto pF16 = bufA.Get<half>();
    auto oTmpI32 = bufA.Get<half>();
    auto gateBf16Ub = bufA.Get<bfloat16_t>();
    auto oOutBf16 = bufA.Get<bfloat16_t>();

    auto sI32 = bufB.Get<half>();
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

    AscendC::GlobalTensor<float> gQScale, gKeyScales, gVScale, gPartO, gPartLse, hotScale;
    AscendC::GlobalTensor<int32_t> gGrpToks, gTileRange, gUnionBlkId; AscendC::GlobalTensor<half> gWsS, gWsO;
    AscendC::GlobalTensor<int64_t> gPieceInfo;
    AscendC::GlobalTensor<uint16_t> gUnionBlkMask;
    AscendC::GlobalTensor<int8_t> gWsP;
    AscendC::GlobalTensor<bfloat16_t> gOutBf16, gGateBf16;

    gQScale.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(q_scale_gm));
    hotScale.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(p.hot_scale));
    gKeyScales.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(key_scales_gm));
    gVScale.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(v_scale_gm));
    gGrpToks.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(group_token_ids_gm));
    gPieceInfo.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(piece_info_gm));
    gTileRange.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tile_piece_range_gm));
    gUnionBlkMask.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(union_blk_mask_gm));
    gUnionBlkId.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(union_blk_id_gm));
    gWsS.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(ws_s_gm));
    gWsP.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(ws_p_gm));
    gWsO.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(ws_o_gm));
    gOutBf16.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output_bf16_gm));
    if (p.has_gate) gGateBf16.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(p.gate_bf16_addr));
    if (split > 1) {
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

    AscendC::TBuf<AscendC::TPosition::VECCALC> stateBuf;
    pipe.InitBuffer(stateBuf, 2*MAX_ROWS_PER_AIV*4);
    auto maxV=stateBuf.Get<float>();
    auto sumV=maxV[MAX_ROWS_PER_AIV];
    int32_t tok_ids[MAX_G];
    int32_t tok_lim[MAX_G];
    int64_t aiv_pieces[TILE_BLOCKS];
    int32_t aiv_soff[TILE_BLOCKS];

    for (int32_t task = static_cast<int32_t>(aicId); task < num_tasks; task += static_cast<int32_t>(aicNum)) {
        const int32_t sk = task < prefix ? 1 : split;
        const int32_t sp = task < prefix ? 0 : (task-prefix) % sk;
        const int32_t gh = task < prefix ? task : prefix + (task-prefix) / sk;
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
                int64_t partBase = ((static_cast<int64_t>(grp) * KV_HEADS + h_kv - prefix) * msk + sp) * M + row_start;
                AscendC::DataCopy(gPartO[partBase * HEAD_DIM], accO, ROWS * HEAD_DIM);
                AscendC::DataCopy(gPartLse[partBase * 2], lseOutUb, ROWS * 2);
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            }
            continue;
        }

        // Both heads and both AIVs consume identical immutable run descriptors.
        const int32_t nr=gUnionMeta.GetValue(static_cast<int64_t>(grp)*META_STRIDE+2);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopy(pieces,gPieceInfo[grp*p.max_pieces],(nr+3)&~3);
        AscendC::DataCopy(ranges,gTileRange[grp*p.max_tiles*2],(num_tiles*2+7)&~7);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
        AscendC::DataCopy(vScaleUb, gVScale[static_cast<int64_t>(h_kv) * HEAD_DIM], HEAD_DIM);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

        int64_t qsBase = (static_cast<int64_t>(grp) * KV_HEADS + h_kv) * M + row_start;
        for (uint32_t r = 0; r < ROWS; ++r) {
            qScaleRowUb.SetValue(r, 128.f*gQScale.GetValue(qsBase + r));
        }
        AscendC::Muls(vScaleUb,vScaleUb,64.f,HEAD_DIM);
        AscendC::Duplicate(maxV,-1.0e20f,ROWS);
        AscendC::Duplicate(sumV,0.0f,ROWS);
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::Brcb(qScaleBrcb, qScaleRowUb, static_cast<uint8_t>(ROWS / 8), AscendC::BrcbRepeatParams(1, 8));
        AscendC::Duplicate(accO, 0.0f, ROWS * HEAD_DIM);
        AscendC::PipeBarrier<PIPE_V>();

        int32_t cached_count=0;
        auto load_sparse_meta = [&](int32_t t, uint32_t slot) __aicore__ {

            int32_t p_start = ranges.GetValue(t*2 + 0);
            int32_t p_end = ranges.GetValue(t*2 + 1);
            int32_t pcnt = p_end - p_start;
            if (pcnt > static_cast<int32_t>(TILE_BLOCKS)) pcnt = static_cast<int32_t>(TILE_BLOCKS);
            cached_count=pcnt;

            int32_t cur_soff = 0;
            AscendC::DataCopyPadExtParams<float> ksPad{false, 0, 0, 0.0f};
            for (int32_t pi = 0; pi < pcnt; ++pi) {
                int64_t pk = pieces.GetValue(p_start + pi);
                aiv_pieces[pi] = pk;
                int32_t pp = static_cast<int32_t>(pk >> 24);
                int32_t bip = static_cast<int32_t>((pk >> 16) & 0xFF);
                int32_t nb = static_cast<int32_t>((pk >> 8) & 0xFF);
                aiv_soff[pi] = cur_soff;
                AscendC::DataCopyExtParams ksCp{1, static_cast<uint32_t>(nb * 16), 0, 0, 0};
                int64_t ksSrc = static_cast<int64_t>(pp) * p.ks_page_stride +
                                static_cast<int64_t>(h_kv) * p.ks_head_stride +
                                static_cast<int64_t>(bip) * 4;
                if(pp>=1048576) {
                    int64_t sideIdx=static_cast<int64_t>(pp-1048576)*256+h_kv*128+bip*4;
                    AscendC::DataCopyPad(ksScratchUb[cur_soff],hotScale[sideIdx],ksCp,ksPad);
                } else AscendC::DataCopyPad(ksScratchUb[cur_soff],gKeyScales[ksSrc],ksCp,ksPad);
                cur_soff += ((nb * 4 + 7) & (~7));
            }
            int64_t bmOff = static_cast<int64_t>(grp) * p.max_union_blocks + static_cast<int64_t>(t) * TILE_BLOCKS;
            AscendC::DataCopy(bmaskUb, gUnionBlkMask[bmOff], TILE_BLOCKS);
            AscendC::DataCopy(bidUb, gUnionBlkId[bmOff], TILE_BLOCKS);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);

        };
        load_sparse_meta(t_begin,0);
        auto run_softmax_tile = [&](int32_t t, uint32_t slot) __aicore__ {
            int32_t pcnt=cached_count;
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);

            if ((t+1)*32>U) {
                for (int32_t u=(U-t*32)*2;u<64;++u) kScaleU64.SetValue(u,0ULL);
            }
            for (int32_t pi = 0; pi < pcnt; ++pi) {
                int64_t pk = aiv_pieces[pi];
                int32_t nb = static_cast<int32_t>((pk >> 8) & 0xFF);
                int32_t us = static_cast<int32_t>(pk & 31);
                int32_t sU64 = aiv_soff[pi] >> 1;
                int32_t dU64 = us * 2;
                if(nb==1){
                    kScaleU64.SetValue(dU64,ksScratchU64.GetValue(sU64));
                    kScaleU64.SetValue(dU64+1,ksScratchU64.GetValue(sU64+1));
                    continue;
                }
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
                    #pragma unroll 8
                    for (uint32_t u = 0; u < TILE_BLOCKS; ++u) {
                        uint16_t m = bmaskUb.GetValue(u);
                        maskU32Ub.SetValue(u32Base + u, ((uint32_t(m)>>g)&1u)*0x01010101u);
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

            // Only reuse the scalar metadata banks after the S->MTE2 fence above.
            // DataCopyPad for scales overlaps vector softmax and Cube PV.
            if(t+1<t_end)load_sparse_meta(t+1,slot^1U);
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
            // A fully masked tile (-1e30) leaves the running max and sum untouched.
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Max(tMaxUb,tMaxUb,maxV,ROWS);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Sub(alphaUb,maxV,tMaxUb,ROWS);
            AscendC::Muls(negMaxUb,tMaxUb,-1.f,ROWS);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Maxs(alphaUb,alphaUb,-80.0f,ROWS);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Exp(alphaUb,alphaUb,ROWS);
            AscendC::Muls(maxV,tMaxUb,1.f,ROWS);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Brcb(negMaxBrcb,negMaxUb,ROWS/8,AscendC::BrcbRepeatParams(1,8));
            auto alphaBrcbSlot=alphaBrcbAll[slot*MAX_ROWS_PER_AIV*8];
            AscendC::Brcb(alphaBrcbSlot,alphaUb,ROWS/8,AscendC::BrcbRepeatParams(1,8));
            AscendC::Mul(sumV,sumV,alphaUb,ROWS);
            AscendC::PipeBarrier<PIPE_V>();
            // Disjoint Add: sF32 (bufA) -> pF32 (bufB)
            AscendC::Add(pF32[0], sF32[0], negMaxBrcb, 64, static_cast<uint8_t>(ROWS),
                         AscendC::BinaryRepeatParams(1, 1, 0, 16, 16, 1));
            AscendC::Add(pF32[64], sF32[64], negMaxBrcb, 64, static_cast<uint8_t>(ROWS),
                         AscendC::BinaryRepeatParams(1, 1, 0, 16, 16, 1));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Exp(pF32, pF32, ROWS * TILE_TOKENS);
            AscendC::PipeBarrier<PIPE_V>();

            // Masked logits are -1e30. Running max initialized at -1e20,
            // including fully masked tiles, so masked entries exponentiate to 0.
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
            AscendC::Add(sumV,sumV,tSumUb,ROWS);
            // bufA (P half) and bufB (P float) are reused by MTE2 in both subsequent paths.
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID3);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
            int64_t pOff = ws_p_core_base + static_cast<int64_t>(slot) * ws_p_slot_elems +
                           static_cast<int64_t>(row_start) * TILE_TOKENS;
            AscendC::DataCopy(gWsP[pOff], pI8, ROWS * TILE_TOKENS);
            AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(FLAG_P_BASE + slot);
            // Ensure pI8 MTE3 finishes before next Softmax overwrites pI8Buf
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);

            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
        };

        auto run_accum_tile = [&](uint32_t slot) __aicore__ {
            AscendC::CrossCoreWaitFlag(FLAG_PV_BASE + slot);
            int64_t oBase = ws_o_core_base + static_cast<int64_t>(slot) * ws_o_slot_elems +
                            static_cast<int64_t>(row_start) * HEAD_DIM;
            auto alphaBrcbSlot = alphaBrcbAll[slot * MAX_ROWS_PER_AIV * 8];
            const bool do_scale = true;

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

        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
        if (sk == 1) {
            for (uint32_t r = 0; r < ROWS; ++r) {
                float denom = sumV.GetValue(r) * 127.0f;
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
                lseOutUb.SetValue(r * 2 + 0, maxV.GetValue(r));
                lseOutUb.SetValue(r * 2 + 1, sumV.GetValue(r));
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID2);
            int32_t msk = (p.max_split_k >= sk) ? p.max_split_k : sk;
            int64_t partBase = ((static_cast<int64_t>(grp) * KV_HEADS + h_kv - prefix) * msk + sp) * M + row_start;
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

extern "C" int rtGetC2cCtrlAddr(uint64_t*, uint32_t*);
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
    const int32_t prefix = (num_groups > 36 && num_groups <= 42) ? 72 : 0;
    const int32_t total_rows = (num_groups * static_cast<int32_t>(KV_HEADS) - prefix) * G * static_cast<int32_t>(Q_PER_KV);
    const int32_t msk = (max_split_k >= split_k) ? max_split_k : split_k;

    for (int32_t item = static_cast<int32_t>(coreIdx); item < total_rows; item += static_cast<int32_t>(coreNum)) {
        int32_t h_in = item % static_cast<int32_t>(Q_PER_KV);
        int32_t rem = item / static_cast<int32_t>(Q_PER_KV);
        int32_t g = rem % G;
        rem /= G;
        int32_t h_kv = rem % static_cast<int32_t>(KV_HEADS);
        int32_t grp = (rem + prefix) / static_cast<int32_t>(KV_HEADS);

        int32_t tid = gGrpToks.GetValue(static_cast<int64_t>(grp) * G + g);
        if (tid < 0) continue;
        int32_t r = g * static_cast<int32_t>(Q_PER_KV) + h_in;

        float g_max = -1.0e30f;
        float sp_max[16];
        float sp_sum[16];
        for (int32_t sp = 0; sp < split_k; ++sp) {
            int64_t idx = ((static_cast<int64_t>(grp) * KV_HEADS + h_kv - prefix) * msk + sp) * M_pad + r;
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
                int64_t idx = ((static_cast<int64_t>(grp) * KV_HEADS + h_kv - prefix) * msk + sp) * M_pad + r;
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


extern "C" int run_prepare(void* stream, void** x, int n, int g, int pages, int gate, float scale, int width,int cap,int kp,int kh,int sp,int sh) {
  if (cap<1 || cap>64 || kp<65536 || kh<32768 || sp<256 || sh<128) return -4;
  for(int i=23;i<=28;i++)if(!x[i])return -4;
  if(width!=512 && width!=515) return -3;
  if ((g!=1 && g!=4) || n<1 || n>64 || pages<1 || pages>1088) return -1;
  int m=g==1?16:32;
  PrepareParamsV13 pp{(uint64_t)x[23],(uint64_t)x[24],(uint64_t)x[28],cap,width,n,g,m,515,pages,2560,3072,80,1,scale,0,0};

#define X(i) reinterpret_cast<uint8_t*>(x[i])
  dqa_prepare<<<(n<=24?24:(n<=42?n:42)),nullptr,stream>>>(X(0),X(1),X(2),X(3),X(4),X(5),pp,
         X(6),X(7),X(12),X(13),X(14),X(15),X(16),X(17));
#undef X
  return 0;
}

extern "C" int run_attn(void* stream, void** x, int n, int g, int pages, int gate, float scale, int width,int cap,int kp,int kh,int sp,int sh) {
  if (cap<1 || cap>64 || kp<65536 || kh<32768 || sp<256 || sh<128) return -4;
  for(int i=23;i<=28;i++)if(!x[i])return -4;
  if(width!=512 && width!=515) return -3;
  if ((g!=1 && g!=4) || n<1 || n>64 || pages<1 || pages>1088) return -1;
  int m=g==1?16:32;
  PrepareParamsV13 pp{(uint64_t)x[23],(uint64_t)x[24],(uint64_t)x[28],cap,width,n,g,m,515,pages,2560,3072,80,1,scale,0,0};
  int sk=(n>36 && n<=42)?(n>40?2:3):(g==4?(n==1?6:n<=4?3:1):1);
  AttnParamsV13 p{n,g,m,2560,3072,80,kp,kh,sp,sh,0,sk,sk,gate};
  if(sk>1) {
    if(!x[29]||!x[30])return -5;
    p.partial_o_addr=(uint64_t)x[29];p.partial_lse_addr=(uint64_t)x[30];
  }
  p.hot_k=(uint64_t)x[25];p.hot_v=(uint64_t)x[26];p.hot_scale=(uint64_t)x[27];
  p.ws_s_addr=(uint64_t)x[19];p.ws_p_addr=(uint64_t)x[20];p.ws_o_addr=(uint64_t)x[21];
  p.gate_bf16_addr=(uint64_t)x[22];
  uint32_t len=0;
  if (rtGetC2cCtrlAddr(&p.ffts_addr,&len) || !p.ffts_addr) return -2;
  uint32_t cores=(sk>1||n>12)?24:n*2;
#define X(i) reinterpret_cast<uint8_t*>(x[i])
  dqa_attn<<<cores,nullptr,stream>>>(X(0),X(1),X(2),X(3),X(4),X(5),pp,
      X(6),X(7),X(8),X(9),X(10),X(11),X(12),X(13),X(14),X(15),X(16),X(17),X(18),p);
  if(sk>1)qsa_v13_splitk_combine_kernel<<<48,nullptr,stream>>>(X(29),X(30),X(12),X(22),X(18),n,g,m,sk,sk,gate);
#undef X
  return 0;
}
