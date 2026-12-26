#include "kernel_operator.h"

namespace {
constexpr uint32_t MAX_SEQ_BLOCKS_ALIGNED = 34816;
constexpr uint32_t PRESENT_WORDS = 544;
constexpr uint32_t MAX_PAGES_ALIGNED = 1088;
constexpr uint32_t BLK_TOKENS = 4;
constexpr uint32_t PAGE_BLOCKS = 32;
constexpr uint32_t TILE_BLOCKS = 32;
constexpr uint32_t HEAD_DIM = 256;
constexpr uint32_t KV_HEADS = 2;
constexpr uint32_t Q_PER_KV = 8;
constexpr uint32_t MAX_G = 16;
constexpr uint32_t META_STRIDE = 32;      // 32 int32s (128B): [0..7] header, [8..23] tok_lim[0..15]
constexpr uint32_t UB_MAX_U = 2560;       // 2560 blocks = 80 tiles = 10,240 tokens union cap
constexpr uint32_t UB_MAX_PIECES = 3072;  // 24 KB UB
constexpr float Q_SCALE_EPS = 1.1920928955078125e-7f;
} // namespace

struct PrepareParamsV13 {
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
extern "C" __global__ __aicore__ void qsa_v13_prepare_kernel(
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
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    AscendC::TPipe pipe;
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
                AscendC::DataCopy(btUb, gBT[static_cast<int64_t>(req_id) * p.max_pages_per_req], bt_copy_elems);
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
            int64_t cOff = static_cast<int64_t>(tok_ids[g_idx]) * p.topk_blocks;
            auto dst = idxAll[slot * 520];
            if ((p.topk_blocks & 7) == 0) {
                AscendC::DataCopy(dst, gCompact[cOff], p.topk_blocks);
            } else {
                AscendC::DataCopyExtParams cpIdx{1, static_cast<uint32_t>(p.topk_blocks * 4), 0, 0, 0};
                AscendC::DataCopyPadExtParams<int32_t> padIdx{false, 0, 0, 0};
                AscendC::DataCopyPad(dst, gCompact[cOff], cpIdx, padIdx);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0 + slot);
        };

        // Helper: compute exact gbsa_input_preparation.py visible & full_groups_end for token g
        auto resolve_visible = [&](int32_t g, __ubuf__ int32_t* pIdx, int32_t& out_visible, int32_t& out_full_groups_end) __aicore__ {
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
            const int32_t max_lw = (max_seq_blks <= 4096) ? 1 : 9;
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
        for (int32_t k = 24; k < static_cast<int32_t>(META_STRIDE); ++k) {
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

void launch_qsa_v13_prepare(
    uint32_t blockDim, void* stream,
    void* q_bf16, void* compact_indices, void* block_table,
    void* token_to_req, void* logical_positions, void* seq_lens,
    void* group_token_ids,
    void* q_int8_out, void* q_scale_out, void* union_meta_out,
    void* piece_info_out, void* tile_piece_range_out,
    void* union_blk_mask_out, void* union_blk_id_out,
    PrepareParamsV13 p)
{
    uint32_t launch_bdim = (p.num_groups > 0) ? 48u : 0u;
    if (launch_bdim == 0) return;
    qsa_v13_prepare_kernel<<<launch_bdim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(q_bf16),
        reinterpret_cast<uint8_t*>(compact_indices),
        reinterpret_cast<uint8_t*>(block_table),
        reinterpret_cast<uint8_t*>(token_to_req),
        reinterpret_cast<uint8_t*>(logical_positions),
        reinterpret_cast<uint8_t*>(seq_lens),
        reinterpret_cast<uint8_t*>(group_token_ids),
        reinterpret_cast<uint8_t*>(q_int8_out),
        reinterpret_cast<uint8_t*>(q_scale_out),
        reinterpret_cast<uint8_t*>(union_meta_out),
        reinterpret_cast<uint8_t*>(piece_info_out),
        reinterpret_cast<uint8_t*>(tile_piece_range_out),
        reinterpret_cast<uint8_t*>(union_blk_mask_out),
        reinterpret_cast<uint8_t*>(union_blk_id_out),
        p);
}
