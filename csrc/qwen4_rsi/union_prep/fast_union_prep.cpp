#include "kernel_operator.h"

namespace {
constexpr uint32_t MAX_PAGE_WORDS = 4096;  // covers up to 131,072 physical pages (16 KB UB)
constexpr uint32_t MAX_COL_WORDS  = 256;   // covers up to 8,192 table_cols (1M tokens)
constexpr uint32_t PAGE_SIZE      = 128;
constexpr uint32_t MAX_GROUPS     = 512;
constexpr uint32_t ROW_BATCH      = 8;     // 8 rows x ~515 ints = ~16.5 KB UB burst!
constexpr uint32_t MAX_BATCH_INTS = 4608;  // 8 * 576 ints = 18 KB
constexpr uint32_t TBL_CHUNK      = 1024;  // 4 KB UB burst for block_table
constexpr uint32_t UB_PM_LIMIT    = 32768; // 128 KB UB cache for page_map in compact_dest
} // namespace

struct FastUnionParams {
    int32_t num_pages;
    int32_t num_words;          // ceil(num_pages / 32), rounded up to multiple of 8 (32B aligned)
    int32_t num_rows;           // indices.shape[0]
    int32_t groups;             // indices.shape[1] - 3
    int32_t idx_stride;         // indices.stride(0)
    int32_t num_reqs;           // table.shape[0]
    int32_t table_cols;         // table.shape[1]
    int32_t table_stride;       // table.stride(0)
    int32_t superset_cols;      // active cols when use_superset == 1
    int32_t history_cols;       // active cols when has_history == 1
    int32_t use_superset;       // 1 = mark from table/lengths; 0 = sparse mark from indices
    int32_t has_history;        // 1 = also compute restore_indices from history_lengths
    int32_t num_slots;          // slots.numel()
    int32_t mark_cores;         // number of cores used in sparse_mark (<= 48)
};

// Kernel 1 V2 (Sparse Mode Only, 48 AIV cores):
// Zero GM scalar loads in loops! Batch-DMA 8 rows of indices + 64 req/pos + 1024-int table bursts!
extern "C" __global__ __aicore__ void fast_union_sparse_mark_kernel(
    GM_ADDR indices_gm,
    GM_ADDR positions_gm,
    GM_ADDR lengths_gm,
    GM_ADDR requests_gm,
    GM_ADDR table_gm,
    GM_ADDR partial_bits_gm,
    FastUnionParams p)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    const int32_t coreIdx = static_cast<int32_t>(AscendC::GetBlockIdx());
    const int32_t coreNum = static_cast<int32_t>(AscendC::GetBlockNum());
    if (coreIdx >= p.mark_cores) return;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> usedBuf;  // 16 KB
    AscendC::TBuf<AscendC::TPosition::VECCALC> colBuf;   // 1 KB
    AscendC::TBuf<AscendC::TPosition::VECCALC> idxBuf;   // 18 KB (8 rows burst!)
    AscendC::TBuf<AscendC::TPosition::VECCALC> tblBuf;   // 4 KB (1024 ints burst!)
    AscendC::TBuf<AscendC::TPosition::VECCALC> metaBuf;  // 512 ints = 2 KB (req[64], pos[64])

    pipe.InitBuffer(usedBuf, MAX_PAGE_WORDS * 4);
    pipe.InitBuffer(colBuf,  MAX_COL_WORDS * 4);
    pipe.InitBuffer(idxBuf,  MAX_BATCH_INTS * 4);
    pipe.InitBuffer(tblBuf,  TBL_CHUNK * 4);
    pipe.InitBuffer(metaBuf, 256 * 4);

    auto usedUb = usedBuf.Get<uint32_t>();
    auto colUb  = colBuf.Get<uint32_t>();
    auto idxUb  = idxBuf.Get<int32_t>();
    auto tblUb  = tblBuf.Get<int32_t>();
    auto metaUb = metaBuf.Get<int32_t>();
    auto reqUb  = metaUb[0];
    auto posUb  = metaUb[64];

    AscendC::GlobalTensor<int32_t>  gIdx, gPos, gLen, gReq, gTbl;
    AscendC::GlobalTensor<uint32_t> gPartial;
    gIdx.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(indices_gm));
    gPos.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(positions_gm));
    gLen.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(lengths_gm));
    gReq.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(requests_gm));
    gTbl.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(table_gm));
    gPartial.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(partial_bits_gm));

    AscendC::Duplicate(usedUb, static_cast<uint32_t>(0), p.num_words);
    int32_t col_words = (p.table_cols + 31) / 32;
    if (col_words > static_cast<int32_t>(MAX_COL_WORDS)) col_words = static_cast<int32_t>(MAX_COL_WORDS);
    int32_t col_words_aligned = ((col_words + 7) / 8) * 8;
    AscendC::Duplicate(colUb, static_cast<uint32_t>(0), col_words_aligned);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

    __ubuf__ uint32_t* pUsed = reinterpret_cast<__ubuf__ uint32_t*>(usedUb.GetPhyAddr());
    __ubuf__ uint32_t* pCol  = reinterpret_cast<__ubuf__ uint32_t*>(colUb.GetPhyAddr());
    __ubuf__ int32_t*  pIdx  = reinterpret_cast<__ubuf__ int32_t*>(idxUb.GetPhyAddr());
    __ubuf__ int32_t*  pTbl  = reinterpret_cast<__ubuf__ int32_t*>(tblUb.GetPhyAddr());
    __ubuf__ int32_t*  pReq  = reinterpret_cast<__ubuf__ int32_t*>(reqUb.GetPhyAddr());
    __ubuf__ int32_t*  pPos  = reinterpret_cast<__ubuf__ int32_t*>(posUb.GetPhyAddr());

    AscendC::DataCopyPadExtParams<int32_t> pad0{false, 0, 0, 0};

    auto flush_req_cols = [&](int32_t req_id) __aicore__ {
        if (req_id < 0 || req_id >= p.num_reqs) return;
        int64_t row_base = static_cast<int64_t>(req_id) * p.table_stride;
        for (int32_t c0 = 0; c0 < p.table_cols; c0 += static_cast<int32_t>(TBL_CHUNK)) {
            int32_t cn = p.table_cols - c0;
            if (cn > static_cast<int32_t>(TBL_CHUNK)) cn = static_cast<int32_t>(TBL_CHUNK);
            int32_t w_start = c0 >> 5;
            int32_t w_end   = (c0 + cn + 31) >> 5;
            bool any_bit = false;
            for (int32_t w = w_start; w < w_end; ++w) {
                if (pCol[w] != 0) { any_bit = true; break; }
            }
            if (!any_bit) continue;

            if (cn % 8 == 0) {
                AscendC::DataCopy(tblUb, gTbl[row_base + c0], cn);
            } else {
                AscendC::DataCopyExtParams ext{1, static_cast<uint32_t>(cn * 4), 0, 0, 0};
                AscendC::DataCopyPad(tblUb, gTbl[row_base + c0], ext, pad0);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);

            for (int32_t w = w_start; w < w_end; ++w) {
                uint32_t bits = pCol[w];
                if (bits == 0) continue;
                pCol[w] = 0;
                while (bits) {
                    uint32_t b = static_cast<uint32_t>(__builtin_ctz(bits));
                    bits &= (bits - 1);
                    int32_t local_c = ((w << 5) + static_cast<int32_t>(b)) - c0;
                    if (local_c >= 0 && local_c < cn) {
                        int32_t pg = pTbl[local_c];
                        if (static_cast<uint32_t>(pg) < static_cast<uint32_t>(p.num_pages)) {
                            pUsed[pg >> 5] |= (1u << (pg & 31));
                        }
                    }
                }
            }
            AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID1);
        }
    };

    int32_t chunk = (p.num_rows + coreNum - 1) / coreNum;
    int32_t r_start = coreIdx * chunk;
    int32_t r_end   = r_start + chunk;
    if (r_end > p.num_rows) r_end = p.num_rows;

    const bool can_burst_rows = (p.idx_stride <= 576);
    int32_t cur_req = -1;
    int32_t cur_len = 0;

    for (int32_t m0 = r_start; m0 < r_end; m0 += 64) {
        int32_t mn = r_end - m0;
        if (mn > 64) mn = 64;
        if (mn % 8 == 0) {
            AscendC::DataCopy(reqUb, gReq[m0], mn);
            AscendC::DataCopy(posUb, gPos[m0], mn);
        } else {
            AscendC::DataCopyExtParams ext{1, static_cast<uint32_t>(mn * 4), 0, 0, 0};
            AscendC::DataCopyPad(reqUb, gReq[m0], ext, pad0);
            AscendC::DataCopyPad(posUb, gPos[m0], ext, pad0);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);

        for (int32_t bi = 0; bi < mn; bi += static_cast<int32_t>(ROW_BATCH)) {
            int32_t bn = mn - bi;
            if (bn > static_cast<int32_t>(ROW_BATCH)) bn = static_cast<int32_t>(ROW_BATCH);
            int32_t row0 = m0 + bi;

            // Burst-load bn rows of indices in ONE single DataCopyPad!
            if (p.groups > 0 && can_burst_rows) {
                int32_t total_ints = (bn - 1) * p.idx_stride + p.groups;
                AscendC::DataCopyExtParams ext{1, static_cast<uint32_t>(total_ints * 4), 0, 0, 0};
                AscendC::DataCopyPad(idxUb, gIdx[static_cast<int64_t>(row0) * p.idx_stride], ext, pad0);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);
            }

            for (int32_t k = 0; k < bn; ++k) {
                int32_t req = pReq[bi + k];
                int32_t pos = pPos[bi + k];
                if (req < 0 || req >= p.num_reqs || pos < 0) continue;

                if (req != cur_req) {
                    if (cur_req >= 0) flush_req_cols(cur_req);
                    cur_req = req;
                    cur_len = gLen.GetValue(req);
                }
                int32_t visible = (pos + 1 < cur_len) ? (pos + 1) : cur_len;
                if (visible <= 0) continue;

                int32_t max_grp = visible >> 2;
                if (max_grp > 0 && p.groups > 0) {
                    __ubuf__ int32_t* rowPtr = nullptr;
                    if (can_burst_rows) {
                        rowPtr = pIdx + k * p.idx_stride;
                    } else {
                        AscendC::DataCopyExtParams ext{1, static_cast<uint32_t>(p.groups * 4), 0, 0, 0};
                        AscendC::DataCopyPad(idxUb, gIdx[static_cast<int64_t>(row0 + k) * p.idx_stride], ext, pad0);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);
                        rowPtr = pIdx;
                    }
                    const uint32_t u_max_grp = static_cast<uint32_t>(max_grp);
                    const int32_t tcols = p.table_cols;
                    for (int32_t g = 0; g < p.groups; ++g) {
                        int32_t grp = rowPtr[g];
                        if (static_cast<uint32_t>(grp) < u_max_grp) {
                            int32_t col = grp >> 5;
                            if (col < tcols) {
                                pCol[col >> 5] |= (1u << (col & 31));
                            }
                        }
                    }
                }

                if ((visible & 3) != 0) {
                    int32_t tcol = visible >> 7;
                    if (tcol < p.table_cols) {
                        pCol[tcol >> 5] |= (1u << (tcol & 31));
                    }
                }
            }
            AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID2);
        }
        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
    }
    if (cur_req >= 0) flush_req_cols(cur_req);

    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
    AscendC::DataCopy(gPartial[static_cast<int64_t>(coreIdx) * p.num_words], usedUb, p.num_words);
#endif
}

// Kernel 2 V2 (1 AIV core):
// Burst-DMA table rows (1024 ints/burst!) into UB -> ZERO GM scalar loop in superset/history!
extern "C" __global__ __aicore__ void fast_union_reduce_compact_kernel(
    GM_ADDR table_gm,
    GM_ADDR lengths_gm,
    GM_ADDR history_len_gm,
    GM_ADDR partial_bits_gm,
    GM_ADDR page_map_out_gm,
    GM_ADDR pages_out_gm,
    GM_ADDR restore_out_gm,
    GM_ADDR counts_out_gm,
    FastUnionParams p)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    if (AscendC::GetBlockIdx() != 0) return;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> usedBuf;   // 16 KB
    AscendC::TBuf<AscendC::TPosition::VECCALC> histBuf;   // 16 KB
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpBuf;    // 16 KB (also tblBuf up to 4096 ints!)
    AscendC::TBuf<AscendC::TPosition::VECCALC> pmBuf;     // 1024 int32 = 4 KB (4x larger burst!)
    AscendC::TBuf<AscendC::TPosition::VECCALC> pgBuf;     // 256 int64 = 2 KB
    AscendC::TBuf<AscendC::TPosition::VECCALC> rstBuf;    // 256 int32 = 1 KB
    AscendC::TBuf<AscendC::TPosition::VECCALC> cntBuf;    // 8 int32 = 32 B

    pipe.InitBuffer(usedBuf, MAX_PAGE_WORDS * 4);
    pipe.InitBuffer(histBuf, MAX_PAGE_WORDS * 4);
    pipe.InitBuffer(tmpBuf,  MAX_PAGE_WORDS * 4);
    pipe.InitBuffer(pmBuf,   1024 * 4);
    pipe.InitBuffer(pgBuf,   2048 * 8);
    pipe.InitBuffer(rstBuf,  2048 * 4);
    pipe.InitBuffer(cntBuf,  8 * 4);

    auto usedUb = usedBuf.Get<uint32_t>();
    auto histUb = histBuf.Get<uint32_t>();
    auto tmpUb  = tmpBuf.Get<uint32_t>();
    auto tblUb  = tmpBuf.Get<int32_t>();
    auto pmUb   = pmBuf.Get<int32_t>();
    auto pgUb   = pgBuf.Get<int64_t>();
    auto rstUb  = rstBuf.Get<int32_t>();
    auto cntUb  = cntBuf.Get<int32_t>();

    AscendC::GlobalTensor<int32_t>  gTbl, gLen, gHLen, gPageMap, gRestore, gCounts;
    AscendC::GlobalTensor<int64_t>  gPages;
    AscendC::GlobalTensor<uint32_t> gPartial;

    gTbl.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(table_gm));
    gLen.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(lengths_gm));
    gHLen.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(history_len_gm));
    gPartial.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(partial_bits_gm));
    gPageMap.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(page_map_out_gm));
    gPages.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(pages_out_gm));
    gRestore.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(restore_out_gm));
    gCounts.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(counts_out_gm));

    AscendC::Duplicate(usedUb, static_cast<uint32_t>(0), p.num_words);
    if (p.has_history) {
        AscendC::Duplicate(histUb, static_cast<uint32_t>(0), p.num_words);
    }
    AscendC::PipeBarrier<PIPE_V>();

    if (!p.use_superset && p.mark_cores > 0) {
        const int32_t num_u16 = p.num_words * 2;
        auto usedU16 = usedUb.ReinterpretCast<uint16_t>();
        auto tmpU16  = tmpUb.ReinterpretCast<uint16_t>();
        for (int32_t c = 0; c < p.mark_cores; ++c) {
            AscendC::DataCopy(tmpUb, gPartial[static_cast<int64_t>(c) * p.num_words], p.num_words);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::Or(usedU16, usedU16, tmpU16, num_u16);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        }
    }

    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

    __ubuf__ uint32_t* pUsed = reinterpret_cast<__ubuf__ uint32_t*>(usedUb.GetPhyAddr());
    __ubuf__ uint32_t* pHist = reinterpret_cast<__ubuf__ uint32_t*>(histUb.GetPhyAddr());
    __ubuf__ int32_t*  pTbl  = reinterpret_cast<__ubuf__ int32_t*>(tblUb.GetPhyAddr());
    __ubuf__ int32_t*  pPm   = reinterpret_cast<__ubuf__ int32_t*>(pmUb.GetPhyAddr());
    __ubuf__ int64_t*  pPg   = reinterpret_cast<__ubuf__ int64_t*>(pgUb.GetPhyAddr());
    __ubuf__ int32_t*  pRst  = reinterpret_cast<__ubuf__ int32_t*>(rstUb.GetPhyAddr());
    __ubuf__ int32_t*  pCnt  = reinterpret_cast<__ubuf__ int32_t*>(cntUb.GetPhyAddr());

    AscendC::DataCopyPadExtParams<int32_t> pad0{false, 0, 0, 0};
    const uint32_t u_num_pages = static_cast<uint32_t>(p.num_pages);

    // Burst-DMA helper: mark both superset and/or history in ONE single pass over table[r]!
    if (p.use_superset || p.has_history) {
        for (int32_t r = 0; r < p.num_reqs; ++r) {
            int32_t u_cols = 0;
            if (p.use_superset) {
                int32_t len = gLen.GetValue(r);
                if (len > 0) {
                    u_cols = (len + static_cast<int32_t>(PAGE_SIZE) - 1) / static_cast<int32_t>(PAGE_SIZE);
                    if (u_cols > p.superset_cols) u_cols = p.superset_cols;
                }
            }
            int32_t h_cols = 0;
            if (p.has_history) {
                int32_t hlen = gHLen.GetValue(r);
                if (hlen > 0) {
                    h_cols = (hlen + static_cast<int32_t>(PAGE_SIZE) - 1) / static_cast<int32_t>(PAGE_SIZE);
                    if (h_cols > p.history_cols) h_cols = p.history_cols;
                }
            }
            int32_t max_c = (u_cols > h_cols) ? u_cols : h_cols;
            if (max_c <= 0) continue;

            int64_t rbase = static_cast<int64_t>(r) * p.table_stride;
            for (int32_t c0 = 0; c0 < max_c; c0 += static_cast<int32_t>(MAX_PAGE_WORDS)) {
                int32_t cn = max_c - c0;
                if (cn > static_cast<int32_t>(MAX_PAGE_WORDS)) cn = static_cast<int32_t>(MAX_PAGE_WORDS);
                if (cn % 8 == 0) {
                    AscendC::DataCopy(tblUb, gTbl[rbase + c0], cn);
                } else {
                    AscendC::DataCopyExtParams ext{1, static_cast<uint32_t>(cn * 4), 0, 0, 0};
                    AscendC::DataCopyPad(tblUb, gTbl[rbase + c0], ext, pad0);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);

                if (p.use_superset && c0 < u_cols) {
                    int32_t u_lim = u_cols - c0;
                    if (u_lim > cn) u_lim = cn;
                    for (int32_t i = 0; i < u_lim; ++i) {
                        int32_t pg = pTbl[i];
                        if (static_cast<uint32_t>(pg) < u_num_pages) {
                            pUsed[pg >> 5] |= (1u << (pg & 31));
                        }
                    }
                }
                if (p.has_history && c0 < h_cols) {
                    int32_t h_lim = h_cols - c0;
                    if (h_lim > cn) h_lim = cn;
                    for (int32_t i = 0; i < h_lim; ++i) {
                        int32_t pg = pTbl[i];
                        if (static_cast<uint32_t>(pg) < u_num_pages) {
                            pHist[pg >> 5] |= (1u << (pg & 31));
                        }
                    }
                }
                AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID1);
            }
        }
    }

    // Scan usedUb in 1024-page blocks (4x fewer MTE3 stalls!)
    int32_t count = 0;
    int32_t rcount = 0;
    int32_t pg_buf_cnt = 0;
    int32_t pg_out_base = 0;
    int32_t rst_buf_cnt = 0;
    int32_t rst_out_base = 0;

    auto flush_pg_buf = [&]() __aicore__ {
        if (pg_buf_cnt == 0) return;
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
        if (pg_buf_cnt % 4 == 0) {
            AscendC::DataCopy(gPages[pg_out_base], pgUb, pg_buf_cnt);
        } else {
            AscendC::DataCopyExtParams ext{1, static_cast<uint32_t>(pg_buf_cnt * 8), 0, 0, 0};
            AscendC::DataCopyPad(gPages[pg_out_base], pgUb, ext);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID1);
        pg_out_base += pg_buf_cnt;
        pg_buf_cnt = 0;
    };

    auto flush_rst_buf = [&]() __aicore__ {
        if (rst_buf_cnt == 0) return;
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID2);
        if (rst_buf_cnt % 8 == 0) {
            AscendC::DataCopy(gRestore[rst_out_base], rstUb, rst_buf_cnt);
        } else {
            AscendC::DataCopyExtParams ext{1, static_cast<uint32_t>(rst_buf_cnt * 4), 0, 0, 0};
            AscendC::DataCopyPad(gRestore[rst_out_base], rstUb, ext);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID2);
        rst_out_base += rst_buf_cnt;
        rst_buf_cnt = 0;
    };

    for (int32_t base = 0; base < p.num_pages; base += 1024) {
        int32_t block_len = p.num_pages - base;
        if (block_len > 1024) block_len = 1024;

        AscendC::Duplicate(pmUb, static_cast<int32_t>(-1), 1024);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID3);

        int32_t w0 = base >> 5;
        int32_t nw = (block_len + 31) >> 5;
        for (int32_t wi = 0; wi < nw; ++wi) {
            uint32_t u = pUsed[w0 + wi];
            if (u == 0) continue;
            uint32_t h = p.has_history ? (pHist[w0 + wi] & u) : 0u;
            int32_t local_base = wi << 5;
            while (u) {
                uint32_t b = static_cast<uint32_t>(__builtin_ctz(u));
                u &= (u - 1);
                int32_t lp = local_base + static_cast<int32_t>(b);
                if (lp >= block_len) break;
                int32_t phys = base + lp;
                int32_t compact = count++;
                pPm[lp] = compact;
                pPg[pg_buf_cnt++] = static_cast<int64_t>(phys);
                if (pg_buf_cnt == 2048) flush_pg_buf();
                if ((h & (1u << b)) != 0u) {
                    pRst[rst_buf_cnt++] = compact;
                    rcount++;
                    if (rst_buf_cnt == 2048) flush_rst_buf();
                }
            }
        }

        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID3);
        if (block_len % 8 == 0) {
            AscendC::DataCopy(gPageMap[base], pmUb, block_len);
        } else {
            AscendC::DataCopyExtParams ext{1, static_cast<uint32_t>(block_len * 4), 0, 0, 0};
            AscendC::DataCopyPad(gPageMap[base], pmUb, ext);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID3);
    }

    flush_pg_buf();
    flush_rst_buf();

    pCnt[0] = count;
    pCnt[1] = rcount;
    for (int32_t i = 2; i < 8; ++i) pCnt[i] = 0;
    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
    AscendC::DataCopy(gCounts, cntUb, 8);
#endif
}

// Kernel 3 V2 (48 AIV cores): UB-cached page_map lookup when num_pages <= 32,768!
extern "C" __global__ __aicore__ void fast_union_compact_dest_kernel(
    GM_ADDR slots_gm,
    GM_ADDR page_map_gm,
    GM_ADDR dest_out_gm,
    FastUnionParams p)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    if (p.num_slots <= 0) return;

    const int32_t coreIdx = static_cast<int32_t>(AscendC::GetBlockIdx());
    const int32_t coreNum = static_cast<int32_t>(AscendC::GetBlockNum());
    int32_t raw_chunk = (p.num_slots + coreNum - 1) / coreNum;
    int32_t chunk = (p.num_slots >= 4) ? (((raw_chunk + 3) / 4) * 4) : raw_chunk;
    int32_t s_start = coreIdx * chunk;
    int32_t s_end   = s_start + chunk;
    if (s_end > p.num_slots) s_end = p.num_slots;
    if (s_start >= s_end) return;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> slotBuf; // 256 int64 = 2 KB
    AscendC::TBuf<AscendC::TPosition::VECCALC> dstBuf;  // 256 int64 = 2 KB
    AscendC::TBuf<AscendC::TPosition::VECCALC> pmCacheBuf; // up to 32768 int32 = 128 KB
    pipe.InitBuffer(slotBuf, 256 * 8);
    pipe.InitBuffer(dstBuf,  256 * 8);
    const bool use_ub_pm = (p.num_pages <= static_cast<int32_t>(UB_PM_LIMIT));
    pipe.InitBuffer(pmCacheBuf, use_ub_pm ? (((p.num_pages + 7) / 8) * 8 * 4) : 32);

    auto slotUb    = slotBuf.Get<int64_t>();
    auto dstUb     = dstBuf.Get<int64_t>();
    auto pmCacheUb = pmCacheBuf.Get<int32_t>();

    AscendC::GlobalTensor<int64_t> gSlots, gDest;
    AscendC::GlobalTensor<int32_t> gPm;
    gSlots.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(slots_gm));
    gPm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(page_map_gm));
    gDest.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(dest_out_gm));

    if (use_ub_pm) {
        if (p.num_pages % 8 == 0) {
            AscendC::DataCopy(pmCacheUb, gPm, p.num_pages);
        } else {
            AscendC::DataCopyExtParams ext{1, static_cast<uint32_t>(p.num_pages * 4), 0, 0, 0};
            AscendC::DataCopyPadExtParams<int32_t> pad0{false, 0, 0, 0};
            AscendC::DataCopyPad(pmCacheUb, gPm, ext, pad0);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID1);
    }

    __ubuf__ int64_t* pSlot = reinterpret_cast<__ubuf__ int64_t*>(slotUb.GetPhyAddr());
    __ubuf__ int64_t* pDst  = reinterpret_cast<__ubuf__ int64_t*>(dstUb.GetPhyAddr());
    __ubuf__ int32_t* pPmUb = reinterpret_cast<__ubuf__ int32_t*>(pmCacheUb.GetPhyAddr());

    const int64_t max_slot = static_cast<int64_t>(p.num_pages) * static_cast<int64_t>(PAGE_SIZE);

    for (int32_t base = s_start; base < s_end; base += 256) {
        int32_t n = s_end - base;
        if (n > 256) n = 256;
        if (n % 4 == 0) {
            AscendC::DataCopy(slotUb, gSlots[base], n);
        } else {
            AscendC::DataCopyExtParams ext{1, static_cast<uint32_t>(n * 8), 0, 0, 0};
            AscendC::DataCopyPadExtParams<int64_t> pad{false, 0, 0, 0};
            AscendC::DataCopyPad(slotUb, gSlots[base], ext, pad);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);

        if (use_ub_pm) {
            for (int32_t i = 0; i < n; ++i) {
                int64_t sl = pSlot[i];
                if (sl >= 0 && sl < max_slot) {
                    int32_t mp = pPmUb[sl >> 7];
                    pDst[i] = (mp >= 0) ? (static_cast<int64_t>(mp) * 128 + (sl & 127)) : -1;
                } else {
                    pDst[i] = -1;
                }
            }
        } else {
            for (int32_t i = 0; i < n; ++i) {
                int64_t sl = pSlot[i];
                if (sl >= 0 && sl < max_slot) {
                    int32_t mp = gPm.GetValue(sl >> 7);
                    pDst[i] = (mp >= 0) ? (static_cast<int64_t>(mp) * 128 + (sl & 127)) : -1;
                } else {
                    pDst[i] = -1;
                }
            }
        }

        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        if (n % 4 == 0) {
            AscendC::DataCopy(gDest[base], dstUb, n);
        } else {
            AscendC::DataCopyExtParams ext{1, static_cast<uint32_t>(n * 8), 0, 0, 0};
            AscendC::DataCopyPad(gDest[base], dstUb, ext);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
    }
#endif
}

extern "C" void launch_fast_union_prep(
    void* indices, void* positions, void* lengths, void* requests, void* table,
    void* history_lengths, void* slots,
    void* partial_bits, void* page_map_out, void* pages_out, void* restore_out,
    void* counts_out, void* dest_out,
    const FastUnionParams& p,
    void* stream)
{
    if (!p.use_superset && p.num_rows > 0 && p.groups > 0) {
        fast_union_sparse_mark_kernel<<<static_cast<uint32_t>(p.mark_cores), nullptr, stream>>>(
            (GM_ADDR)indices,
            (GM_ADDR)positions,
            (GM_ADDR)lengths,
            (GM_ADDR)requests,
            (GM_ADDR)table,
            (GM_ADDR)partial_bits,
            p);
    }
    fast_union_reduce_compact_kernel<<<1, nullptr, stream>>>(
        (GM_ADDR)table,
        (GM_ADDR)lengths,
        (GM_ADDR)history_lengths,
        (GM_ADDR)partial_bits,
        (GM_ADDR)page_map_out,
        (GM_ADDR)pages_out,
        (GM_ADDR)restore_out,
        (GM_ADDR)counts_out,
        p);
    if (p.num_slots > 0) {
        uint32_t d_cores = static_cast<uint32_t>(p.num_slots < 48 ? p.num_slots : 48);
        fast_union_compact_dest_kernel<<<d_cores, nullptr, stream>>>(
            (GM_ADDR)slots,
            (GM_ADDR)page_map_out,
            (GM_ADDR)dest_out,
            p);
    }
}
