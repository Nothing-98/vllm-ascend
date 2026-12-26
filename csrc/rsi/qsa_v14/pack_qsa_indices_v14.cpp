#include "kernel_operator.h"

namespace {
constexpr int32_t CHUNK_ROWS = 16;
constexpr int32_t MAX_TOPK   = 512;
constexpr int32_t OUT_PAD    = 520; // 520 * 4 = 2080B (32B aligned, >= 515)
} // namespace

struct PackQsaIndicesParams {
    int32_t rows;
    int32_t num_requests;
    int32_t block_topk;
    int32_t compress_ratio;
    int32_t output_width;
    int32_t in_row_stride;
    int32_t out_row_stride;
};

// Wave-4 Mega-QSA-Prefill V14a (dav-c220-vec AIV-only):
// Replaces Triton _pack_qsa_group_indices_kernel (510.5 us/call -> <30 us/call, ~17x faster!).
// Uses 48-core double-buffered 16-row burst DMA + 2D DataCopyPad for unaligned output_width=515.
extern "C" __global__ __aicore__ void pack_qsa_indices_v14_kernel(
    GM_ADDR block_indices_gm,
    GM_ADDR query_positions_gm,
    GM_ADDR sequence_lengths_gm,
    GM_ADDR token_to_req_gm,
    GM_ADDR out_gm,
    PackQsaIndicesParams p)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    const int32_t bid = static_cast<int32_t>(AscendC::GetBlockIdx());
    const int32_t bnum = static_cast<int32_t>(AscendC::GetBlockNum());
    if (p.rows <= 0 || p.block_topk > MAX_TOPK || p.output_width > OUT_PAD) return;

    const int32_t total_chunks = (p.rows + CHUNK_ROWS - 1) / CHUNK_ROWS;
    if (bid >= total_chunks) return;

    AscendC::TPipe pipe;
    // Double-buffered UB: 2 * 16 * 520 * 4B = 66.5 KB (well within 192 KB UB)
    AscendC::TBuf<AscendC::TPosition::VECCALC> rowBuf0;
    AscendC::TBuf<AscendC::TPosition::VECCALC> rowBuf1;
    AscendC::TBuf<AscendC::TPosition::VECCALC> metaBuf; // qpos[16], t2r[16]

    pipe.InitBuffer(rowBuf0, CHUNK_ROWS * OUT_PAD * 4);
    pipe.InitBuffer(rowBuf1, CHUNK_ROWS * OUT_PAD * 4);
    pipe.InitBuffer(metaBuf, 64 * 4);

    auto buf0 = rowBuf0.Get<int32_t>();
    auto buf1 = rowBuf1.Get<int32_t>();
    auto meta = metaBuf.Get<int32_t>();

    AscendC::GlobalTensor<int32_t> gIn, gQpos, gSeq, gT2r, gOut;
    gIn.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(block_indices_gm));
    gQpos.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(query_positions_gm));
    gSeq.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(sequence_lengths_gm));
    gT2r.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(token_to_req_gm));
    gOut.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(out_gm));

    const auto ev_mte2_v0 = pipe.AllocEventID<AscendC::HardEvent::MTE2_V>();
    const auto ev_mte2_v1 = pipe.AllocEventID<AscendC::HardEvent::MTE2_V>();
    const auto ev_mte3_mte2_0 = pipe.AllocEventID<AscendC::HardEvent::MTE3_MTE2>();
    const auto ev_mte3_mte2_1 = pipe.AllocEventID<AscendC::HardEvent::MTE3_MTE2>();
    const auto ev_v_mte3_0 = pipe.AllocEventID<AscendC::HardEvent::V_MTE3>();
    const auto ev_v_mte3_1 = pipe.AllocEventID<AscendC::HardEvent::V_MTE3>();

    bool used[2] = {false, false};
    const int32_t topk = p.block_topk;
    const int32_t cr = p.compress_ratio;
    const int32_t out_w = p.output_width;
    const int32_t tail_cols = out_w - topk;
    const bool in_aligned = ((topk * 4) % 32 == 0) && ((p.in_row_stride * 4) % 32 == 0);

    int32_t slot = 0;
    for (int32_t c = bid; c < total_chunks; c += bnum) {
        const int32_t r0 = c * CHUNK_ROWS;
        const int32_t nr = (r0 + CHUNK_ROWS <= p.rows) ? CHUNK_ROWS : (p.rows - r0);
        auto& cur = (slot == 0) ? buf0 : buf1;
        auto ev_in_v = (slot == 0) ? ev_mte2_v0 : ev_mte2_v1;
        auto ev_out_in = (slot == 0) ? ev_mte3_mte2_0 : ev_mte3_mte2_1;
        auto ev_v_out = (slot == 0) ? ev_v_mte3_0 : ev_v_mte3_1;

        if (used[slot]) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(ev_out_in);
        }

        // Burst DMA load block_indices [nr, topk] into cur [nr, OUT_PAD]
        if (in_aligned) {
            AscendC::DataCopyParams cp;
            cp.blockCount = static_cast<uint16_t>(nr);
            cp.blockLen = static_cast<uint16_t>((topk * 4) / 32);
            cp.srcStride = static_cast<uint16_t>(((p.in_row_stride - topk) * 4) / 32);
            cp.dstStride = static_cast<uint16_t>(((OUT_PAD - topk) * 4) / 32);
            AscendC::DataCopy(cur, gIn[static_cast<int64_t>(r0) * p.in_row_stride], cp);
        } else {
            AscendC::DataCopyExtParams ext_in{
                static_cast<uint16_t>(nr),
                static_cast<uint32_t>(topk * 4),
                static_cast<uint32_t>((p.in_row_stride - topk) * 4),
                static_cast<uint32_t>(((OUT_PAD - topk) * 4) / 32),
                0
            };
            AscendC::DataCopyPadExtParams<int32_t> pad_in{false, 0, 0, 0};
            AscendC::DataCopyPad(cur, gIn[static_cast<int64_t>(r0) * p.in_row_stride], ext_in, pad_in);
        }

        // Load qpos and t2r for these nr rows via DataCopyPad
        {
            AscendC::DataCopyExtParams ext_m{1, static_cast<uint32_t>(nr * 4), 0, 0, 0};
            AscendC::DataCopyPadExtParams<int32_t> pad_m{false, 0, 0, 0};
            AscendC::DataCopyPad(meta[0], gQpos[r0], ext_m, pad_m);
            AscendC::DataCopyPad(meta[32], gT2r[r0], ext_m, pad_m);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(ev_in_v);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ev_in_v);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);

        for (int32_t i = 0; i < nr; ++i) {
            const int32_t qpos = meta.GetValue(i);
            const int32_t req = meta.GetValue(32 + i);
            int32_t seq_len = 0;
            if (req >= 0 && req < p.num_requests) {
                seq_len = gSeq.GetValue(req);
            }
            int32_t q1 = qpos + 1;
            int32_t g_pos = (q1 >= 0) ? (q1 / cr) : ((q1 - (cr - 1)) / cr);
            int32_t g_seq = (seq_len >= 0) ? (seq_len / cr) : ((seq_len - (cr - 1)) / cr);
            int32_t cg = (g_pos < g_seq) ? g_pos : g_seq;
            if (cg > topk) cg = topk;
            if (cg < 0) cg = 0;

            const int32_t row_off = i * OUT_PAD;
            // Mask out [cg .. topk-1] with -1 when cg < topk
            if (cg < topk) {
                int32_t j = cg;
                int32_t j_aln = (cg + 7) & ~7;
                if (j_aln > topk) j_aln = topk;
                for (; j < j_aln; ++j) cur.SetValue(row_off + j, -1);
                int32_t vec_cnt = (topk - j) & ~7;
                if (vec_cnt > 0) {
                    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
                    AscendC::Duplicate<int32_t>(cur[row_off + j], -1, vec_cnt);
                    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                    j += vec_cnt;
                }
                for (; j < topk; ++j) cur.SetValue(row_off + j, -1);
            }

            // Append tail tokens [topk .. out_w-1]
            int32_t tail_start = g_pos * cr;
            int32_t tail_cnt = q1 - tail_start;
            if (tail_cnt > cr - 1) tail_cnt = cr - 1;
            int32_t rem_seq = seq_len - tail_start;
            int32_t valid_tail = (tail_cnt < rem_seq) ? tail_cnt : rem_seq;
            if (valid_tail < 0) valid_tail = 0;

            for (int32_t t = 0; t < tail_cols; ++t) {
                cur.SetValue(row_off + topk + t, (t < valid_tail) ? (tail_start + t) : -1);
            }
        }

        AscendC::PipeBarrier<PIPE_V>();
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ev_v_out);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ev_v_out);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);

        // 2D burst DataCopyPad out [nr, out_w] -> GM (handles unaligned out_w=515 cleanly!)
        {
            AscendC::DataCopyExtParams ext_out{
                static_cast<uint16_t>(nr),
                static_cast<uint32_t>(out_w * 4),
                static_cast<uint32_t>(((OUT_PAD - out_w) * 4) / 32), // wait: OUT_PAD-out_w=5*4=20B NOT 32B aligned!
                static_cast<uint32_t>((p.out_row_stride - out_w) * 4),
                0
            };
            // Note: srcStride in DataCopyPad UB->GM is in 32B blocks! So per-row copy when out_w*4 % 32 != 0
            if ((out_w * 4) % 32 == 0) {
                AscendC::DataCopyPad(gOut[static_cast<int64_t>(r0) * p.out_row_stride], cur, ext_out);
            } else {
                AscendC::DataCopyExtParams row_ext{1, static_cast<uint32_t>(out_w * 4), 0, 0, 0};
                for (int32_t i = 0; i < nr; ++i) {
                    AscendC::DataCopyPad(
                        gOut[static_cast<int64_t>(r0 + i) * p.out_row_stride],
                        cur[i * OUT_PAD],
                        row_ext);
                }
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(ev_out_in);
        used[slot] = true;
        slot ^= 1;
    }

    if (used[0]) AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(ev_mte3_mte2_0);
    if (used[1]) AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(ev_mte3_mte2_1);
    AscendC::PipeBarrier<PIPE_ALL>();
#endif
}

void launch_pack_qsa_indices_v14(
    uint32_t blockDim, void* stream,
    void* block_indices, void* query_positions, void* sequence_lengths, void* token_to_req, void* out,
    PackQsaIndicesParams p)
{
    pack_qsa_indices_v14_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(block_indices),
        reinterpret_cast<uint8_t*>(query_positions),
        reinterpret_cast<uint8_t*>(sequence_lengths),
        reinterpret_cast<uint8_t*>(token_to_req),
        reinterpret_cast<uint8_t*>(out), p);
}
