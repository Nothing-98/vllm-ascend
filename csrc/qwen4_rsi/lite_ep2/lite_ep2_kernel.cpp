#include <cstdint>
#include <cstdio>
#include <cstring>
#include "kernel_operator.h"
#include "acl/acl.h"

namespace {

constexpr int32_t kMaxT = 256;
constexpr int32_t kHidden = 2048;
constexpr int32_t kTopK = 8;
constexpr int32_t kLocalExperts = 128;
constexpr int32_t kRingSlots = 8;
constexpr int32_t kMaxRows = 2 * kMaxT * kTopK;  // 4096
constexpr int32_t kHistChunks = 16;              // 8 local + 8 peer (empirically fastest on dav-c220!)

// Byte offsets inside one RingSlot (512B-isolated flags! 1,614,848 B/slot; 8 slots = 12.92 MB < 16 MB VMM slab)
constexpr uint64_t kOffDispFlag   = 0ULL;                                           // 512 B isolated L2 cacheline
constexpr uint64_t kOffCombFlag   = 512ULL;                                         // 512 B isolated L2 cacheline
constexpr uint64_t kOffRecvActive = 1024ULL;                                        // 1,024 B (int32_t[256])
constexpr uint64_t kOffRecvScale  = kOffRecvActive + 1024ULL;                       // 8,192 B (float[256*8], 32B/tok)
constexpr uint64_t kOffRecvIds    = kOffRecvScale + 8192ULL;                        // 8,192 B (int32_t[256*8])
constexpr uint64_t kOffRecvWts    = kOffRecvIds + 8192ULL;                          // 8,192 B (float[256*8])
constexpr uint64_t kOffRecvQ      = kOffRecvWts + 8192ULL;                          // 524,288 B (int8_t[256*2048])
constexpr uint64_t kOffCombBuf    = kOffRecvQ + 524288ULL;                          // 1,048,576 B (bf16[256*2048])
constexpr uint64_t kSlotStride    = 1614848ULL;                                     // 512B-aligned

// Byte offsets inside local_ws (512B-isolated dev_seq! total < 1.7 MiB inside 2 MiB device tensor)
constexpr uint64_t kWsDevSeq       = 0ULL;                                          // 512 B isolated L2 cacheline
constexpr uint64_t kWsPartialHist  = 512ULL;                                        // 8,192 B (int32_t[16*128])
constexpr uint64_t kWsStartPos     = kWsPartialHist + 8192ULL;                      // 8,192 B (int32_t[16*128])
constexpr uint64_t kWsLocalActive  = kWsStartPos + 8192ULL;                         // 1,024 B (int32_t[256])
constexpr uint64_t kWsLocalScale   = kWsLocalActive + 1024ULL;                      // 8,192 B (float[256*8], 32B/tok)
constexpr uint64_t kWsLocalIds     = kWsLocalScale + 8192ULL;                       // 8,192 B (int32_t[256*8])
constexpr uint64_t kWsLocalWts     = kWsLocalIds + 8192ULL;                         // 8,192 B (float[256*8])
constexpr uint64_t kWsRowForTokK   = kWsLocalWts + 8192ULL;                         // 16,384 B (int32_t[2*256*8])
constexpr uint64_t kWsLocalQ       = kWsRowForTokK + 16384ULL;                      // 524,288 B (int8_t[256*2048])
constexpr uint64_t kWsLocalPartial = kWsLocalQ + 524288ULL;                         // 1,048,576 B (bf16[256*2048])

__aicore__ inline void dcci_line(__gm__ uint64_t* ptr) {
    AscendC::GlobalTensor<uint64_t> gt;
    gt.SetGlobalBuffer(ptr, 8);
    AscendC::DataCacheCleanAndInvalid<uint64_t, AscendC::CacheLine::SINGLE_CACHE_LINE, AscendC::DcciDst::CACHELINE_OUT>(gt);
}

__aicore__ inline void chunk_token_range(int32_t sub_idx, int32_t T, int32_t& t0, int32_t& t1) {
    const int32_t half_T = (T + 1) >> 1;
    const int32_t h0 = (sub_idx * half_T) >> 3;
    const int32_t h1 = ((sub_idx + 1) * half_T) >> 3;
    t0 = (h0 << 1);
    t1 = (h1 << 1);
    if (t0 > T) t0 = T;
    if (t1 > T) t1 = T;
}

}  // namespace

extern "C" __global__ __aicore__ void k_disp_quant_push(
    __gm__ bfloat16_t* hidden_states,
    __gm__ int32_t* topk_ids,
    __gm__ float* topk_weights,
    __gm__ uint8_t* mc2_mask,
    __gm__ uint8_t* peer_slab,
    __gm__ uint8_t* local_ws,
    int32_t T,
    int32_t rank,
    int32_t has_mask)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    if (T <= 0) return;
    const int32_t blk = AscendC::GetBlockIdx();
    const int32_t nblk = AscendC::GetBlockNum();
    const int32_t peer_exp_base = (1 - rank) * kLocalExperts;

    __gm__ uint64_t* dev_seq_ptr = reinterpret_cast<__gm__ uint64_t*>(local_ws + kWsDevSeq);
    dcci_line(dev_seq_ptr);
    const uint64_t seq = (*reinterpret_cast<__gm__ volatile uint64_t*>(dev_seq_ptr)) + 1ULL;
    const uint64_t slot = seq & (static_cast<uint64_t>(kRingSlots) - 1ULL);
    __gm__ uint8_t* pslot = peer_slab + slot * kSlotStride;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub_buf;
    pipe.InitBuffer(ub_buf, 64 * 1024);

    constexpr uint32_t kSlotBytes = 6400;
    auto x_f32    = ub_buf.GetWithOffset<float>(kHidden, 12800);
    auto abs_f32  = ub_buf.GetWithOffset<float>(kHidden, 20992);
    auto work_f32 = ub_buf.GetWithOffset<float>(256, 29184);
    auto q_f16    = ub_buf.GetWithOffset<half>(kHidden, 30208);
    auto mask_ub  = ub_buf.GetWithOffset<uint8_t>(256, 34304);
    auto act_arr  = ub_buf.GetWithOffset<int32_t>(kMaxT, 34560);

    AscendC::GlobalTensor<bfloat16_t> gm_x;
    AscendC::GlobalTensor<int32_t> gm_ids, gm_lids, gm_pids;
    AscendC::GlobalTensor<float> gm_wts, gm_lwts, gm_pwts, gm_lsc, gm_psc;
    AscendC::GlobalTensor<int8_t> gm_lq, gm_pq;
    gm_x.SetGlobalBuffer(hidden_states, static_cast<uint32_t>(T * kHidden));
    gm_ids.SetGlobalBuffer(topk_ids, static_cast<uint32_t>(T * kTopK));
    gm_wts.SetGlobalBuffer(topk_weights, static_cast<uint32_t>(T * kTopK));
    gm_lids.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(local_ws + kWsLocalIds), static_cast<uint32_t>(T * kTopK));
    gm_lwts.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(local_ws + kWsLocalWts), static_cast<uint32_t>(T * kTopK));
    gm_pids.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(pslot + kOffRecvIds), static_cast<uint32_t>(T * kTopK));
    gm_pwts.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(pslot + kOffRecvWts), static_cast<uint32_t>(T * kTopK));
    gm_lq.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(local_ws + kWsLocalQ), static_cast<uint32_t>(T * kHidden));
    gm_pq.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(pslot + kOffRecvQ), static_cast<uint32_t>(T * kHidden));
    gm_lsc.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(local_ws + kWsLocalScale), static_cast<uint32_t>(kMaxT * 8));
    gm_psc.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(pslot + kOffRecvScale), static_cast<uint32_t>(kMaxT * 8));

    if (has_mask) {
        uint32_t m_a32 = static_cast<uint32_t>((T + 31) & ~31);
        AscendC::GlobalTensor<uint8_t> gm_m;
        gm_m.SetGlobalBuffer(mc2_mask, m_a32);
        AscendC::DataCopy(mask_ub, gm_m, m_a32);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);

        if (blk == 0) {
            for (int32_t t = 0; t < T; ++t) {
                act_arr.SetValue(t, static_cast<int32_t>(mask_ub.GetValue(t) != 0));
            }
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
            AscendC::GlobalTensor<int32_t> gm_la, gm_pa;
            gm_la.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(local_ws + kWsLocalActive), kMaxT);
            gm_pa.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(pslot + kOffRecvActive), kMaxT);
            AscendC::DataCopy(gm_la, act_arr, kMaxT);
            AscendC::DataCopy(gm_pa, act_arr, kMaxT);
        }
    }

    int32_t ev_mte3_mte2[2] = {EVENT_ID0, EVENT_ID1};
    int32_t ev_mte2_v[2]    = {EVENT_ID0, EVENT_ID1};
    int32_t ev_mte2_s[2]    = {EVENT_ID2, EVENT_ID3};
    int32_t ev_v_mte3[2]    = {EVENT_ID0, EVENT_ID1};
    int32_t ev_s_mte3[2]    = {EVENT_ID2, EVENT_ID3};
    bool slot_used[2] = {false, false};
    int32_t iter = 0;

    for (int32_t t = blk; t < T; t += nblk) {
        if (has_mask && mask_ub.GetValue(t) == 0) continue;
        const int32_t s = iter & 1;
        const uint32_t base = static_cast<uint32_t>(s) * kSlotBytes;

        auto x_bf16 = ub_buf.GetWithOffset<bfloat16_t>(kHidden, base);
        auto q_i8   = ub_buf.GetWithOffset<int8_t>(kHidden, base + 4096);
        auto ids_ub = ub_buf.GetWithOffset<int32_t>(kTopK, base + 6144);
        auto wts_ub = ub_buf.GetWithOffset<float>(kTopK, base + 6176);
        auto sc_ub  = ub_buf.GetWithOffset<float>(8, base + 6208);

        if (slot_used[s]) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(ev_mte3_mte2[s]);
        }

        AscendC::DataCopy(ids_ub, gm_ids[t * kTopK], kTopK);
        AscendC::DataCopy(wts_ub, gm_wts[t * kTopK], kTopK);
        AscendC::DataCopy(x_bf16, gm_x[t * kHidden], kHidden);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(ev_mte2_v[s]);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(ev_mte2_s[s]);

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ev_mte2_v[s]);
        AscendC::Cast(x_f32, x_bf16, AscendC::RoundMode::CAST_NONE, kHidden);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Abs(abs_f32, x_f32, kHidden);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::ReduceMax<float>(work_f32, abs_f32, work_f32, kHidden, false);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(ev_mte2_s[s]);
        bool any_peer = false;
        for (int32_t k = 0; k < kTopK; ++k) {
            int32_t eid = ids_ub.GetValue(k);
            if (eid >= peer_exp_base && eid < peer_exp_base + kLocalExperts) {
                any_peer = true;
            }
        }

        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        float amax = work_f32.GetValue(0);
        float scale = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
        float inv_scale = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        sc_ub.SetValue(0, scale);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(ev_s_mte3[s]);

        AscendC::Muls(x_f32, x_f32, inv_scale, kHidden);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(q_f16, x_f32, AscendC::RoundMode::CAST_RINT, kHidden);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(q_i8, q_f16, AscendC::RoundMode::CAST_RINT, kHidden);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ev_v_mte3[s]);

        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ev_v_mte3[s]);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(ev_s_mte3[s]);

        AscendC::DataCopy(gm_lq[t * kHidden], q_i8, kHidden);
        AscendC::DataCopy(gm_lids[t * kTopK], ids_ub, kTopK);
        AscendC::DataCopy(gm_lwts[t * kTopK], wts_ub, kTopK);
        AscendC::DataCopy(gm_lsc[t * 8], sc_ub, 8);

        AscendC::DataCopy(gm_pids[t * kTopK], ids_ub, kTopK);
        AscendC::DataCopy(gm_pwts[t * kTopK], wts_ub, kTopK);
        if (any_peer) {
            AscendC::DataCopy(gm_pq[t * kHidden], q_i8, kHidden);
            AscendC::DataCopy(gm_psc[t * 8], sc_ub, 8);
        }

        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(ev_mte3_mte2[s]);
        slot_used[s] = true;
        ++iter;
    }

    if (slot_used[0]) AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(ev_mte3_mte2[0]);
    if (slot_used[1]) AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(ev_mte3_mte2[1]);
#endif
}

extern "C" __global__ __aicore__ void k_disp_hist_sync(
    __gm__ uint8_t* local_slab,
    __gm__ uint8_t* peer_slab,
    __gm__ uint8_t* local_ws,
    int32_t T,
    int32_t rank,
    int32_t has_mask)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    const int32_t blk = AscendC::GetBlockIdx();
    if (blk >= kHistChunks) return;

    __gm__ uint64_t* dev_seq_ptr = reinterpret_cast<__gm__ uint64_t*>(local_ws + kWsDevSeq);
    dcci_line(dev_seq_ptr);
    const uint64_t seq = (*reinterpret_cast<__gm__ volatile uint64_t*>(dev_seq_ptr)) + 1ULL;
    const uint64_t slot = seq & (static_cast<uint64_t>(kRingSlots) - 1ULL);
    __gm__ uint8_t* lslot = local_slab + slot * kSlotStride;
    __gm__ uint8_t* pslot = peer_slab + slot * kSlotStride;

    if (blk == 0) {
        __gm__ uint64_t* pflag = reinterpret_cast<__gm__ uint64_t*>(pslot + kOffDispFlag);
        *reinterpret_cast<__gm__ volatile uint64_t*>(pflag) = (seq << 16) | static_cast<uint64_t>(T & 0xFFFF);
        dcci_line(pflag);
    }
    const int32_t src = blk >> 3;
    const int32_t sub = blk & 7;
    int32_t T_eff = T;
    if (src == 1) {
        __gm__ uint64_t* lflag = reinterpret_cast<__gm__ uint64_t*>(lslot + kOffDispFlag);
        uint64_t fv = 0;
        while (true) {
            dcci_line(lflag);
            fv = *reinterpret_cast<__gm__ volatile uint64_t*>(lflag);
            if ((fv >> 16) >= seq) break;
        }
        T_eff = static_cast<int32_t>(fv & 0xFFFFULL);
    }

    const int32_t local_exp_base = rank * kLocalExperts;
    int32_t t0 = 0, t1 = 0;
    chunk_token_range(sub, T_eff, t0, t1);
    const int32_t nt = t1 - t0;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub_buf;
    pipe.InitBuffer(ub_buf, 8 * 1024);

    auto cnt_ub = ub_buf.GetWithOffset<int32_t>(kLocalExperts, 0);
    auto act_ub = ub_buf.GetWithOffset<int32_t>(kMaxT, 512);
    auto ids_ub = ub_buf.GetWithOffset<int32_t>(32 * kTopK, 1536);

    int32_t cnt[kLocalExperts];
    for (int32_t e = 0; e < kLocalExperts; ++e) cnt[e] = 0;

    if (nt > 0) {
        AscendC::GlobalTensor<int32_t> gm_ids, gm_act;
        if (src == 0) {
            gm_ids.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(local_ws + kWsLocalIds), static_cast<uint32_t>(T_eff * kTopK));
            gm_act.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(local_ws + kWsLocalActive), kMaxT);
        } else {
            gm_ids.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(lslot + kOffRecvIds), static_cast<uint32_t>(T_eff * kTopK));
            gm_act.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(lslot + kOffRecvActive), kMaxT);
        }

        AscendC::DataCopy(ids_ub, gm_ids[t0 * kTopK], static_cast<uint32_t>(nt * kTopK));
        if (has_mask) {
            AscendC::DataCopy(act_ub, gm_act, kMaxT);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);

        for (int32_t i = 0; i < nt; ++i) {
            if (has_mask && act_ub.GetValue(t0 + i) == 0) continue;
            const int32_t base_k = i * kTopK;
            for (int32_t k = 0; k < kTopK; ++k) {
                int32_t e = ids_ub.GetValue(base_k + k) - local_exp_base;
                if (e >= 0 && e < kLocalExperts) cnt[e]++;
            }
        }
    }

    for (int32_t e = 0; e < kLocalExperts; ++e) cnt_ub.SetValue(e, cnt[e]);
    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);

    AscendC::GlobalTensor<int32_t> gm_ph;
    gm_ph.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(local_ws + kWsPartialHist), kHistChunks * kLocalExperts);
    AscendC::DataCopy(gm_ph[blk * kLocalExperts], cnt_ub, kLocalExperts);
#endif
}

extern "C" __global__ __aicore__ void k_disp_prefix(
    __gm__ uint8_t* local_ws,
    __gm__ float* dynamic_scale,
    __gm__ int64_t* group_list,
    int32_t group_list_type)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    if (AscendC::GetBlockIdx() != 0) return;

    __gm__ uint64_t* dev_seq_ptr = reinterpret_cast<__gm__ uint64_t*>(local_ws + kWsDevSeq);
    dcci_line(dev_seq_ptr);
    const uint64_t seq = (*reinterpret_cast<__gm__ volatile uint64_t*>(dev_seq_ptr)) + 1ULL;
    *reinterpret_cast<__gm__ volatile uint64_t*>(dev_seq_ptr) = seq;
    dcci_line(dev_seq_ptr);

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub_buf;
    pipe.InitBuffer(ub_buf, 64 * 1024);

    auto hist_ub   = ub_buf.GetWithOffset<int32_t>(kHistChunks * kLocalExperts, 0);
    auto coff_ub   = ub_buf.GetWithOffset<int32_t>(kHistChunks * kLocalExperts, 8192);
    auto tot_ub    = ub_buf.GetWithOffset<int32_t>(kLocalExperts, 16384);
    auto ebase_ub  = ub_buf.GetWithOffset<int32_t>(kLocalExperts, 16896);
    auto glist_ub  = ub_buf.GetWithOffset<int64_t>(kLocalExperts, 17408);
    auto zero_f32  = ub_buf.GetWithOffset<float>(kMaxRows, 18432);

    AscendC::GlobalTensor<int32_t> gm_ph, gm_sp;
    AscendC::GlobalTensor<int64_t> gm_gl;
    AscendC::GlobalTensor<float> gm_dsc;
    gm_ph.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(local_ws + kWsPartialHist), kHistChunks * kLocalExperts);
    gm_sp.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(local_ws + kWsStartPos), kHistChunks * kLocalExperts);
    gm_gl.SetGlobalBuffer(group_list, kLocalExperts);
    gm_dsc.SetGlobalBuffer(dynamic_scale, kMaxRows);

    AscendC::DataCopy(hist_ub, gm_ph, kHistChunks * kLocalExperts);
    AscendC::Duplicate(coff_ub, static_cast<int32_t>(0), kLocalExperts);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

    for (int32_t c = 1; c < kHistChunks; ++c) {
        AscendC::Add(coff_ub[c * kLocalExperts], coff_ub[(c - 1) * kLocalExperts], hist_ub[(c - 1) * kLocalExperts], kLocalExperts);
        AscendC::PipeBarrier<PIPE_V>();
    }
    AscendC::Add(tot_ub, coff_ub[(kHistChunks - 1) * kLocalExperts], hist_ub[(kHistChunks - 1) * kLocalExperts], kLocalExperts);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

    int32_t total = 0;
    for (int32_t e = 0; e < kLocalExperts; ++e) {
        int32_t ce = tot_ub.GetValue(e);
        ebase_ub.SetValue(e, total);
        total += ce;
        glist_ub.SetValue(e, static_cast<int64_t>(group_list_type == 1 ? ce : total));
    }
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);

    for (int32_t c = 0; c < kHistChunks; ++c) {
        AscendC::Add(coff_ub[c * kLocalExperts], coff_ub[c * kLocalExperts], ebase_ub, kLocalExperts);
    }
    if (total > 0) {
        uint32_t total_a8 = static_cast<uint32_t>((total + 7) & ~7);
        AscendC::Duplicate(zero_f32, 0.0f, total_a8);
    }
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);

    AscendC::DataCopy(gm_gl, glist_ub, kLocalExperts);
    AscendC::DataCopy(gm_sp, coff_ub, kHistChunks * kLocalExperts);
    if (total > 0) {
        uint32_t total_a8 = static_cast<uint32_t>((total + 7) & ~7);
        AscendC::DataCopy(gm_dsc, zero_f32, total_a8);
    }
#endif
}

extern "C" __global__ __aicore__ void k_disp_assign_scatter(
    __gm__ uint8_t* local_slab,
    __gm__ uint8_t* local_ws,
    __gm__ int8_t* expand_x,
    __gm__ float* dynamic_scale,
    int32_t T,
    int32_t rank,
    int32_t has_mask)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    const int32_t blk = AscendC::GetBlockIdx();
    if (blk >= kHistChunks) return;
    const int32_t src = blk >> 3;
    const int32_t sub = blk & 7;
    const int32_t local_exp_base = rank * kLocalExperts;

    __gm__ uint64_t* dev_seq_ptr = reinterpret_cast<__gm__ uint64_t*>(local_ws + kWsDevSeq);
    dcci_line(dev_seq_ptr);
    const uint64_t seq = *reinterpret_cast<__gm__ volatile uint64_t*>(dev_seq_ptr);
    const uint64_t slot = seq & (static_cast<uint64_t>(kRingSlots) - 1ULL);
    __gm__ uint8_t* lslot = local_slab + slot * kSlotStride;

    int32_t T_eff = T;
    if (src == 1) {
        __gm__ uint64_t* lflag = reinterpret_cast<__gm__ uint64_t*>(lslot + kOffDispFlag);
        dcci_line(lflag);
        T_eff = static_cast<int32_t>((*reinterpret_cast<__gm__ volatile uint64_t*>(lflag)) & 0xFFFFULL);
    }

    int32_t t0 = 0, t1 = 0;
    chunk_token_range(sub, T_eff, t0, t1);
    const int32_t nt = t1 - t0;
    if (nt <= 0) return;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub_buf;
    pipe.InitBuffer(ub_buf, 96 * 1024);

    auto pos_ub    = ub_buf.GetWithOffset<int32_t>(kLocalExperts, 0);
    auto act_ub    = ub_buf.GetWithOffset<int32_t>(kMaxT, 512);
    auto ids_ub    = ub_buf.GetWithOffset<int32_t>(32 * kTopK, 1536);
    auto sc_ub     = ub_buf.GetWithOffset<float>(32 * 8, 2560);
    auto rftk_ub   = ub_buf.GetWithOffset<int32_t>(32 * kTopK, 3584);
    auto sc_arr_ub = ub_buf.GetWithOffset<float>(256 * 8, 4608);
    auto q_ub      = ub_buf.GetWithOffset<int8_t>(32 * kHidden, 12800);

    AscendC::GlobalTensor<int32_t> gm_sp, gm_ids, gm_act, gm_rftk;
    AscendC::GlobalTensor<float> gm_sc, gm_dsc;
    AscendC::GlobalTensor<int8_t> gm_q, gm_ex;
    gm_sp.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(local_ws + kWsStartPos), kHistChunks * kLocalExperts);
    gm_rftk.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(local_ws + kWsRowForTokK), static_cast<uint32_t>(2 * kMaxT * kTopK));
    gm_ex.SetGlobalBuffer(expand_x, static_cast<uint32_t>(kMaxRows * kHidden));
    gm_dsc.SetGlobalBuffer(dynamic_scale, static_cast<uint32_t>(kMaxRows));

    if (src == 0) {
        gm_ids.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(local_ws + kWsLocalIds), static_cast<uint32_t>(T_eff * kTopK));
        gm_act.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(local_ws + kWsLocalActive), kMaxT);
        gm_sc.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(local_ws + kWsLocalScale), static_cast<uint32_t>(kMaxT * 8));
        gm_q.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(local_ws + kWsLocalQ), static_cast<uint32_t>(T_eff * kHidden));
    } else {
        gm_ids.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(lslot + kOffRecvIds), static_cast<uint32_t>(T_eff * kTopK));
        gm_act.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(lslot + kOffRecvActive), kMaxT);
        gm_sc.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(lslot + kOffRecvScale), static_cast<uint32_t>(kMaxT * 8));
        gm_q.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(lslot + kOffRecvQ), static_cast<uint32_t>(T_eff * kHidden));
    }

    AscendC::DataCopy(pos_ub, gm_sp[blk * kLocalExperts], kLocalExperts);
    AscendC::DataCopy(ids_ub, gm_ids[t0 * kTopK], static_cast<uint32_t>(nt * kTopK));
    AscendC::DataCopy(sc_ub, gm_sc[t0 * 8], static_cast<uint32_t>(nt * 8));
    if (has_mask) {
        AscendC::DataCopy(act_ub, gm_act, kMaxT);
    }
    AscendC::DataCopy(q_ub, gm_q[t0 * kHidden], static_cast<uint32_t>(nt * kHidden));
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);

    int32_t pos[kLocalExperts];
    for (int32_t e = 0; e < kLocalExperts; ++e) pos[e] = pos_ub.GetValue(e);

    int32_t out_rows[32 * kTopK];
    int32_t n_out = 0;

    for (int32_t i = 0; i < nt; ++i) {
        const int32_t a = has_mask ? act_ub.GetValue(t0 + i) : 1;
        const float sc = sc_ub.GetValue(i * 8);
        const int32_t base_k = i * kTopK;
        for (int32_t k = 0; k < kTopK; ++k) {
            int32_t row = -1;
            if (a) {
                int32_t e = ids_ub.GetValue(base_k + k) - local_exp_base;
                if (e >= 0 && e < kLocalExperts) {
                    row = pos[e]++;
                    AscendC::DataCopy(gm_ex[row * kHidden], q_ub[i * kHidden], kHidden);
                    out_rows[n_out] = row;
                    sc_arr_ub.SetValue(n_out * 8, sc);
                    ++n_out;
                }
            }
            rftk_ub.SetValue(base_k + k, row);
        }
    }

    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);

    const int32_t rftk_off = (src * kMaxT + t0) * kTopK;
    AscendC::DataCopy(gm_rftk[rftk_off], rftk_ub, static_cast<uint32_t>(nt * kTopK));

    if (n_out > 0) {
        AscendC::PipeBarrier<PIPE_MTE3>();
        AscendC::DataCopyExtParams pad_params{1, sizeof(float), 0, 0, 0};
        AscendC::SetAtomicAdd<float>();
        for (int32_t j = 0; j < n_out; ++j) {
            AscendC::DataCopyPad(gm_dsc[out_rows[j]], sc_arr_ub[j * 8], pad_params);
        }
        AscendC::SetAtomicNone();
        AscendC::PipeBarrier<PIPE_MTE3>();
    }
#endif
}

extern "C" __global__ __aicore__ void k_comb_reduce_push(
    __gm__ bfloat16_t* expand_y,
    __gm__ uint8_t* local_slab,
    __gm__ uint8_t* peer_slab,
    __gm__ uint8_t* local_ws,
    int32_t T)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    const int32_t blk = AscendC::GetBlockIdx();
    const int32_t nblk = AscendC::GetBlockNum();

    __gm__ uint64_t* dev_seq_ptr = reinterpret_cast<__gm__ uint64_t*>(local_ws + kWsDevSeq);
    dcci_line(dev_seq_ptr);
    const uint64_t seq = *reinterpret_cast<__gm__ volatile uint64_t*>(dev_seq_ptr);
    const uint64_t slot = seq & (static_cast<uint64_t>(kRingSlots) - 1ULL);
    __gm__ uint8_t* lslot = local_slab + slot * kSlotStride;
    __gm__ uint8_t* pslot = peer_slab + slot * kSlotStride;

    __gm__ uint64_t* lflag_d = reinterpret_cast<__gm__ uint64_t*>(lslot + kOffDispFlag);
    dcci_line(lflag_d);
    const int32_t T_peer = static_cast<int32_t>((*reinterpret_cast<__gm__ volatile uint64_t*>(lflag_d)) & 0xFFFFULL);
    const int32_t total_toks = T + T_peer;
    if (total_toks <= 0) return;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub_buf;
    pipe.InitBuffer(ub_buf, 64 * 1024);

    auto rows_bf16 = ub_buf.GetWithOffset<bfloat16_t>(kTopK * kHidden, 0);
    auto acc_f32   = ub_buf.GetWithOffset<float>(kHidden, 32768);
    auto tmp_f32   = ub_buf.GetWithOffset<float>(kHidden, 40960);
    auto out_buf0  = ub_buf.GetWithOffset<bfloat16_t>(kHidden, 49152);
    auto out_buf1  = ub_buf.GetWithOffset<bfloat16_t>(kHidden, 53248);
    auto rftk_ub   = ub_buf.GetWithOffset<int32_t>(kTopK, 57344);
    auto wts_ub    = ub_buf.GetWithOffset<float>(kTopK, 57376);

    AscendC::GlobalTensor<bfloat16_t> gm_ey, gm_lpart, gm_pcomb;
    AscendC::GlobalTensor<int32_t> gm_rftk;
    AscendC::GlobalTensor<float> gm_lwts, gm_pwts;
    gm_ey.SetGlobalBuffer(expand_y, static_cast<uint32_t>(kMaxRows * kHidden));
    gm_lpart.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(local_ws + kWsLocalPartial), static_cast<uint32_t>(kMaxT * kHidden));
    gm_pcomb.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(pslot + kOffCombBuf), static_cast<uint32_t>(kMaxT * kHidden));
    gm_rftk.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(local_ws + kWsRowForTokK), static_cast<uint32_t>(2 * kMaxT * kTopK));
    gm_lwts.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(local_ws + kWsLocalWts), static_cast<uint32_t>(kMaxT * kTopK));
    gm_pwts.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(lslot + kOffRecvWts), static_cast<uint32_t>(kMaxT * kTopK));

    int32_t ev_mte3_v[2] = {EVENT_ID0, EVENT_ID1};
    int32_t ev_v_mte3[2] = {EVENT_ID0, EVENT_ID1};
    bool out_used[2] = {false, false};
    bool rows_used = false;
    int32_t iter = 0;

    for (int32_t idx = blk; idx < total_toks; idx += nblk) {
        const int32_t src = (idx >= T) ? 1 : 0;
        const int32_t t = (src == 0) ? idx : (idx - T);
        const int32_t s = iter & 1;
        auto out_bf16 = (s == 0) ? out_buf0 : out_buf1;

        AscendC::DataCopy(rftk_ub, gm_rftk[(src * kMaxT + t) * kTopK], kTopK);
        if (src == 0) {
            AscendC::DataCopy(wts_ub, gm_lwts[t * kTopK], kTopK);
        } else {
            AscendC::DataCopy(wts_ub, gm_pwts[t * kTopK], kTopK);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);

        int32_t hit_rows[kTopK];
        float hit_wts[kTopK];
        int32_t n_hit = 0;
        for (int32_t k = 0; k < kTopK; ++k) {
            int32_t r = rftk_ub.GetValue(k);
            if (r >= 0) {
                hit_rows[n_hit] = r;
                hit_wts[n_hit] = wts_ub.GetValue(k);
                ++n_hit;
            }
        }

        if (n_hit > 0) {
            if (rows_used) {
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            }
            for (int32_t j = 0; j < n_hit; ++j) {
                AscendC::DataCopy(rows_bf16[j * kHidden], gm_ey[hit_rows[j] * kHidden], kHidden);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

            AscendC::Cast(acc_f32, rows_bf16[0], AscendC::RoundMode::CAST_NONE, kHidden);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(acc_f32, acc_f32, hit_wts[0], kHidden);
            AscendC::PipeBarrier<PIPE_V>();
            for (int32_t j = 1; j < n_hit; ++j) {
                AscendC::Cast(tmp_f32, rows_bf16[j * kHidden], AscendC::RoundMode::CAST_NONE, kHidden);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Axpy(acc_f32, tmp_f32, hit_wts[j], kHidden);
                AscendC::PipeBarrier<PIPE_V>();
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            rows_used = true;

            if (out_used[s]) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ev_mte3_v[s]);
            }
            AscendC::Cast(out_bf16, acc_f32, AscendC::RoundMode::CAST_ROUND, kHidden);
        } else {
            if (out_used[s]) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ev_mte3_v[s]);
            }
            AscendC::Duplicate(acc_f32, 0.0f, kHidden);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(out_bf16, acc_f32, AscendC::RoundMode::CAST_ROUND, kHidden);
        }

        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ev_v_mte3[s]);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ev_v_mte3[s]);
        if (src == 0) {
            AscendC::DataCopy(gm_lpart[t * kHidden], out_bf16, kHidden);
        } else {
            AscendC::DataCopy(gm_pcomb[t * kHidden], out_bf16, kHidden);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ev_mte3_v[s]);
        out_used[s] = true;
        ++iter;
    }

    if (rows_used) AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    if (out_used[0]) AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ev_mte3_v[0]);
    if (out_used[1]) AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ev_mte3_v[1]);
#endif
}

extern "C" __global__ __aicore__ void k_comb_sync_add(
    __gm__ uint8_t* local_slab,
    __gm__ uint8_t* peer_slab,
    __gm__ uint8_t* local_ws,
    __gm__ bfloat16_t* combined_out,
    int32_t T)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    const int32_t blk = AscendC::GetBlockIdx();
    const int32_t nblk = AscendC::GetBlockNum();

    __gm__ uint64_t* dev_seq_ptr = reinterpret_cast<__gm__ uint64_t*>(local_ws + kWsDevSeq);
    dcci_line(dev_seq_ptr);
    const uint64_t seq = *reinterpret_cast<__gm__ volatile uint64_t*>(dev_seq_ptr);
    const uint64_t slot = seq & (static_cast<uint64_t>(kRingSlots) - 1ULL);
    __gm__ uint8_t* lslot = local_slab + slot * kSlotStride;
    __gm__ uint8_t* pslot = peer_slab + slot * kSlotStride;

    if (blk == 0) {
        __gm__ uint64_t* pflag = reinterpret_cast<__gm__ uint64_t*>(pslot + kOffCombFlag);
        *reinterpret_cast<__gm__ volatile uint64_t*>(pflag) = seq;
        dcci_line(pflag);
    }
    __gm__ uint64_t* lflag = reinterpret_cast<__gm__ uint64_t*>(lslot + kOffCombFlag);
    while (true) {
        dcci_line(lflag);
        if (*reinterpret_cast<__gm__ volatile uint64_t*>(lflag) >= seq) break;
    }
    if (T <= 0) return;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub_buf;
    pipe.InitBuffer(ub_buf, 64 * 1024);

    constexpr uint32_t kSBytes = 12288;
    auto a_f32 = ub_buf.GetWithOffset<float>(kHidden, 24576);
    auto b_f32 = ub_buf.GetWithOffset<float>(kHidden, 32768);

    AscendC::GlobalTensor<bfloat16_t> gm_lpart, gm_lcomb, gm_out;
    gm_lpart.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(local_ws + kWsLocalPartial), static_cast<uint32_t>(T * kHidden));
    gm_lcomb.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(lslot + kOffCombBuf), static_cast<uint32_t>(T * kHidden));
    gm_out.SetGlobalBuffer(combined_out, static_cast<uint32_t>(T * kHidden));

    int32_t ev_mte2_v[2] = {EVENT_ID0, EVENT_ID1};
    int32_t ev_v_mte3[2] = {EVENT_ID0, EVENT_ID1};
    int32_t ev_mte3_mte2[2] = {EVENT_ID0, EVENT_ID1};
    bool used[2] = {false, false};
    int32_t iter = 0;

    for (int32_t t = blk; t < T; t += nblk) {
        const int32_t s = iter & 1;
        const uint32_t base = static_cast<uint32_t>(s) * kSBytes;
        auto a_bf16   = ub_buf.GetWithOffset<bfloat16_t>(kHidden, base);
        auto b_bf16   = ub_buf.GetWithOffset<bfloat16_t>(kHidden, base + 4096);
        auto out_bf16 = ub_buf.GetWithOffset<bfloat16_t>(kHidden, base + 8192);

        if (used[s]) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(ev_mte3_mte2[s]);
        }
        AscendC::DataCopy(a_bf16, gm_lpart[t * kHidden], kHidden);
        AscendC::DataCopy(b_bf16, gm_lcomb[t * kHidden], kHidden);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(ev_mte2_v[s]);

        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ev_mte2_v[s]);
        AscendC::Cast(a_f32, a_bf16, AscendC::RoundMode::CAST_NONE, kHidden);
        AscendC::Cast(b_f32, b_bf16, AscendC::RoundMode::CAST_NONE, kHidden);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(a_f32, a_f32, b_f32, kHidden);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(out_bf16, a_f32, AscendC::RoundMode::CAST_ROUND, kHidden);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ev_v_mte3[s]);

        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ev_v_mte3[s]);
        AscendC::DataCopy(gm_out[t * kHidden], out_bf16, kHidden);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(ev_mte3_mte2[s]);
        used[s] = true;
        ++iter;
    }

    if (used[0]) AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(ev_mte3_mte2[0]);
    if (used[1]) AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(ev_mte3_mte2[1]);
#endif
}

extern "C" int lite_ep2_enable_peer(int32_t peer_dev) {
    return static_cast<int>(aclrtDeviceEnablePeerAccess(peer_dev, 0));
}

extern "C" int lite_ep2_vmm_alloc_and_export(int32_t dev_id, size_t size, uint64_t* out_va, uint8_t* out_handle128) {
    aclrtPhysicalMemProp prop{};
    prop.handleType = ACL_MEM_HANDLE_TYPE_NONE;
    prop.allocationType = ACL_MEM_ALLOCATION_TYPE_PINNED;
    prop.memAttr = ACL_HBM_MEM_HUGE;
    prop.location.id = static_cast<uint32_t>(dev_id);
    prop.location.type = ACL_MEM_LOCATION_TYPE_DEVICE;
    prop.reserve = 0;

    aclrtDrvMemHandle pa = nullptr;
    aclError rc = aclrtMallocPhysical(&pa, size, &prop, 0);
    if (rc != ACL_ERROR_NONE) return static_cast<int>(rc);

    void* va = nullptr;
    rc = aclrtReserveMemAddress(&va, size, 0, nullptr, 1);
    if (rc != ACL_ERROR_NONE) return static_cast<int>(rc);

    rc = aclrtMapMem(va, size, 0, pa, 0);
    if (rc != ACL_ERROR_NONE) return static_cast<int>(rc);

    aclrtMemset(va, size, 0, size);

    aclrtMemFabricHandle fh{};
    rc = aclrtMemExportToShareableHandleV2(
        pa, ACL_RT_VMM_EXPORT_FLAG_DISABLE_PID_VALIDATION, ACL_MEM_SHARE_HANDLE_TYPE_FABRIC, &fh);
    if (rc != ACL_ERROR_NONE) return static_cast<int>(rc);

    std::memcpy(out_handle128, fh.data, 128);
    *out_va = reinterpret_cast<uint64_t>(va);
    return 0;
}

extern "C" int lite_ep2_vmm_import_and_map(size_t size, const uint8_t* in_handle128, uint64_t* out_va) {
    aclrtMemFabricHandle fh{};
    std::memcpy(fh.data, in_handle128, 128);
    aclrtDrvMemHandle pa = nullptr;
    aclError rc = aclrtMemImportFromShareableHandleV2(&fh, ACL_MEM_SHARE_HANDLE_TYPE_FABRIC, 0, &pa);
    if (rc != ACL_ERROR_NONE) return static_cast<int>(rc);

    void* va = nullptr;
    rc = aclrtReserveMemAddress(&va, size, 0, nullptr, 1);
    if (rc != ACL_ERROR_NONE) return static_cast<int>(rc);

    rc = aclrtMapMem(va, size, 0, pa, 0);
    if (rc != ACL_ERROR_NONE) return static_cast<int>(rc);

    *out_va = reinterpret_cast<uint64_t>(va);
    return 0;
}

extern "C" void launch_lite_ep2_dispatch(
    const void* hidden_states,
    const void* topk_ids,
    const void* topk_weights,
    const void* mc2_mask,
    uint64_t local_slab_va,
    uint64_t peer_slab_va,
    void* local_ws,
    void* expand_x,
    void* dynamic_scale,
    void* group_list,
    int32_t T,
    int32_t rank,
    int32_t has_mask,
    int32_t group_list_type,
    int32_t nblk,
    void* stream)
{
    auto* x_p    = reinterpret_cast<__gm__ bfloat16_t*>(reinterpret_cast<uintptr_t>(hidden_states));
    auto* ids_p  = reinterpret_cast<__gm__ int32_t*>(reinterpret_cast<uintptr_t>(topk_ids));
    auto* wts_p  = reinterpret_cast<__gm__ float*>(reinterpret_cast<uintptr_t>(topk_weights));
    auto* m_p    = reinterpret_cast<__gm__ uint8_t*>(reinterpret_cast<uintptr_t>(mc2_mask));
    auto* lslab  = reinterpret_cast<__gm__ uint8_t*>(local_slab_va);
    auto* pslab  = reinterpret_cast<__gm__ uint8_t*>(peer_slab_va);
    auto* ws_p   = reinterpret_cast<__gm__ uint8_t*>(reinterpret_cast<uintptr_t>(local_ws));
    auto* ex_p   = reinterpret_cast<__gm__ int8_t*>(reinterpret_cast<uintptr_t>(expand_x));
    auto* dsc_p  = reinterpret_cast<__gm__ float*>(reinterpret_cast<uintptr_t>(dynamic_scale));
    auto* gl_p   = reinterpret_cast<__gm__ int64_t*>(reinterpret_cast<uintptr_t>(group_list));

    const int32_t quant_blk = (T < nblk) ? ((T > 0) ? T : 1) : nblk;
    k_disp_quant_push<<<quant_blk, nullptr, stream>>>(x_p, ids_p, wts_p, m_p, pslab, ws_p, T, rank, has_mask);
    k_disp_hist_sync<<<kHistChunks, nullptr, stream>>>(lslab, pslab, ws_p, T, rank, has_mask);
    k_disp_prefix<<<1, nullptr, stream>>>(ws_p, dsc_p, gl_p, group_list_type);
    k_disp_assign_scatter<<<kHistChunks, nullptr, stream>>>(lslab, ws_p, ex_p, dsc_p, T, rank, has_mask);
}

extern "C" void launch_lite_ep2_combine(
    const void* expand_y,
    uint64_t local_slab_va,
    uint64_t peer_slab_va,
    void* local_ws,
    void* combined_out,
    int32_t T,
    int32_t nblk,
    void* stream)
{
    auto* ey_p   = reinterpret_cast<__gm__ bfloat16_t*>(reinterpret_cast<uintptr_t>(expand_y));
    auto* lslab  = reinterpret_cast<__gm__ uint8_t*>(local_slab_va);
    auto* pslab  = reinterpret_cast<__gm__ uint8_t*>(peer_slab_va);
    auto* ws_p   = reinterpret_cast<__gm__ uint8_t*>(reinterpret_cast<uintptr_t>(local_ws));
    auto* out_p  = reinterpret_cast<__gm__ bfloat16_t*>(reinterpret_cast<uintptr_t>(combined_out));

    const int32_t add_blk = (T < nblk) ? ((T > 0) ? T : 1) : nblk;
    // Always launch nblk for reduce_push since T_peer can be up to 256 even when T_local == 0!
    k_comb_reduce_push<<<nblk, nullptr, stream>>>(ey_p, lslab, pslab, ws_p, T);
    k_comb_sync_add<<<add_blk, nullptr, stream>>>(lslab, pslab, ws_p, out_p, T);
}
