#include <cstdint>
#include "kernel_operator.h"

namespace {
constexpr int32_t kHidden = 2048;
constexpr int32_t kTopK = 8;
constexpr int32_t kBatch = 64;  // 64 tokens per metadata chunk (2KB indices + 1KB bf16 probs)
}  // namespace

// ============================================================================
// FusedMoeUnpermute: 48-Core Double-Buffered MTE2-Burst FP32 Weighted Gather-Reduce
// Replaces torch_npu.npu_moe_token_unpermute(permuted_tokens, sorted_indices, probs)
// Supports H=2048, K=8, BF16 permuted_tokens & BF16 probs, arbitrary T (1..16384+)
// ============================================================================
extern "C" __global__ __aicore__ void fused_moe_unpermute_kernel(
    __gm__ bfloat16_t* permuted_tokens,  // [M, 2048] BF16
    __gm__ int32_t* sorted_indices,      // [T * 8] int32 (row-major [T, 8])
    __gm__ bfloat16_t* probs,            // [T, 8] BF16
    __gm__ bfloat16_t* out,              // [T, 2048] BF16
    int32_t T,
    int32_t M)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    if (T <= 0) return;
    const int32_t blk = AscendC::GetBlockIdx();
    const int32_t nblk = AscendC::GetBlockNum();

    const int32_t t_start = (blk * T) / nblk;
    const int32_t t_end   = ((blk + 1) * T) / nblk;
    if (t_start >= t_end) return;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub_buf;
    // 100 KB UB arena (fits comfortably in 192 KB UB)
    pipe.InitBuffer(ub_buf, 100 * 1024);

    auto rows_buf0  = ub_buf.GetWithOffset<bfloat16_t>(kTopK * kHidden, 0);        // 0..32768
    auto rows_buf1  = ub_buf.GetWithOffset<bfloat16_t>(kTopK * kHidden, 32768);    // 32768..65536
    auto acc_f32    = ub_buf.GetWithOffset<float>(kHidden, 65536);                 // 65536..73728
    auto tmp_f32    = ub_buf.GetWithOffset<float>(kHidden, 73728);                 // 73728..81920
    auto out_buf0   = ub_buf.GetWithOffset<bfloat16_t>(kHidden, 81920);            // 81920..86016
    auto out_buf1   = ub_buf.GetWithOffset<bfloat16_t>(kHidden, 86016);            // 86016..90112
    auto idx_ub     = ub_buf.GetWithOffset<int32_t>(kBatch * kTopK, 90112);        // 90112..92160 (2KB)
    auto prob_bf16  = ub_buf.GetWithOffset<bfloat16_t>(kBatch * kTopK, 92160);     // 92160..93184 (1KB)
    auto prob_f32   = ub_buf.GetWithOffset<float>(kBatch * kTopK, 93184);          // 93184..95232 (2KB)

    AscendC::GlobalTensor<bfloat16_t> gm_perm, gm_prob, gm_out;
    AscendC::GlobalTensor<int32_t> gm_idx;
    gm_perm.SetGlobalBuffer(permuted_tokens, static_cast<uint32_t>(M * kHidden));
    gm_idx.SetGlobalBuffer(sorted_indices, static_cast<uint32_t>(T * kTopK));
    gm_prob.SetGlobalBuffer(probs, static_cast<uint32_t>(T * kTopK));
    gm_out.SetGlobalBuffer(out, static_cast<uint32_t>(T * kHidden));

    int32_t ev_mte2_v[2] = {EVENT_ID0, EVENT_ID1};
    int32_t ev_v_mte2[2] = {EVENT_ID0, EVENT_ID1};
    int32_t ev_mte3_v[2] = {EVENT_ID0, EVENT_ID1};
    int32_t ev_v_mte3[2] = {EVENT_ID0, EVENT_ID1};
    bool out_used[2] = {false, false};
    int32_t g_iter = 0;

    for (int32_t tb = t_start; tb < t_end; tb += kBatch) {
        const int32_t nb = (tb + kBatch <= t_end) ? kBatch : (t_end - tb);
        // Align prob_bf16 count up to 16 elems (32B) for DataCopy!
        // Since nb * 8 * 2B = nb * 16B, if nb is odd we load (nb+1)*8 elems (safe unless tb+nb==T & T odd -> use DataCopyPad!)
        const uint32_t idx_elems = static_cast<uint32_t>(nb * kTopK);  // nb * 32B -> always 32B aligned!
        AscendC::DataCopy(idx_ub, gm_idx[tb * kTopK], idx_elems);
        AscendC::DataCopyExtParams prob_pad{1, static_cast<uint32_t>(nb * kTopK * sizeof(bfloat16_t)), 0, 0, 0};
        AscendC::DataCopyPadExtParams<bfloat16_t> prob_pad_in{false, 0, 0, static_cast<bfloat16_t>(0)};
        AscendC::DataCopyPad(prob_bf16, gm_prob[tb * kTopK], prob_pad, prob_pad_in);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
        AscendC::Cast(prob_f32, prob_bf16, AscendC::RoundMode::CAST_NONE, static_cast<uint32_t>(nb * kTopK));
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);

        int32_t hit_rows[2][kTopK];
        float   hit_wts[2][kTopK];
        int32_t hit_cnt[2] = {0, 0};
        bool rows_used[2] = {false, false};

        // Prime i = 0 into slot 0
        {
            int32_t nh = 0;
            for (int32_t k = 0; k < kTopK; ++k) {
                int32_t r = idx_ub.GetValue(k);
                if (r >= 0 && r < M) {
                    hit_rows[0][nh] = r;
                    hit_wts[0][nh] = prob_f32.GetValue(k);
                    ++nh;
                }
            }
            hit_cnt[0] = nh;
            if (nh > 0) {
                for (int32_t j = 0; j < nh; ++j) {
                    AscendC::DataCopy(rows_buf0[j * kHidden], gm_perm[hit_rows[0][j] * kHidden], kHidden);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(ev_mte2_v[0]);
            }
        }

        for (int32_t i = 0; i < nb; ++i) {
            const int32_t s = i & 1;
            const int32_t ns = (i + 1) & 1;
            const int32_t os = g_iter & 1;
            auto rows_cur = (s == 0) ? rows_buf0 : rows_buf1;
            auto rows_nxt = (ns == 0) ? rows_buf0 : rows_buf1;
            auto out_bf16 = (os == 0) ? out_buf0 : out_buf1;

            // Prefetch i + 1 into rows_nxt while computing i!
            if (i + 1 < nb) {
                const int32_t base_k = (i + 1) * kTopK;
                int32_t nh_n = 0;
                for (int32_t k = 0; k < kTopK; ++k) {
                    int32_t r = idx_ub.GetValue(base_k + k);
                    if (r >= 0 && r < M) {
                        hit_rows[ns][nh_n] = r;
                        hit_wts[ns][nh_n] = prob_f32.GetValue(base_k + k);
                        ++nh_n;
                    }
                }
                hit_cnt[ns] = nh_n;
                if (nh_n > 0) {
                    if (rows_used[ns]) {
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(ev_v_mte2[ns]);
                        rows_used[ns] = false;
                    }
                    for (int32_t j = 0; j < nh_n; ++j) {
                        AscendC::DataCopy(rows_nxt[j * kHidden], gm_perm[hit_rows[ns][j] * kHidden], kHidden);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(ev_mte2_v[ns]);
                }
            }

            const int32_t nh = hit_cnt[s];
            if (nh > 0) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ev_mte2_v[s]);
                AscendC::Cast(acc_f32, rows_cur[0], AscendC::RoundMode::CAST_NONE, kHidden);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Muls(acc_f32, acc_f32, hit_wts[s][0], kHidden);
                AscendC::PipeBarrier<PIPE_V>();
                for (int32_t j = 1; j < nh; ++j) {
                    AscendC::Cast(tmp_f32, rows_cur[j * kHidden], AscendC::RoundMode::CAST_NONE, kHidden);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Axpy(acc_f32, tmp_f32, hit_wts[s][j], kHidden);
                    AscendC::PipeBarrier<PIPE_V>();
                }
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(ev_v_mte2[s]);
                rows_used[s] = true;

                if (out_used[os]) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ev_mte3_v[os]);
                }
                AscendC::Cast(out_bf16, acc_f32, AscendC::RoundMode::CAST_ROUND, kHidden);
            } else {
                if (out_used[os]) {
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ev_mte3_v[os]);
                }
                AscendC::Duplicate(acc_f32, 0.0f, kHidden);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(out_bf16, acc_f32, AscendC::RoundMode::CAST_ROUND, kHidden);
            }

            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ev_v_mte3[os]);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ev_v_mte3[os]);
            AscendC::DataCopy(gm_out[(tb + i) * kHidden], out_bf16, kHidden);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(ev_mte3_v[os]);
            out_used[os] = true;
            ++g_iter;
        }

        if (rows_used[0]) AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(ev_v_mte2[0]);
        if (rows_used[1]) AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(ev_v_mte2[1]);
    }

    if (out_used[0]) AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ev_mte3_v[0]);
    if (out_used[1]) AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(ev_mte3_v[1]);
#endif
}

extern "C" void launch_fused_moe_unpermute(
    const void* permuted_tokens,
    const void* sorted_indices,
    const void* probs,
    void* out,
    int32_t T,
    int32_t M,
    int32_t nblk,
    void* stream)
{
    const int32_t blk = (T < nblk) ? ((T > 0) ? T : 1) : nblk;
    fused_moe_unpermute_kernel<<<blk, nullptr, stream>>>(
        reinterpret_cast<__gm__ bfloat16_t*>(reinterpret_cast<uintptr_t>(permuted_tokens)),
        reinterpret_cast<__gm__ int32_t*>(reinterpret_cast<uintptr_t>(sorted_indices)),
        reinterpret_cast<__gm__ bfloat16_t*>(reinterpret_cast<uintptr_t>(probs)),
        reinterpret_cast<__gm__ bfloat16_t*>(reinterpret_cast<uintptr_t>(out)),
        T, M);
}
