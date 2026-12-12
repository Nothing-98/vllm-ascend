/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "gdn_recoverssm_common.h"
#include "types.h"

#if !defined(ASCEND_PLATFORM_310P) && (!defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220))

class GdnRecoverSSMStepMetaKernel {
public:
    static constexpr int32_t kMetaElems = (2 * gdn_recoverssm::kMaxRows + 1) * gdn_recoverssm::kMetaWidth;

    __aicore__ inline void Init(
        GM_ADDR starts_gm,
        GM_ADDR slots_gm,
        GM_ADDR meta_gm,
        int32_t tokens,
        int32_t rows,
        int32_t index_stride,
        int32_t pages,
        int32_t page_rows,
        int32_t write_row_map)
    {
        tokens_ = tokens;
        rows_ = rows;
        index_stride_ = index_stride;
        pages_ = pages;
        page_rows_ = page_rows;
        write_row_map_ = write_row_map;

        starts_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(starts_gm));
        slots_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slots_gm));
        meta_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(meta_gm));
        pipe_.InitBuffer(ub_, kMetaElems * sizeof(int32_t));
    }

    __aicore__ inline void Process()
    {
        using namespace AscendC;
        auto meta_ub = ub_.GetWithOffset<int32_t>(kMetaElems, 0);
        const int32_t clamped_rows = rows_ < gdn_recoverssm::kMaxRows ? rows_ : gdn_recoverssm::kMaxRows;
        int32_t total = 0;

        for (int32_t row = 0; row < clamped_rows; ++row) {
            const int32_t begin = starts_.GetValue(row);
            const int32_t end = starts_.GetValue(row + 1);
            const bool valid = (begin >= 0) && (end <= tokens_) && (end > begin) &&
                (end - begin <= gdn_recoverssm::kWindow);
            const int32_t map_off = (clamped_rows + 1 + row) * gdn_recoverssm::kMetaWidth;
            if (valid) {
                const int32_t page = slots_.GetValue(row * index_stride_);
                const int32_t c = page < 0 ? 0 : (page > pages_ - 1 ? pages_ - 1 : page);
                const int32_t m_off = (1 + total) * gdn_recoverssm::kMetaWidth;
                meta_ub.SetValue(m_off + 0, page);
                meta_ub.SetValue(m_off + 1, c * page_rows_);
                meta_ub.SetValue(m_off + 2, begin);
                meta_ub.SetValue(m_off + 3, end);
                if (write_row_map_ != 0) {
                    meta_ub.SetValue(map_off, total);
                }
                ++total;
            } else if (write_row_map_ != 0) {
                meta_ub.SetValue(map_off, -1);
            }
        }
        meta_ub.SetValue(0, total);
        SetFlag<HardEvent::S_MTE3>(0);
        WaitFlag<HardEvent::S_MTE3>(0);
        const int32_t out_elems = (write_row_map_ != 0 ? (2 * clamped_rows + 1) : (clamped_rows + 1)) *
            gdn_recoverssm::kMetaWidth;
        DataCopyExtParams p = {1, static_cast<uint32_t>(out_elems * sizeof(int32_t)), 0, 0, 0};
        DataCopyPad(meta_[0], meta_ub[0], p);
        PipeBarrier<PIPE_ALL>();
    }

private:
    AscendC::TPipe pipe_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub_;
    AscendC::GlobalTensor<int32_t> starts_;
    AscendC::GlobalTensor<int32_t> slots_;
    AscendC::GlobalTensor<int32_t> meta_;
    int32_t tokens_{0};
    int32_t rows_{0};
    int32_t index_stride_{1};
    int32_t pages_{0};
    int32_t page_rows_{0};
    int32_t write_row_map_{0};
};

class GdnRecoverSSMPackVerifyKernel {
    static constexpr int32_t kMaxHeads = 32;
    static constexpr int32_t kNormElems = gdn_recoverssm::kPackedRows * gdn_recoverssm::kFloatsPerBlock;
    static constexpr int32_t kAbStride = gdn_recoverssm::kBlockBytes / sizeof(bfloat16_t);
    static constexpr int32_t kAbPlane = gdn_recoverssm::kWindow * kAbStride;
    struct UbLayout {
        alignas(gdn_recoverssm::kBlockBytes) bfloat16_t qk_bf[gdn_recoverssm::kPackedElems];
        alignas(gdn_recoverssm::kBlockBytes) float qk_fp[gdn_recoverssm::kPackedElems];
        alignas(gdn_recoverssm::kBlockBytes) float reduce_tmp[gdn_recoverssm::kHeadDim], norm_tmp[kNormElems];
        alignas(gdn_recoverssm::kBlockBytes) bfloat16_t ab_bf[2 * kAbPlane];
        alignas(gdn_recoverssm::kBlockBytes) float ab_fp[2 * kAbPlane], a_vec[gdn_recoverssm::kGateGroup];
        alignas(gdn_recoverssm::kBlockBytes) float b_vec[gdn_recoverssm::kGateGroup];
        alignas(gdn_recoverssm::kBlockBytes) float alog_vec[gdn_recoverssm::kGateGroup];
        alignas(gdn_recoverssm::kBlockBytes) float bias_vec[gdn_recoverssm::kGateGroup];
        alignas(gdn_recoverssm::kBlockBytes) float x_vec[gdn_recoverssm::kGateGroup];
        alignas(gdn_recoverssm::kBlockBytes) float sp_vec[gdn_recoverssm::kGateGroup];
        alignas(gdn_recoverssm::kBlockBytes) float gates_ub[gdn_recoverssm::kGateElems], alog_ub[kMaxHeads];
        alignas(gdn_recoverssm::kBlockBytes) float bias_ub[kMaxHeads];
    };
public:
    __aicore__ inline void Init(
        GM_ADDR q_gm, GM_ADDR k_gm, GM_ADDR a_gm, GM_ADDR b_gm,
        GM_ADDR alog_gm, GM_ADDR bias_gm, GM_ADDR meta_gm, GM_ADDR packed_gm, GM_ADDR gates_gm,
        int32_t q_stride, int32_t k_stride, int32_t a_stride, int32_t b_stride,
        int32_t num_k_heads, int32_t gqa_ratio,
        int32_t precomputed_exp, int32_t alog_bf16, int32_t bias_bf16)
    {
        q_stride_ = q_stride;
        k_stride_ = k_stride;
        a_stride_ = a_stride;
        b_stride_ = b_stride;
        num_k_heads_ = num_k_heads;
        gqa_ratio_ = gqa_ratio;
        num_v_heads_ = num_k_heads * gqa_ratio;
        precomputed_exp_ = (precomputed_exp != 0);
        alog_bf16_ = (alog_bf16 != 0);
        bias_bf16_ = (bias_bf16 != 0);

        q_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(q_gm));
        k_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(k_gm));
        a_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(a_gm));
        b_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(b_gm));
        alog_f32_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(alog_gm));
        alog_bf_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(alog_gm));
        bias_f32_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(bias_gm));
        bias_bf_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(bias_gm));
        meta_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(meta_gm));
        packed_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(packed_gm));
        gates_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(gates_gm));

        pipe_.InitBuffer(ub_, sizeof(UbLayout));
    }

    __aicore__ inline void Process()
    {
        using namespace AscendC;

        using namespace gdn_recoverssm;
        auto qk_bf = GDN_UB_VIEW(ub_, UbLayout, qk_bf);
        auto qk_fp = GDN_UB_VIEW(ub_, UbLayout, qk_fp);
        auto reduce_tmp = GDN_UB_VIEW(ub_, UbLayout, reduce_tmp);
        auto norm_tmp = GDN_UB_VIEW(ub_, UbLayout, norm_tmp);
        auto ab_bf = GDN_UB_VIEW(ub_, UbLayout, ab_bf);
        auto ab_fp = GDN_UB_VIEW(ub_, UbLayout, ab_fp);
        auto a_vec = GDN_UB_VIEW(ub_, UbLayout, a_vec);
        auto b_vec = GDN_UB_VIEW(ub_, UbLayout, b_vec);
        auto alog_vec = GDN_UB_VIEW(ub_, UbLayout, alog_vec);
        auto bias_vec = GDN_UB_VIEW(ub_, UbLayout, bias_vec);
        auto x_vec = GDN_UB_VIEW(ub_, UbLayout, x_vec);
        auto sp_vec = GDN_UB_VIEW(ub_, UbLayout, sp_vec);
        auto gates_ub = GDN_UB_VIEW(ub_, UbLayout, gates_ub);
        auto alog_ub = GDN_UB_VIEW(ub_, UbLayout, alog_ub);
        auto bias_ub = GDN_UB_VIEW(ub_, UbLayout, bias_ub);

        const int32_t vid = GetBlockIdx();
        const int32_t block_num = GetBlockNum();
        const int32_t total_jobs = meta_.GetValue(0) * num_k_heads_;

        if (vid < total_jobs) {
            Duplicate(alog_ub, 0.0f, kMaxHeads);
            Duplicate(bias_ub, 0.0f, kMaxHeads);
            Duplicate(ab_bf, static_cast<bfloat16_t>(0.0f), 2 * kMaxHeads);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE2>(0);
            WaitFlag<HardEvent::V_MTE2>(0);

            if (alog_bf16_) {
                DataCopyPad(ab_bf[0], alog_bf_[0],
                            DataCopyExtParams{1, static_cast<uint32_t>(num_v_heads_ * sizeof(bfloat16_t)), 0, 0, 0},
                            DataCopyPadExtParams<bfloat16_t>{false, 0, 0, 0});
            } else {
                DataCopyPad(alog_ub, alog_f32_[0],
                            DataCopyExtParams{1, static_cast<uint32_t>(num_v_heads_ * sizeof(float)), 0, 0, 0},
                            DataCopyPadExtParams<float>{false, 0, 0, 0});
            }
            if (bias_bf16_) {
                DataCopyPad(ab_bf[kMaxHeads], bias_bf_[0],
                            DataCopyExtParams{1, static_cast<uint32_t>(num_v_heads_ * sizeof(bfloat16_t)), 0, 0, 0},
                            DataCopyPadExtParams<bfloat16_t>{false, 0, 0, 0});
            } else {
                DataCopyPad(bias_ub, bias_f32_[0],
                            DataCopyExtParams{1, static_cast<uint32_t>(num_v_heads_ * sizeof(float)), 0, 0, 0},
                            DataCopyPadExtParams<float>{false, 0, 0, 0});
            }
            SetFlag<HardEvent::MTE2_V>(0);
            WaitFlag<HardEvent::MTE2_V>(0);

            if (alog_bf16_) {
                Cast(alog_ub, ab_bf[0], RoundMode::CAST_NONE, kMaxHeads);
            }
            if (bias_bf16_) {
                Cast(bias_ub, ab_bf[kMaxHeads], RoundMode::CAST_NONE, kMaxHeads);
            }
            PipeBarrier<PIPE_V>();
            if (!precomputed_exp_) {
                Exp(alog_ub, alog_ub, kMaxHeads);
                PipeBarrier<PIPE_V>();
            }
            SetFlag<HardEvent::V_S>(0);
            WaitFlag<HardEvent::V_S>(0);
        }

        for (int32_t job = vid; job < total_jobs; job += block_num) {
            const int32_t compact_row = job / num_k_heads_;
            const int32_t head = job % num_k_heads_;
            const int32_t m_off = (1 + compact_row) * gdn_recoverssm::kMetaWidth;
            const int32_t begin = meta_.GetValue(m_off + 2);
            const int32_t end = meta_.GetValue(m_off + 3);
            const int32_t count = end - begin;

            Duplicate(qk_bf, static_cast<bfloat16_t>(0.0f), kPackedElems);
            Duplicate(ab_bf, static_cast<bfloat16_t>(0.0f), 2 * kAbPlane);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE2>(0);
            WaitFlag<HardEvent::V_MTE2>(0);

            LoadHead(qk_bf, k_, begin, head, count, k_stride_);
            LoadHead(qk_bf[kPackedElems / 2], q_, begin, head, count, q_stride_);
            for (int32_t t = 0; t < count; ++t) {
                DataCopyPad(
                    ab_bf[t * kAbStride],
                    a_[static_cast<int64_t>(begin + t) * a_stride_ + head * gqa_ratio_],
                    DataCopyExtParams{1, static_cast<uint32_t>(gqa_ratio_ * sizeof(bfloat16_t)), 0, 0, 0},
                    DataCopyPadExtParams<bfloat16_t>{false, 0, 0, 0});
                DataCopyPad(
                    ab_bf[kAbPlane + t * kAbStride],
                    b_[static_cast<int64_t>(begin + t) * b_stride_ + head * gqa_ratio_],
                    DataCopyExtParams{1, static_cast<uint32_t>(gqa_ratio_ * sizeof(bfloat16_t)), 0, 0, 0},
                    DataCopyPadExtParams<bfloat16_t>{false, 0, 0, 0});
            }
            SetFlag<HardEvent::MTE2_MTE3>(0);
            WaitFlag<HardEvent::MTE2_MTE3>(0);
            DataCopyPad(
                packed_[static_cast<int64_t>(job) * kPackedElems],
                qk_bf,
                DataCopyExtParams{1, kPackedElems * sizeof(bfloat16_t), 0, 0, 0});

            SetFlag<HardEvent::MTE2_V>(0);
            WaitFlag<HardEvent::MTE2_V>(0);
            Cast(qk_fp, qk_bf, RoundMode::CAST_NONE, kPackedElems);
            Cast(ab_fp, ab_bf, RoundMode::CAST_NONE, 2 * kAbPlane);
            PipeBarrier<PIPE_V>();
            Mul(qk_fp, qk_fp, qk_fp, kPackedElems);
            PipeBarrier<PIPE_V>();
            for (int32_t p = 0; p < kPackedRows; ++p) {
                ReduceSum(norm_tmp[p * kFloatsPerBlock], qk_fp[p * kHeadDim], reduce_tmp, kHeadDim);
                PipeBarrier<PIPE_V>();
            }
            Adds(norm_tmp, norm_tmp, 1e-6f, kNormElems);
            PipeBarrier<PIPE_V>();
            Sqrt(norm_tmp, norm_tmp, kNormElems);
            Duplicate(reduce_tmp, 1.0f, kNormElems);
            PipeBarrier<PIPE_V>();
            Div(norm_tmp, reduce_tmp, norm_tmp, kNormElems);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_S>(0);
            WaitFlag<HardEvent::V_S>(0);

            for (int32_t t = 0; t < kWindow; ++t) {
                for (int32_t l = 0; l < kGateLanes; ++l) {
                    const int32_t idx = t * kGateLanes + l;
                    const bool act = (t < count) && (l < gqa_ratio_);
                    a_vec.SetValue(idx, act ? ab_fp.GetValue(t * kAbStride + l) : 0.0f);
                    b_vec.SetValue(idx, act ? ab_fp.GetValue(kAbPlane + t * kAbStride + l) : 0.0f);
                    alog_vec.SetValue(idx, (l < gqa_ratio_) ? alog_ub.GetValue(head * gqa_ratio_ + l) : 1.0f);
                    bias_vec.SetValue(idx, (l < gqa_ratio_) ? bias_ub.GetValue(head * gqa_ratio_ + l) : 0.0f);
                }
            }
            SetFlag<HardEvent::S_V>(0);
            WaitFlag<HardEvent::S_V>(0);

            Add(x_vec, a_vec, bias_vec, kGateGroup);
            PipeBarrier<PIPE_V>();
            Mins(sp_vec, x_vec, 20.0f, kGateGroup);
            PipeBarrier<PIPE_V>();
            Exp(sp_vec, sp_vec, kGateGroup);
            PipeBarrier<PIPE_V>();
            Adds(sp_vec, sp_vec, 1.0f, kGateGroup);
            PipeBarrier<PIPE_V>();
            Ln(sp_vec, sp_vec, kGateGroup);
            PipeBarrier<PIPE_V>();
            Max(sp_vec, sp_vec, x_vec, kGateGroup);
            PipeBarrier<PIPE_V>();
            Mul(sp_vec, sp_vec, alog_vec, kGateGroup);
            PipeBarrier<PIPE_V>();
            Muls(sp_vec, sp_vec, -1.0f, kGateGroup);
            PipeBarrier<PIPE_V>();
            Exp(gates_ub[0], sp_vec, kGateGroup);

            Muls(b_vec, b_vec, -1.0f, kGateGroup);
            PipeBarrier<PIPE_V>();
            Exp(b_vec, b_vec, kGateGroup);
            PipeBarrier<PIPE_V>();
            Adds(b_vec, b_vec, 1.0f, kGateGroup);
            PipeBarrier<PIPE_V>();
            Duplicate(x_vec, 1.0f, kGateGroup);
            PipeBarrier<PIPE_V>();
            Div(gates_ub[kBetaOffset], x_vec, b_vec, kGateGroup);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_S>(0);
            WaitFlag<HardEvent::V_S>(0);

            for (int32_t p = 0; p < kPackedRows; ++p) {
                gates_ub.SetValue(kKeyNormOffset + p, norm_tmp.GetValue(p * kFloatsPerBlock));
            }
            SetFlag<HardEvent::S_MTE3>(0);
            WaitFlag<HardEvent::S_MTE3>(0);
            DataCopyPad(
                gates_[static_cast<int64_t>(job) * kGateElems],
                gates_ub,
                DataCopyExtParams{1, kGateElems * sizeof(float), 0, 0, 0});
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    __aicore__ inline void LoadHead(AscendC::LocalTensor<bfloat16_t> dst, AscendC::GlobalTensor<bfloat16_t> src,
                                    int32_t begin, int32_t head, int32_t count, int32_t stride)
    {
        using gdn_recoverssm::kHeadDim;
        AscendC::DataCopyPad(dst, src[static_cast<int64_t>(begin) * stride + head * kHeadDim],
            AscendC::DataCopyExtParams{static_cast<uint16_t>(count), kHeadDim * sizeof(bfloat16_t),
                static_cast<uint32_t>((stride - kHeadDim) * sizeof(bfloat16_t)), 0, 0},
            AscendC::DataCopyPadExtParams<bfloat16_t>{false, 0, 0, 0});
    }

    AscendC::TPipe pipe_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub_;
    AscendC::GlobalTensor<bfloat16_t> q_, k_, a_, b_, alog_bf_, bias_bf_, packed_;
    AscendC::GlobalTensor<float> alog_f32_, bias_f32_, gates_;
    AscendC::GlobalTensor<int32_t> meta_;
    int32_t q_stride_{0}, k_stride_{0}, a_stride_{0}, b_stride_{0};
    int32_t num_k_heads_{}, gqa_ratio_{}, num_v_heads_{};
    bool precomputed_exp_{false}, alog_bf16_{false}, bias_bf16_{false};
};

extern "C" __global__ __aicore__ void gdn_recoverssm_step_meta_kernel(
    GM_ADDR starts, GM_ADDR slots, GM_ADDR meta,
    int32_t tokens, int32_t rows, int32_t index_stride,
    int32_t pages, int32_t page_rows, int32_t write_row_map)
{
    GdnRecoverSSMStepMetaKernel op;
    op.Init(starts, slots, meta, tokens, rows, index_stride, pages, page_rows, write_row_map);
    op.Process();
}

extern "C" __global__ __aicore__ void gdn_recoverssm_pack_verify_kernel(
    GM_ADDR q, GM_ADDR k, GM_ADDR a, GM_ADDR b, GM_ADDR alog, GM_ADDR bias,
    GM_ADDR meta, GM_ADDR packed, GM_ADDR gates,
    int32_t q_stride, int32_t k_stride, int32_t a_stride, int32_t b_stride,
    int32_t num_k_heads, int32_t gqa_ratio,
    int32_t precomputed_exp, int32_t alog_bf16, int32_t bias_bf16)
{
    GdnRecoverSSMPackVerifyKernel op;
    op.Init(q, k, a, b, alog, bias, meta, packed, gates,
            q_stride, k_stride, a_stride, b_stride, num_k_heads, gqa_ratio,
            precomputed_exp, alog_bf16, bias_bf16);
    op.Process();
}

#endif  // !defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220)

namespace vllm_ascend {

extern void gdn_recoverssm_step_meta_impl(
    void* stream, void* starts, void* slots, void* meta,
    int32_t tokens, int32_t rows, int32_t index_stride,
    int32_t pages, int32_t page_rows, int32_t write_row_map)
{
#if !defined(ASCEND_PLATFORM_310P) && (!defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220))
    gdn_recoverssm_step_meta_kernel<<<1, nullptr, stream>>>(
        starts, slots, meta, tokens, rows, index_stride, pages, page_rows, write_row_map);
#endif
}

extern void gdn_recoverssm_pack_verify_impl(
    void* stream, void* q, void* k, void* a, void* b, void* alog, void* bias,
    void* meta, void* packed, void* gates,
    int32_t q_stride, int32_t k_stride, int32_t a_stride, int32_t b_stride,
    int32_t num_k_heads, int32_t gqa_ratio,
    bool precomputed_exp, bool alog_bf16, bool bias_bf16, uint32_t block_dim)
{
#if !defined(ASCEND_PLATFORM_310P) && (!defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220))
    gdn_recoverssm_pack_verify_kernel<<<block_dim, nullptr, stream>>>(
        q, k, a, b, alog, bias, meta, packed, gates,
        q_stride, k_stride, a_stride, b_stride, num_k_heads, gqa_ratio,
        precomputed_exp ? 1 : 0, alog_bf16 ? 1 : 0, bias_bf16 ? 1 : 0);
#endif
}

}  // namespace vllm_ascend
