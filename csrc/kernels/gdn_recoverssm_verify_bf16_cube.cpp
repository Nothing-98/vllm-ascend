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

namespace {
using namespace gdn_recoverssm;
constexpr int32_t kCubeTile = 16;
constexpr int32_t kCubeTileElems = kCubeTile * kCubeTile;
constexpr int32_t kMaxOwnedHeads = 2;  // Three GQA heads split 2+1 over the AIV pair.
constexpr int32_t kValueRows = kWindow * kMaxOwnedHeads;
constexpr int32_t kValueElems = kValueRows * kHeadDim;
constexpr int32_t kNormElems = kValueRows * kFloatsPerBlock;

constexpr int32_t kCubeCores = 24;
constexpr int32_t kCubeDepth = 2;
constexpr float kCubeInvSqrt128 = 0x1.6a09e6p-4f;

// norm_mode: 0 = no fused norm, 1 = silu/swish, 2 = sigmoid.
template <int32_t kGqaRatio>
class GdnRecoverSSMVerifyBf16CubeKernel {
    struct UbLayout {
        alignas(kBlockBytes) float proj[2 * kValueElems], gram[kCubeTileElems], gates[kGateElems];
        alignas(kBlockBytes) bfloat16_t keys[kWindow * kHeadDim], values_bf16[kValueElems];
        alignas(kBlockBytes) float values[kValueElems], pred[kHeadDim], result[kHeadDim];
        alignas(kBlockBytes) bfloat16_t outputs[kValueElems];
        alignas(kBlockBytes) float records[kMaxOwnedHeads * kHeadUbPitch];
        alignas(kBlockBytes) bfloat16_t norm_z[kValueElems], norm_weight_bf[kHeadDim];
        alignas(kBlockBytes) float norm_weight_fp[kHeadDim], norm_x[kValueElems], norm_gate[kValueElems];
        alignas(kBlockBytes) float norm_exp[kValueElems], norm_square[kValueElems], norm_reductions[kNormElems];
        alignas(kBlockBytes) uint32_t norm_rstd_offsets[kValueRows];
        alignas(kBlockBytes) float norm_rstd_values[kValueRows], norm_rstd_blocks[kNormElems];
        alignas(kBlockBytes) float reduce_tmp[kHeadDim];
    };
public:
    static constexpr int32_t kStateN = kGqaRatio * kHeadDim;
    static constexpr int32_t kStateNBlocks = kStateN / kCubeTile;
    static constexpr uint32_t kStateElems = static_cast<uint32_t>(kStateN) * kHeadDim;
    static constexpr int64_t kProjWsElems = kCubeTile * kStateN;

    __aicore__ inline GdnRecoverSSMVerifyBf16CubeKernel() = default;

    __aicore__ inline void Init(
        GM_ADDR state_gm, GM_ADDR slots_gm, GM_ADDR packed_gm, GM_ADDR gate_gm,
        GM_ADDR yws_gm, GM_ADDR gws_gm, GM_ADDR v_gm, GM_ADDR replay_gm,
        GM_ADDR output_gm, GM_ADDR norm_z_gm, GM_ADDR norm_w_gm,
        int32_t pages, int64_t replay_stride, int32_t value_stride, float norm_eps,
        int32_t num_k_heads, int32_t prefetch_state, int32_t norm_mode, int32_t norm_weight_fp32)
    {
        pages_ = pages;
        replay_stride_ = replay_stride;
        value_stride_ = value_stride;
        norm_eps_ = norm_eps;
        num_k_heads_ = num_k_heads;
        num_v_heads_ = num_k_heads * kGqaRatio;
        out_row_stride_ = num_v_heads_ * kHeadDim;
        prefetch_state_ = (prefetch_state != 0);
        norm_mode_ = norm_mode;
        norm_weight_fp32_ = (norm_weight_fp32 != 0);

        state_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(state_gm));
        slots_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slots_gm));
        packed_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(packed_gm));
        gate_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(gate_gm));
        yws_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(yws_gm));
        gws_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(gws_gm));
        v_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(v_gm));
        replay_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(replay_gm));
        output_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output_gm));
        norm_z_raw_ = reinterpret_cast<__gm__ bfloat16_t*>(norm_z_gm);
        norm_w_raw_ = norm_w_gm;

        if ASCEND_IS_AIC {
            constexpr uint32_t kStateL1Bytes = kCubeDepth * kStateElems * sizeof(bfloat16_t);
            constexpr uint32_t kQkL1Bytes = kCubeTile * kHeadDim * sizeof(bfloat16_t);
            pipe_.InitBuffer(l1_buf_, kStateL1Bytes + kQkL1Bytes);
            pipe_.InitBuffer(l0a_buf_, kQkL1Bytes);
            pipe_.InitBuffer(l0b_buf_, 32u * static_cast<uint32_t>(kStateN) * sizeof(bfloat16_t));
            pipe_.InitBuffer(l0c_buf_, (kCubeTile * static_cast<uint32_t>(kStateN) + kCubeTileElems) * sizeof(float));
        }
        if ASCEND_IS_AIV {
            pipe_.InitBuffer(ub_, norm_mode_ ? sizeof(UbLayout) : offsetof(UbLayout, norm_z));
        }
    }

    __aicore__ inline void Process()
    {
        if ASCEND_IS_AIC {
            ProcessCube();
        }
        if ASCEND_IS_AIV {
            ProcessVec();
        }
    }

private:
    __aicore__ inline void LoadToL1(AscendC::LocalTensor<bfloat16_t>& dst,
                                    const AscendC::GlobalTensor<bfloat16_t>& src,
                                    uint16_t rows, uint16_t c0_stride)
    {
        AscendC::Nd2NzParams params;
        params.ndNum = 1;
        params.nValue = rows;
        params.dValue = kHeadDim;
        params.srcNdMatrixStride = 0;
        params.srcDValue = kHeadDim;
        params.dstNzC0Stride = c0_stride;
        params.dstNzNStride = 1;
        params.dstNzMatrixStride = 0;
        AscendC::DataCopy(dst, src, params);
    }

    __aicore__ inline void ProcessCube()
    {
        using namespace AscendC;

        auto state_l1 = l1_buf_.GetWithOffset<bfloat16_t>(kCubeDepth * kStateElems, 0);
        auto qk_l1 = l1_buf_.GetWithOffset<bfloat16_t>(kCubeTile * kHeadDim,
            kCubeDepth * kStateElems * sizeof(bfloat16_t));
        auto l0a = l0a_buf_.GetWithOffset<bfloat16_t>(kCubeTile * kHeadDim, 0);
        auto l0b = l0b_buf_.GetWithOffset<bfloat16_t>(32 * kStateN, 0);
        auto proj_l0c = l0c_buf_.GetWithOffset<float>(kCubeTile * kStateN, 0);
        auto gram_l0c = l0c_buf_.GetWithOffset<float>(kCubeTileElems, kCubeTile * kStateN * sizeof(float));

        const int32_t core = GetBlockIdx();
        const int32_t active_jobs = slots_.GetValue(0) * num_k_heads_;
        const int32_t active_waves = (active_jobs + kCubeCores - 1) / kCubeCores;

        if (active_jobs > 0) {
            InitConstValue(qk_l1, {1, 8, 0, static_cast<bfloat16_t>(0.0f)});
            PipeBarrier<PIPE_MTE2>();
        }

        const int32_t core_row = core / num_k_heads_;
        const int32_t core_head = core % num_k_heads_;
        const int32_t head_start = core_head * kStateN;
        if (prefetch_state_ && core < active_jobs) {
            const int32_t raw = slots_.GetValue((1 + core_row) * kMetaWidth);
            const int32_t base = slots_.GetValue((1 + core_row) * kMetaWidth + 1);
            if (raw > 0 && raw < pages_) {
                auto dst = state_l1[0];
                LoadToL1(dst, state_[(static_cast<int64_t>(base) + head_start) * kHeadDim], kStateN, kStateN);
            }
        }

        for (int32_t wave = 0; wave < active_waves; ++wave) {
            const int32_t job = wave * kCubeCores + core;
            if (job >= active_jobs) {
                continue;
            }
            const int32_t row = job / num_k_heads_;
            const int32_t raw = slots_.GetValue((1 + row) * kMetaWidth);
            const bool active = (raw > 0 && raw < pages_);
            const int32_t cur_slot = prefetch_state_ ? (wave & 1) : 0;

            if (active) {
                if (!prefetch_state_) {
                    const int32_t base = slots_.GetValue((1 + row) * kMetaWidth + 1);
                    auto dst = state_l1[0];
                    LoadToL1(dst,
                        state_[(static_cast<int64_t>(base) + (job % num_k_heads_) * kStateN) * kHeadDim],
                        kStateN, kStateN);
                }
                LoadToL1(qk_l1, packed_[job * gdn_recoverssm::kPackedElems], kPackedRows, kCubeTile);
            }
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID5);
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID5);

            if (prefetch_state_ && job + kCubeCores < active_jobs) {
                const int32_t next_job = job + kCubeCores;
                const int32_t next_row = next_job / num_k_heads_;
                const int32_t next_head = next_job % num_k_heads_;
                const int32_t next_raw = slots_.GetValue((1 + next_row) * kMetaWidth);
                const int32_t next_base = slots_.GetValue((1 + next_row) * kMetaWidth + 1);
                if (next_raw > 0 && next_raw < pages_) {
                    auto next_dst = state_l1[((wave + 1) & 1) * kStateElems];
                    LoadToL1(next_dst,
                        state_[(static_cast<int64_t>(next_base) + next_head * kStateN) * kHeadDim], kStateN, kStateN);
                }
            }

            if (active) {
                // GEMM 1: proj_l0c [16, kStateN] = qk_l1 [16, 128] @ state_l1 [kStateN, 128]^T, kStep = 32.
                const auto ld_a2 = gdn_recoverssm::MakeLoad2D(2);
                const auto ld_b = gdn_recoverssm::MakeLoad2D(kStateNBlocks);
                for (int32_t kb = 0; kb < 8; kb += 2) {
                    LoadData(l0a[0], qk_l1[kb * kCubeTileElems], ld_a2);
                    LoadData(l0b[0], state_l1[cur_slot * kStateElems + kb * kStateN * kCubeTile], ld_b);
                    PipeBarrier<PIPE_MTE1>();
                    LoadData(l0b[kStateNBlocks * kCubeTileElems],
                        state_l1[cur_slot * kStateElems + (kb + 1) * kStateN * kCubeTile], ld_b);
                    SetFlag<HardEvent::MTE1_M>(EVENT_ID5);
                    WaitFlag<HardEvent::MTE1_M>(EVENT_ID5);
                    MmadParams mm;
                    mm.m = kCubeTile;
                    mm.n = kStateN;
                    mm.k = 32;
                    mm.cmatrixInitVal = (kb == 0);
                    Mmad(proj_l0c, l0a, l0b, mm);
                    SetFlag<HardEvent::M_MTE1>(EVENT_ID5);
                    WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
                }

                // GEMM 2: gram_l0c [16, 16] = qk_l1 [16, 128] @ qk_l1 [16, 128]^T, kStep = 128.
                const auto ld_g8 = gdn_recoverssm::MakeLoad2D(8);
                LoadData(l0a[0], qk_l1[0], ld_g8);
                LoadData(l0b[0], qk_l1[0], ld_g8);
                SetFlag<HardEvent::MTE1_M>(EVENT_ID5);
                WaitFlag<HardEvent::MTE1_M>(EVENT_ID5);
                MmadParams mm_g;
                mm_g.m = kCubeTile;
                mm_g.n = kCubeTile;
                mm_g.k = kHeadDim;
                mm_g.cmatrixInitVal = true;
                Mmad(gram_l0c, l0a, l0b, mm_g);
                SetFlag<HardEvent::M_MTE1>(EVENT_ID5);
                WaitFlag<HardEvent::M_MTE1>(EVENT_ID5);
                SetFlag<HardEvent::M_FIX>(EVENT_ID5);
                WaitFlag<HardEvent::M_FIX>(EVENT_ID5);
            }

            if (wave >= kCubeDepth) {
                CrossCoreWaitFlag(6);
            }
            if (active) {
                const int32_t ws = core * kCubeDepth + (wave % kCubeDepth);
                FixpipeParamsV220 fp;
                fp.nSize = kStateN;
                fp.mSize = kCubeTile;
                fp.srcStride = kCubeTile;
                fp.dstStride = kStateN;
                fp.ndNum = 1;
                fp.quantPre = QuantMode_t::NoQuant;
                Fixpipe(yws_[static_cast<int64_t>(ws) * kProjWsElems], proj_l0c, fp);

                fp.nSize = kCubeTile;
                fp.dstStride = kCubeTile;
                Fixpipe(gws_[static_cast<int64_t>(ws) * kCubeTileElems], gram_l0c, fp);
            }
            CrossCoreSetFlag<2, PIPE_FIX>(5);
            PipeBarrier<PIPE_ALL>();
        }

        for (int32_t tail = 0; tail < kCubeDepth; ++tail) {
            if (core + kCubeCores * tail < active_jobs) {
                CrossCoreWaitFlag(6);
            }
        }
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void ProcessVec()
    {
        using namespace AscendC;

        auto proj = GDN_UB_VIEW(ub_, UbLayout, proj);
        auto gram = GDN_UB_VIEW(ub_, UbLayout, gram);
        auto gates = GDN_UB_VIEW(ub_, UbLayout, gates);
        auto keys = GDN_UB_VIEW(ub_, UbLayout, keys);
        auto values_bf16 = GDN_UB_VIEW(ub_, UbLayout, values_bf16);
        auto values = GDN_UB_VIEW(ub_, UbLayout, values);
        auto pred = GDN_UB_VIEW(ub_, UbLayout, pred);
        auto result = GDN_UB_VIEW(ub_, UbLayout, result);
        auto outputs = GDN_UB_VIEW(ub_, UbLayout, outputs);
        auto records = GDN_UB_VIEW(ub_, UbLayout, records);

        LocalTensor<bfloat16_t> norm_z, norm_weight_bf;
        LocalTensor<float> norm_weight_fp, norm_x, norm_gate, norm_exp, norm_square, norm_reductions,
            norm_rstd_values, norm_rstd_blocks, reduce_tmp;
        LocalTensor<uint32_t> norm_rstd_offsets;
        GlobalTensor<bfloat16_t> norm_z_gm;
        GlobalTensor<bfloat16_t> norm_w_bf_gm;
        GlobalTensor<float> norm_w_fp_gm;

        if (norm_mode_ != 0) {
            norm_z = GDN_UB_VIEW(ub_, UbLayout, norm_z);
            norm_weight_bf = GDN_UB_VIEW(ub_, UbLayout, norm_weight_bf);
            norm_weight_fp = GDN_UB_VIEW(ub_, UbLayout, norm_weight_fp);
            norm_x = GDN_UB_VIEW(ub_, UbLayout, norm_x);
            norm_gate = GDN_UB_VIEW(ub_, UbLayout, norm_gate);
            norm_exp = GDN_UB_VIEW(ub_, UbLayout, norm_exp);
            norm_square = GDN_UB_VIEW(ub_, UbLayout, norm_square);
            norm_reductions = GDN_UB_VIEW(ub_, UbLayout, norm_reductions);
            norm_rstd_offsets = GDN_UB_VIEW(ub_, UbLayout, norm_rstd_offsets);
            norm_rstd_values = GDN_UB_VIEW(ub_, UbLayout, norm_rstd_values);
            norm_rstd_blocks = GDN_UB_VIEW(ub_, UbLayout, norm_rstd_blocks);
            reduce_tmp = GDN_UB_VIEW(ub_, UbLayout, reduce_tmp);

            norm_z_gm.SetGlobalBuffer(norm_z_raw_);
            if (norm_weight_fp32_) {
                norm_w_fp_gm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(norm_w_raw_));
                DataCopyPad(norm_weight_fp, norm_w_fp_gm[0], DataCopyExtParams{1, kHeadDim * sizeof(float), 0, 0, 0},
                            DataCopyPadExtParams<float>{false, 0, 0, 0});
                SetFlag<HardEvent::MTE2_V>(0);
                WaitFlag<HardEvent::MTE2_V>(0);
            } else {
                norm_w_bf_gm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(norm_w_raw_));
                DataCopyPad(norm_weight_bf, norm_w_bf_gm[0],
                    DataCopyExtParams{1, kHeadDim * sizeof(bfloat16_t), 0, 0, 0},
                            DataCopyPadExtParams<bfloat16_t>{false, 0, 0, 0});
                SetFlag<HardEvent::MTE2_V>(0);
                WaitFlag<HardEvent::MTE2_V>(0);
                Cast(norm_weight_fp, norm_weight_bf, RoundMode::CAST_NONE, kHeadDim);
            }
            for (int32_t i = 0; i < kValueRows; ++i) {
                norm_rstd_offsets.SetValue(i, static_cast<uint32_t>(i * kBlockBytes));
            }
            SetFlag<HardEvent::S_V>(0);
            WaitFlag<HardEvent::S_V>(0);
        }

        // MIX_AIC_1_2 pairs two AIVs per Cube job. The sub-block ID splits the value heads.
        const int32_t group = GetBlockIdx() / 2;
        const int32_t sid = GetSubBlockIdx();
        const int32_t active_jobs = slots_.GetValue(0) * num_k_heads_;

        for (int32_t wave = 0, job = group; job < active_jobs; ++wave, job += kCubeCores) {
            int32_t first = 0;
            int32_t owned = 0;
            if constexpr (kGqaRatio == 2) {
                first = sid;
                owned = 1;
            } else {
                const int32_t part = sid ^ (wave & 1);
                first = part * kMaxOwnedHeads;
                owned = kMaxOwnedHeads - part;
            }
            const int32_t width = owned * kHeadDim;
            const int32_t row = job / num_k_heads_;
            const int32_t head = (job % num_k_heads_) * kGqaRatio + first;
            const int32_t m_off = (1 + row) * kMetaWidth;
            const int32_t page = slots_.GetValue(m_off);
            const int32_t begin = slots_.GetValue(m_off + 2);
            const int32_t end = slots_.GetValue(m_off + 3);
            const int32_t count = end - begin;
            const bool active = (page > 0 && page < pages_);

            if (active) {
                DataCopyPad(
                    gates,
                    gate_[static_cast<int64_t>(job) * kGateElems],
                    DataCopyExtParams{1, kGateElems * sizeof(float), 0, 0, 0},
                    DataCopyPadExtParams<float>{false, 0, 0, 0});
                DataCopyPad(
                    keys,
                    packed_[static_cast<int64_t>(job) * kPackedElems],
                    DataCopyExtParams{1, static_cast<uint32_t>(count * kHeadDim * sizeof(bfloat16_t)), 0, 0, 0},
                    DataCopyPadExtParams<bfloat16_t>{false, 0, 0, 0});
                DataCopyPad(
                    values_bf16,
                    v_[static_cast<int64_t>(begin) * value_stride_ + head * kHeadDim],
                    DataCopyExtParams{
                        static_cast<uint16_t>(count),
                        static_cast<uint32_t>(width * sizeof(bfloat16_t)),
                        static_cast<uint32_t>((value_stride_ - width) * sizeof(bfloat16_t)),
                        0,
                        0},
                    DataCopyPadExtParams<bfloat16_t>{false, 0, 0, 0});
            }

            CrossCoreWaitFlag(5);
            if (active) {
                const int32_t ws = group * kCubeDepth + (wave % kCubeDepth);
                DataCopyPad(
                    proj,
                    yws_[static_cast<int64_t>(ws) * kProjWsElems + first * kHeadDim],
                    DataCopyExtParams{
                        kPackedRows,
                        static_cast<uint32_t>(width * sizeof(float)),
                        static_cast<uint32_t>((kStateN - width) * sizeof(float)),
                        0,
                        0},
                    DataCopyPadExtParams<float>{false, 0, 0, 0});
                DataCopyPad(
                    gram,
                    gws_[static_cast<int64_t>(ws) * kCubeTileElems],
                    DataCopyExtParams{1, kCubeTileElems * sizeof(float), 0, 0, 0},
                    DataCopyPadExtParams<float>{false, 0, 0, 0});
            }
            CrossCoreSetFlag<2, PIPE_MTE2>(6);

            if (active) {
                SetFlag<HardEvent::MTE2_S>(0);
                WaitFlag<HardEvent::MTE2_S>(0);
                SetFlag<HardEvent::S_V>(0);
                WaitFlag<HardEvent::S_V>(0);
                Cast(values, values_bf16, RoundMode::CAST_NONE, count * width);

                float kn[kWindow], qn[kWindow];
                for (int32_t t = 0; t < count; ++t) {
                    kn[t] = gates.GetValue(kKeyNormOffset + t);
                    qn[t] = gates.GetValue(kQueryNormOffset + t);
                }
                for (int32_t h = 0; h < owned; ++h) {
                    const int32_t lane = first + h;
                    float decay[kWindow], beta[kWindow];
                    for (int32_t t = 0; t < count; ++t) {
                        decay[t] = gates.GetValue(t * kGateLanes + lane);
                        beta[t] = gates.GetValue(kBetaOffset + t * kGateLanes + lane);
                        records.SetValue(h * kHeadUbPitch + t * kRecordUbPitch + kDecayOffset, decay[t]);
                    }
                    SetFlag<HardEvent::S_V>(0);
                    WaitFlag<HardEvent::S_V>(0);

                    float prefix = 1.0f;
                    for (int32_t t = 0; t < count; ++t) {
                        prefix *= decay[t];
                        Muls(pred, proj[t * width + h * kHeadDim], prefix * kn[t], kHeadDim);
                        Muls(result, proj[(t + kWindow) * width + h * kHeadDim], prefix * qn[t], kHeadDim);
                        PipeBarrier<PIPE_V>();
                        for (int32_t j = 0; j < t; ++j) {
                            float weight = 1.0f;
                            for (int32_t k = j + 1; k <= t; ++k) {
                                weight *= decay[k];
                            }
                            auto previous = records[h * kHeadUbPitch + j * kRecordUbPitch];
                            Axpy(pred, previous, weight * gram.GetValue(j * kCubeTile + t) * kn[j] * kn[t], kHeadDim);
                            Axpy(result, previous,
                                weight * gram.GetValue(j * kCubeTile + t + kWindow) * kn[j] * qn[t], kHeadDim);
                            PipeBarrier<PIPE_V>();
                        }
                        auto c = records[h * kHeadUbPitch + t * kRecordUbPitch];
                        Sub(c, values[t * width + h * kHeadDim], pred, kHeadDim);
                        PipeBarrier<PIPE_V>();
                        Muls(c, c, beta[t], kHeadDim);
                        PipeBarrier<PIPE_V>();
                        Axpy(result, c, gram.GetValue(t * kCubeTile + t + kWindow) * kn[t] * qn[t], kHeadDim);
                        PipeBarrier<PIPE_V>();
                        Muls(result, result, kCubeInvSqrt128, kHeadDim);
                        PipeBarrier<PIPE_V>();
                        Cast(outputs[t * width + h * kHeadDim], result, RoundMode::CAST_RINT, kHeadDim);
                        Cast(c[kHeadDim], keys[t * kHeadDim], RoundMode::CAST_NONE, kHeadDim);
                        PipeBarrier<PIPE_V>();
                        Muls(c[kHeadDim], c[kHeadDim], kn[t], kHeadDim);
                        PipeBarrier<PIPE_V>();
                    }
                }
                PipeBarrier<PIPE_ALL>();
                if (count == kWindow) {
                    DataCopyPad(
                        replay_[static_cast<int64_t>(page) * replay_stride_ + head * kHeadGmPitch],
                        records,
                        DataCopyExtParams{static_cast<uint16_t>(owned * kWindow),
                            kRecordGmPitch * sizeof(float), 0, 0, 0});
                } else {
                    for (int32_t h = 0; h < owned; ++h) {
                        DataCopyPad(
                            replay_[static_cast<int64_t>(page) * replay_stride_ + (head + h) * kHeadGmPitch],
                            records[h * kHeadUbPitch],
                            DataCopyExtParams{static_cast<uint16_t>(count), kRecordGmPitch * sizeof(float), 0, 0, 0});
                    }
                }
            } else {
                Duplicate(outputs, static_cast<bfloat16_t>(0.0f), count * width);
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_MTE3>(0);
                WaitFlag<HardEvent::V_MTE3>(0);
            }

            if (norm_mode_ != 0) {
                DataCopyPad(
                    norm_z,
                    norm_z_gm[static_cast<int64_t>(begin) * out_row_stride_ + head * kHeadDim],
                    DataCopyExtParams{
                        static_cast<uint16_t>(count),
                        static_cast<uint32_t>(width * sizeof(bfloat16_t)),
                        static_cast<uint32_t>((out_row_stride_ - width) * sizeof(bfloat16_t)),
                        0,
                        0},
                    DataCopyPadExtParams<bfloat16_t>{false, 0, 0, 0});
                SetFlag<HardEvent::MTE2_V>(0);
                WaitFlag<HardEvent::MTE2_V>(0);

                const int32_t norm_elements = count * width;
                Cast(norm_x, outputs, RoundMode::CAST_NONE, norm_elements);
                Cast(norm_gate, norm_z, RoundMode::CAST_NONE, norm_elements);
                PipeBarrier<PIPE_V>();
                Mul(norm_square, norm_x, norm_x, norm_elements);
                Muls(norm_exp, norm_gate, -1.0f, norm_elements);
                PipeBarrier<PIPE_V>();
                Exp(norm_exp, norm_exp, norm_elements);
                PipeBarrier<PIPE_V>();
                Adds(norm_exp, norm_exp, 1.0f, norm_elements);
                PipeBarrier<PIPE_V>();
                if (norm_mode_ == 2) {
                    Duplicate(norm_gate, 1.0f, norm_elements);
                    PipeBarrier<PIPE_V>();
                }
                Div(norm_gate, norm_gate, norm_exp, norm_elements);
                PipeBarrier<PIPE_V>();

                const int32_t norm_rows = count * owned;
                Duplicate(norm_reductions, 0.0f, kNormElems);
                PipeBarrier<PIPE_V>();
                for (int32_t i = 0; i < norm_rows; ++i) {
                    ReduceSum(norm_reductions[i * kFloatsPerBlock], norm_square[i * kHeadDim], reduce_tmp, kHeadDim);
                    PipeBarrier<PIPE_V>();
                }
                Muls(norm_reductions, norm_reductions, 1.0f / kHeadDim, kNormElems);
                PipeBarrier<PIPE_V>();
                Adds(norm_reductions, norm_reductions, norm_eps_, kNormElems);
                PipeBarrier<PIPE_V>();
                // Match the FP32 inverse standard deviation used by the standalone RMSNorm.
                Sqrt(norm_reductions, norm_reductions, kNormElems);
                Duplicate(norm_rstd_blocks, 1.0f, kNormElems);
                PipeBarrier<PIPE_V>();
                Div(norm_reductions, norm_rstd_blocks, norm_reductions, kNormElems);
                PipeBarrier<PIPE_V>();
                Gather(norm_rstd_values, norm_reductions, norm_rstd_offsets, uint32_t(0), kValueRows);
                PipeBarrier<PIPE_V>();
                Brcb(norm_rstd_blocks, norm_rstd_values, 1, BrcbRepeatParams(1, 8));
                PipeBarrier<PIPE_V>();
                for (int32_t i = 0; i < norm_rows; ++i) {
                    const int32_t r = i * kHeadDim;
                    Mul(norm_exp[r], norm_x[r], norm_rstd_blocks[i * kFloatsPerBlock], 64, 2,
                        BinaryRepeatParams(1, 1, 0, 8, 8, 0));
                    PipeBarrier<PIPE_V>();
                    Mul(norm_x[r], norm_exp[r], norm_weight_fp, kHeadDim);
                    PipeBarrier<PIPE_V>();
                }
                Mul(norm_x, norm_x, norm_gate, norm_elements);
                PipeBarrier<PIPE_V>();
                Cast(outputs, norm_x, RoundMode::CAST_RINT, norm_elements);
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_MTE3>(0);
                WaitFlag<HardEvent::V_MTE3>(0);
            }

            DataCopyPad(
                output_[static_cast<int64_t>(begin * num_v_heads_ + head) * kHeadDim],
                outputs,
                DataCopyExtParams{
                    static_cast<uint16_t>(count),
                    static_cast<uint32_t>(width * sizeof(bfloat16_t)),
                    0,
                    static_cast<uint32_t>((out_row_stride_ - width) * sizeof(bfloat16_t)),
                    0});
            PipeBarrier<PIPE_ALL>();
        }
        PipeBarrier<PIPE_ALL>();
    }

    AscendC::TPipe pipe_;
    AscendC::TBuf<AscendC::TPosition::A1> l1_buf_;
    AscendC::TBuf<AscendC::TPosition::A2> l0a_buf_;
    AscendC::TBuf<AscendC::TPosition::B2> l0b_buf_;
    AscendC::TBuf<AscendC::TPosition::CO1> l0c_buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> ub_;

    AscendC::GlobalTensor<bfloat16_t> state_;
    AscendC::GlobalTensor<int32_t> slots_;
    AscendC::GlobalTensor<bfloat16_t> packed_;
    AscendC::GlobalTensor<float> gate_;
    AscendC::GlobalTensor<float> yws_;
    AscendC::GlobalTensor<float> gws_;
    AscendC::GlobalTensor<bfloat16_t> v_;
    AscendC::GlobalTensor<float> replay_;
    AscendC::GlobalTensor<bfloat16_t> output_;
    __gm__ bfloat16_t* norm_z_raw_{nullptr};
    GM_ADDR norm_w_raw_{nullptr};

    int32_t pages_{0}, value_stride_{0}, norm_mode_{0};
    int32_t num_k_heads_{}, num_v_heads_{}, out_row_stride_{};
    int64_t replay_stride_{0};
    float norm_eps_{1e-6f};
    bool prefetch_state_{false}, norm_weight_fp32_{false};
};

}  // namespace

#define DEFINE_GDN_VERIFY_BF16_CUBE_KERNEL(GQA)                                                              \
    extern "C" __global__ __aicore__ void gdn_recoverssm_verify_bf16_cube_gqa##GQA##_kernel(                 \
        GM_ADDR state, GM_ADDR slots, GM_ADDR packed, GM_ADDR gate,                                          \
        GM_ADDR yws, GM_ADDR gws, GM_ADDR v, GM_ADDR replay,                                                 \
        GM_ADDR output, GM_ADDR norm_z, GM_ADDR norm_w,                                                      \
        int32_t pages, int64_t replay_stride, int32_t value_stride, float norm_eps,                          \
        int32_t num_k_heads, int32_t prefetch_state, int32_t norm_mode, int32_t norm_weight_fp32)            \
    {                                                                                                        \
        KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);                                                   \
        GdnRecoverSSMVerifyBf16CubeKernel<GQA> op;                                                           \
        op.Init(state, slots, packed, gate, yws, gws, v, replay, output, norm_z, norm_w,                     \
                pages, replay_stride, value_stride, norm_eps, num_k_heads, prefetch_state, norm_mode,        \
                norm_weight_fp32);                                                                           \
        op.Process();                                                                                        \
    }

DEFINE_GDN_VERIFY_BF16_CUBE_KERNEL(2)
DEFINE_GDN_VERIFY_BF16_CUBE_KERNEL(3)

#endif  // !defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220)

namespace vllm_ascend {

extern void gdn_recoverssm_verify_bf16_cube_impl(
    void* stream, void* state, void* slots, void* packed, void* gate,
    void* yws, void* gws, void* v, void* replay, void* output, void* norm_z, void* norm_w,
    int32_t pages, int64_t replay_stride, int32_t value_stride, float norm_eps,
    int32_t num_k_heads, int32_t gqa_ratio,
    bool prefetch_state, int32_t norm_mode, bool norm_weight_fp32)
{
#if !defined(ASCEND_PLATFORM_310P) && (!defined(__CCE_AICORE__) || (__CCE_AICORE__ >= 220))
    if (gqa_ratio == 2) {
        gdn_recoverssm_verify_bf16_cube_gqa2_kernel<<<kCubeCores, nullptr, stream>>>(
            state, slots, packed, gate, yws, gws, v, replay, output, norm_z, norm_w,
            pages, replay_stride, value_stride, norm_eps, num_k_heads,
            prefetch_state ? 1 : 0, norm_mode, norm_weight_fp32 ? 1 : 0);
    } else {
        gdn_recoverssm_verify_bf16_cube_gqa3_kernel<<<kCubeCores, nullptr, stream>>>(
            state, slots, packed, gate, yws, gws, v, replay, output, norm_z, norm_w,
            pages, replay_stride, value_stride, norm_eps, num_k_heads,
            prefetch_state ? 1 : 0, norm_mode, norm_weight_fp32 ? 1 : 0);
    }
#endif
}

}  // namespace vllm_ascend
