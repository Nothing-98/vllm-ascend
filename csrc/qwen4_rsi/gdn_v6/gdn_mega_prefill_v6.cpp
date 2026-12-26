#include "kernel_operator.h"

namespace {
constexpr uint32_t CHUNK_T = 64;
constexpr uint32_t KD = 128;
constexpr uint32_t VD = 128;
constexpr uint32_t HALF_V = 64;
constexpr uint32_t HALF_BT = 32;
constexpr uint32_t K_CONV = 4;
constexpr uint32_t CONV_HIST = 3; // K_CONV - 1

// Strictly 8 CrossCore flags (0..7) for 1-AIC:2-AIV MIX
constexpr uint16_t FLAG_QKV_READY    = 0; // AIV -> AIC (ws_kq & ws_kvb ready)
constexpr uint16_t FLAG_KKT_QK_READY = 1; // AIC -> AIV (ws_kkt_qk = [K@K^T; Q@K^T] ready)
constexpr uint16_t FLAG_A32_READY    = 2; // AIV -> AIC (ws_a32 = [D_top; D_bot; -L_bl] & ws_amask & ws_h ready)
constexpr uint16_t FLAG_WQH_U_READY  = 3; // AIC -> AIV (ws_wqh = [W@H; Q@H] & ws_u = U ready)
constexpr uint16_t FLAG_VNEW_S_READY = 4; // AIV -> AIC (ws_vnew[1] = V_new_scaled ready)
constexpr uint16_t FLAG_VNEW_READY   = 5; // AIV -> AIC (ws_vnew[0] = V_new ready)
constexpr uint16_t FLAG_HD_READY     = 6; // AIC -> AIV (ws_hd = K^T @ V_new_s ready)
constexpr uint16_t FLAG_OI_READY     = 7; // AIC -> AIV (ws_oi = A_mask @ V_new ready)

// Per-AIC L2-resident workspace sizes (total ~248 KB/AIC x 24 AIC = 5.95 MB < 8.25 MB L2!)
constexpr int64_t WS_KQ_ELEMS     = 2 * CHUNK_T * KD;    // 16384 bf16 (32 KB): [K(64x128); Q(64x128)]
constexpr int64_t WS_KVB_ELEMS    = 2 * CHUNK_T * VD;    // 16384 bf16 (32 KB): [K_be(64x128); V_b(64x128)]
constexpr int64_t WS_KKT_QK_ELEMS = 2 * CHUNK_T * CHUNK_T; // 8192 fp32 (32 KB): [K@K^T; Q@K^T]
constexpr int64_t WS_X64_ELEMS    = CHUNK_T * CHUNK_T;   // 4096 bf16 (8 KB): -L (strictly lower-tri)
constexpr int64_t WS_AMASK_ELEMS  = CHUNK_T * CHUNK_T;   // 4096 bf16 (8 KB)
constexpr int64_t WS_H_ELEMS      = KD * VD;             // 16384 bf16 (32 KB)
constexpr int64_t WS_WQH_ELEMS    = 2 * CHUNK_T * VD;    // 16384 fp32 (64 KB): [W@H; Q@H]
constexpr int64_t WS_U_ELEMS      = CHUNK_T * VD;        // 8192 fp32 (32 KB): U = A @ V_b
constexpr int64_t WS_VNEW_ELEMS   = 2 * CHUNK_T * VD;    // 16384 bf16 (32 KB): [V_new; V_new_s]
constexpr int64_t WS_HD_ELEMS     = KD * VD;             // 16384 fp32 (64 KB)
constexpr int64_t WS_OI_ELEMS     = CHUNK_T * VD;        // 8192 fp32 (32 KB)
// Total per-AIC byte stride (all 512B aligned; 2x ping-pong slots for gWsKq & gWsKvb!)
constexpr int64_t WS_OFF_KQ     = 0;
constexpr int64_t WS_OFF_KVB    = WS_OFF_KQ     + 2 * WS_KQ_ELEMS * 2;  // 64 KB (2 slots x 32 KB)
constexpr int64_t WS_OFF_KKT_QK = WS_OFF_KVB    + 2 * WS_KVB_ELEMS * 2; // 128 KB (2 slots x 32 KB)
constexpr int64_t WS_OFF_X64    = WS_OFF_KKT_QK + WS_KKT_QK_ELEMS * 4;  // 160 KB (8 KB)
constexpr int64_t WS_OFF_AMASK  = WS_OFF_X64    + WS_X64_ELEMS * 2;     // 168 KB (8 KB)
constexpr int64_t WS_OFF_H      = WS_OFF_AMASK  + WS_AMASK_ELEMS * 2;   // 176 KB (32 KB)
constexpr int64_t WS_OFF_WQH    = WS_OFF_H      + WS_H_ELEMS * 2;       // 208 KB (64 KB)
constexpr int64_t WS_OFF_U      = WS_OFF_WQH    + WS_WQH_ELEMS * 4;     // 272 KB (32 KB)
constexpr int64_t WS_OFF_VNEW   = WS_OFF_U      + WS_U_ELEMS * 4;       // 304 KB (32 KB)
constexpr int64_t WS_OFF_HD     = WS_OFF_VNEW   + WS_VNEW_ELEMS * 2;    // 336 KB (64 KB)
constexpr int64_t WS_OFF_OI     = WS_OFF_HD     + WS_HD_ELEMS * 4;      // 400 KB (32 KB)
constexpr int64_t WS_OFF_W_BF16 = WS_OFF_OI     + WS_OI_ELEMS * 4;      // 432 KB (16 KB)
constexpr int64_t WS_OFF_A64    = WS_OFF_W_BF16 + CHUNK_T * KD * 2;     // 448 KB (8 KB: full 64x64 A bf16)
constexpr int64_t WS_OFF_S64    = WS_OFF_A64    + CHUNK_T * CHUNK_T * 2;// 456 KB (8 KB: S_k bf16)
constexpr int64_t WS_OFF_EYE64  = WS_OFF_S64    + CHUNK_T * CHUNK_T * 2;// 464 KB (8 KB: I_64 bf16)
constexpr int64_t WS_AIC_BYTES  = 480 * 1024; // 480 KB per AIC (24 AIC -> 11.5 MB; L2-resident!)
} // namespace

struct GdnMegaPrefillV6Params {
    int32_t B;                  // number of sequences
    int32_t T_total;            // total tokens
    int32_t H_k;                // 16
    int32_t H_v;                // 32
    int32_t qkvz_stride;        // 12288 (= 2048 + 2048 + 4096 + 4096)
    int32_t ba_stride;          // 64 (= 2 * H_v)
    int32_t qkv_width;          // 8192 (= 2048 + 2048 + 4096)
    int32_t null_block_id;      // 0
    int32_t has_conv_bias;      // 0 or 1
    int32_t use_gated_norm;     // 1
    int32_t norm_w_per_head;    // 0 or 1
    int32_t update_states;      // 1 to write conv_state & ssm_state
    int32_t ssm_is_bf16;        // 1 for BF16 ssm_state, 0 for FP32
    int32_t ssm_is_vk;          // 1 for vLLM-Ascend [num_slots, H_v, V, K], 0 for [num_slots, H_v, K, V]
    int32_t conv_in_by_seq;     // 1 if conv_state_in is [B, 3, 8192] indexed by i_n, 0 if indexed by slot
    float scale;                // 1 / sqrt(128)
    float l2_eps;               // 1e-6
    float norm_eps;             // 1e-6
    float softplus_beta;        // 1.0
    float softplus_threshold;   // 20.0
    int64_t conv_state_in_slot_stride;  // stride(0) of conv_state_in
    int64_t conv_state_out_slot_stride; // stride(0) of conv_state_out
    int64_t ssm_state_slot_stride;      // stride(0) of ssm_state
    uint64_t ws_addr;
    uint64_t ffts_addr;
};

extern "C" __global__ __aicore__ void gdn_mega_prefill_v6_kernel(
    GM_ADDR mixed_qkvz_gm,      // [T_total, 12288] bf16
    GM_ADDR mixed_ba_gm,        // [T_total, 64] bf16
    GM_ADDR conv_w_t_gm,        // [4, 8192] bf16 (tap-major contiguous!)
    GM_ADDR conv_bias_gm,       // [8192] bf16 (or dummy)
    GM_ADDR a_log_gm,           // [32] fp32
    GM_ADDR dt_bias_gm,         // [32] fp32
    GM_ADDR norm_w_gm,          // [128] or [32, 128] bf16
    GM_ADDR conv_state_in_gm,   // [num_slots, 3, 8192] bf16 (read-only)
    GM_ADDR conv_state_out_gm,  // [num_slots, 3, 8192] bf16 (write-only; may alias in when !has_init)
    GM_ADDR ssm_state_gm,       // [num_slots, 32, 128, 128] bf16 or fp32 (in-place!)
    GM_ADDR cu_seqlens_gm,      // [B + 1] int32
    GM_ADDR state_indices_gm,   // [B] int32
    GM_ADDR has_init_state_gm,  // [B] int32 (0 or 1)
    GM_ADDR out_gm,             // [T_total, 4096] bf16 (post-RMSNormGated!)
    GdnMegaPrefillV6Params p)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    if (p.ffts_addr != 0) {
        AscendC::SetSyncBaseAddr(p.ffts_addr);
    }

    AscendC::GlobalTensor<int32_t> gCuSeq, gSidx, gHasInit;
    gCuSeq.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(cu_seqlens_gm));
    gSidx.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(state_indices_gm));
    gHasInit.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(has_init_state_gm));

    const int32_t gqa = p.H_v / p.H_k;
    const int32_t num_tasks = p.B * p.H_v;

#ifdef __DAV_C220_CUBE__
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::A1> l1ABuf;   // 32 KB ([K; Q] or [W; Q], 128x128 bf16)
    AscendC::TBuf<AscendC::TPosition::B1> l1BBuf;   // 32 KB (H or K_be or V_b or A_mask, 128x128 bf16)
    AscendC::TBuf<AscendC::TPosition::A1> l1A2Buf;  // 16 KB (A64 / D_bot / -L_bl, 64x64 bf16)
    AscendC::TBuf<AscendC::TPosition::B1> l1B2Buf;  // 16 KB (K / D_top / T32, 64x128 bf16)
    AscendC::TBuf<AscendC::TPosition::A2> l0ABuf;   // 64 KB
    AscendC::TBuf<AscendC::TPosition::B2> l0BBuf;   // 64 KB
    AscendC::TBuf<AscendC::TPosition::CO1> l0CBuf;  // 64 KB

    pipe.InitBuffer(l1ABuf, 128 * KD * 2);
    pipe.InitBuffer(l1BBuf, KD * VD * 2);
    pipe.InitBuffer(l1A2Buf, CHUNK_T * KD * 2);
    pipe.InitBuffer(l1B2Buf, CHUNK_T * KD * 2);
    pipe.InitBuffer(l0ABuf, 128 * KD * 2);
    pipe.InitBuffer(l0BBuf, 128 * VD * 2);
    pipe.InitBuffer(l0CBuf, 128 * VD * 4);

    auto l1A  = l1ABuf.Get<bfloat16_t>();
    auto l1B  = l1BBuf.Get<bfloat16_t>();
    auto l1A2 = l1A2Buf.Get<bfloat16_t>();
    auto l1B2 = l1B2Buf.Get<bfloat16_t>();
    auto l0A  = l0ABuf.Get<bfloat16_t>();
    auto l0B  = l0BBuf.Get<bfloat16_t>();
    auto l0C  = l0CBuf.Get<float>();

    const uint32_t aicId = AscendC::GetBlockIdx();
    const uint32_t aicNum = AscendC::GetBlockNum();
    __gm__ uint8_t* wsBase = reinterpret_cast<__gm__ uint8_t*>(p.ws_addr) + static_cast<int64_t>(aicId) * WS_AIC_BYTES;

    AscendC::GlobalTensor<bfloat16_t> gWsKq, gWsKvb, gWsX64, gWsAmask, gWsH, gWsVnew, gWsW, gWsA64, gWsS64, gWsEye64;
    AscendC::GlobalTensor<float> gWsKktQk, gWsWqh, gWsU, gWsHd, gWsOi;
    gWsKq.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(wsBase + WS_OFF_KQ));
    gWsKvb.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(wsBase + WS_OFF_KVB));
    gWsKktQk.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wsBase + WS_OFF_KKT_QK));
    gWsX64.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(wsBase + WS_OFF_X64));
    gWsAmask.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(wsBase + WS_OFF_AMASK));
    gWsH.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(wsBase + WS_OFF_H));
    gWsWqh.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wsBase + WS_OFF_WQH));
    gWsU.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wsBase + WS_OFF_U));
    gWsVnew.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(wsBase + WS_OFF_VNEW));
    gWsHd.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wsBase + WS_OFF_HD));
    gWsOi.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wsBase + WS_OFF_OI));
    gWsW.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(wsBase + WS_OFF_W_BF16));
    gWsA64.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(wsBase + WS_OFF_A64));
    gWsS64.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(wsBase + WS_OFF_S64));
    gWsEye64.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(wsBase + WS_OFF_EYE64));

    // Helper lambda: standard Cube matmul C(M,N) = A(M,K) @ B(K,N) (if transB: B is N x K row-major)
    auto run_mmad = [&](uint32_t M, uint32_t N, uint32_t K,
                        AscendC::LocalTensor<bfloat16_t>& srcA, uint32_t l1AStrideM,
                        AscendC::LocalTensor<bfloat16_t>& srcB, uint32_t l1BStrideM, bool transB) __aicore__ {
        AscendC::LoadData2DParams ldA{0, static_cast<uint8_t>(K / 16), static_cast<uint16_t>(l1AStrideM / 16), 0, 0, false, 0};
        for (uint32_t mi = 0; mi < M / 16; ++mi) {
            AscendC::LoadData(l0A[mi * 16 * K], srcA[mi * 16 * 16], ldA);
        }
        if (transB) {
            // srcB holds N x K in NZ format (l1BStrideM = N) -> load K x N transposed into L0B
            AscendC::LoadData2DParams ldBt{0, static_cast<uint8_t>(N / 16), 1, 0, 0, false, 0};
            for (uint32_t ki = 0; ki < K / 16; ++ki) {
                AscendC::LoadData(l0B[ki * 16 * N], srcB[ki * l1BStrideM * 16], ldBt);
            }
        } else {
            // srcB holds K x N in NZ format (l1BStrideM = K)
            AscendC::LoadData2DParams ldB{0, static_cast<uint8_t>(N / 16), static_cast<uint16_t>(l1BStrideM / 16), 0, 0, true, 0};
            for (uint32_t ki = 0; ki < K / 16; ++ki) {
                AscendC::LoadData(l0B[ki * 16 * N], srcB[ki * 16 * 16], ldB);
            }
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);
        AscendC::MmadParams mm;
        mm.m = M; mm.n = N; mm.k = K; mm.cmatrixInitVal = true;
        AscendC::Mmad(l0C, l0A, l0B, mm);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
        AscendC::PipeBarrier<PIPE_ALL>();
    };

    for (int32_t task = static_cast<int32_t>(aicId); task < num_tasks; task += static_cast<int32_t>(aicNum)) {
        int32_t i_n = task / p.H_v;
        int32_t bos = gCuSeq.GetValue(i_n);
        int32_t eos = gCuSeq.GetValue(i_n + 1);
        int32_t seq_t = eos - bos;
        if (seq_t <= 0) continue;
        int32_t NT = (seq_t + static_cast<int32_t>(CHUNK_T) - 1) / static_cast<int32_t>(CHUNK_T);

        for (int32_t it = 0; it < NT; ++it) {
            const int64_t kqBase  = static_cast<int64_t>(it & 1) * WS_KQ_ELEMS;
            const int64_t kvbBase = static_cast<int64_t>(it & 1) * WS_KVB_ELEMS;

            // =========================================================================
            // AIC PHASE 1: Wait QKV_READY -> ONE MMAD: [K; Q] (128x128) @ K^T (128x64)
            // =========================================================================
            AscendC::CrossCoreWaitFlag(FLAG_QKV_READY);
            {
                AscendC::Nd2NzParams ndKQ{1, 128, KD, 0, KD, 128, 1, 0};
                AscendC::DataCopy(l1A, gWsKq[kqBase], ndKQ);
                AscendC::Nd2NzParams ndK{1, CHUNK_T, KD, 0, KD, CHUNK_T, 1, 0};
                AscendC::DataCopy(l1B2, gWsKq[kqBase], ndK);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID0);

            run_mmad(128, CHUNK_T, KD, l1A, 128, l1B2, CHUNK_T, true);
            {
                AscendC::FixpipeParamsV220 fp;
                fp.mSize = 128; fp.nSize = CHUNK_T;
                fp.srcStride = 128; fp.dstStride = CHUNK_T;
                fp.quantPre = QuantMode_t::NoQuant; fp.reluEn = false; fp.unitFlag = 0;
                AscendC::Fixpipe<float, float, AscendC::CFG_ROW_MAJOR>(gWsKktQk, l0C, fp);
            }
            AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(FLAG_KKT_QK_READY);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID0);

            // =========================================================================
            // AIC PHASE 2: Wait A32_READY -> EXACT 2-Mmad 32x32 Block Schur Inverse!
            //   AIV0 solved exact FP32 32x32 A_top (100% vectorized PIPE_V) -> gWsA64[0..31, 0..31]
            //   AIV1 solved exact FP32 32x32 A_bot (100% vectorized PIPE_V) -> gWsA64[32..63, 32..63]
            //   and left -L_bl in gWsA64[32..63, 0..31].
            //   AIC does ONLY TWO 32x32 Cube Mmads: M_bl = (-L_bl) @ A_top; A_21 = A_bot @ M_bl!
            // =========================================================================
            AscendC::CrossCoreWaitFlag(FLAG_A32_READY);
            {
                AscendC::Nd2NzParams nd32_from_64{1, 32, 32, 0, CHUNK_T, 32, 1, 0};
                AscendC::Nd2NzParams nd32_contig{1, 32, 32, 0, 32, 32, 1, 0};

                AscendC::FixpipeParamsV220 fp32_contig;
                fp32_contig.mSize = 32; fp32_contig.nSize = 32;
                fp32_contig.srcStride = 32; fp32_contig.dstStride = 32;
                fp32_contig.quantPre = QuantMode_t::F322BF16; fp32_contig.reluEn = false; fp32_contig.unitFlag = 0;

                AscendC::FixpipeParamsV220 fp32_to_64 = fp32_contig;
                fp32_to_64.dstStride = CHUNK_T;

                // 1) M_bl = (-L_bl) @ A_top -> gWsS64[0..1023]
                AscendC::DataCopy(l1A2, gWsA64[32 * CHUNK_T + 0], nd32_from_64);
                AscendC::DataCopy(l1B2, gWsA64[0], nd32_from_64);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID0);
                run_mmad(32, 32, 32, l1A2, 32, l1B2, 32, false);
                AscendC::Fixpipe<bfloat16_t, float, AscendC::CFG_ROW_MAJOR>(gWsS64[0], l0C, fp32_contig);
                AscendC::SetFlag<AscendC::HardEvent::FIX_MTE2>(EVENT_ID0);
                AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE2>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);

                // 2) A_21 = A_bot @ M_bl -> gWsA64[32..63, 0..31]
                //    Leave FIX_M(EVENT_ID0) pending for section 2c below!
                AscendC::DataCopy(l1A2, gWsA64[32 * CHUNK_T + 32], nd32_from_64);
                AscendC::DataCopy(l1B2, gWsS64[0], nd32_contig);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID0);
                run_mmad(32, 32, 32, l1A2, 32, l1B2, 32, false);
                AscendC::Fixpipe<bfloat16_t, float, AscendC::CFG_ROW_MAJOR>(gWsA64[32 * CHUNK_T + 0], l0C, fp32_to_64);
                AscendC::SetFlag<AscendC::HardEvent::FIX_MTE2>(EVENT_ID0);
                AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE2>(EVENT_ID0);
            }

            // 2c. W (64x128 bf16) = A64 (64x64) @ K_be (64x128) -> gWsW
            //     U (64x128 fp32) = A64 (64x64) @ V_b  (64x128) -> gWsU
            {
                AscendC::Nd2NzParams ndA64{1, CHUNK_T, CHUNK_T, 0, CHUNK_T, CHUNK_T, 1, 0};
                AscendC::DataCopy(l1A2, gWsA64, ndA64);
                AscendC::Nd2NzParams ndKbe{1, CHUNK_T, KD, 0, KD, CHUNK_T, 1, 0};
                AscendC::DataCopy(l1B[0], gWsKvb[kvbBase], ndKbe);
                AscendC::DataCopy(l1B2[0], gWsKvb[kvbBase + CHUNK_T * VD], ndKbe);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);

            // W = A64 @ K_be -> gWsW (bf16)
            run_mmad(CHUNK_T, KD, CHUNK_T, l1A2, CHUNK_T, l1B, CHUNK_T, false);
            {
                AscendC::FixpipeParamsV220 fp;
                fp.mSize = CHUNK_T; fp.nSize = KD;
                fp.srcStride = CHUNK_T; fp.dstStride = KD;
                fp.quantPre = QuantMode_t::F322BF16; fp.reluEn = false; fp.unitFlag = 0;
                AscendC::Fixpipe<bfloat16_t, float, AscendC::CFG_ROW_MAJOR>(gWsW, l0C, fp);
            }
            AscendC::SetFlag<AscendC::HardEvent::FIX_MTE2>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID0);

            // U = A64 @ V_b -> gWsU (fp32) (reuses l1A2 already in L1!)
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
            run_mmad(CHUNK_T, VD, CHUNK_T, l1A2, CHUNK_T, l1B2, CHUNK_T, false);
            {
                AscendC::FixpipeParamsV220 fp;
                fp.mSize = CHUNK_T; fp.nSize = VD;
                fp.srcStride = CHUNK_T; fp.dstStride = VD;
                fp.quantPre = QuantMode_t::NoQuant; fp.reluEn = false; fp.unitFlag = 0;
                AscendC::Fixpipe<float, float, AscendC::CFG_ROW_MAJOR>(gWsU, l0C, fp);
            }
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_MTE2>(EVENT_ID0);

            // 2d. [W; Q] (128x128) @ H (128x128) -> gWsWqh (fp32)
            // Note: l1A[64..127] STILL holds Q from Phase 1! Only overwrite l1A[0..63] with W!
            {
                AscendC::Nd2NzParams ndW{1, CHUNK_T, KD, 0, KD, 128, 1, 0};
                AscendC::DataCopy(l1A[0], gWsW, ndW);
                AscendC::Nd2NzParams ndH{1, KD, VD, 0, VD, KD, 1, 0};
                AscendC::DataCopy(l1B, gWsH, ndH);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);

            run_mmad(128, VD, KD, l1A, 128, l1B, KD, false);
            {
                AscendC::FixpipeParamsV220 fp;
                fp.mSize = 128; fp.nSize = VD;
                fp.srcStride = 128; fp.dstStride = VD;
                fp.quantPre = QuantMode_t::NoQuant; fp.reluEn = false; fp.unitFlag = 0;
                AscendC::Fixpipe<float, float, AscendC::CFG_ROW_MAJOR>(gWsWqh, l0C, fp);
            }
            AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(FLAG_WQH_U_READY);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID0);

            // =========================================================================
            // AIC PHASE 3: H_delta = K^T (128x64) @ V_new_s (64x128) -> gWsHd
            //   (Preload K^T into l0A while waiting for FLAG_VNEW_S_READY!)
            // =========================================================================
            {
                AscendC::Nd2NzParams ndK{1, CHUNK_T, KD, 0, KD, CHUNK_T, 1, 0};
                AscendC::DataCopy(l1A2, gWsKq[kqBase], ndK);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID0);
            {
                AscendC::LoadData2DParams ldKtA{0, CHUNK_T / 16, 1, 0, 0, true, 0};
                for (uint32_t mi = 0; mi < KD / 16; ++mi) {
                    AscendC::LoadData(l0A[mi * 16 * CHUNK_T], l1A2[mi * CHUNK_T * 16], ldKtA);
                }
            }
            AscendC::CrossCoreWaitFlag(FLAG_VNEW_S_READY);
            {
                AscendC::Nd2NzParams ndVs{1, CHUNK_T, VD, 0, VD, CHUNK_T, 1, 0};
                AscendC::DataCopy(l1B2, gWsVnew[CHUNK_T * VD], ndVs);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID1);
            {
                AscendC::LoadData2DParams ldVs{0, VD / 16, CHUNK_T / 16, 0, 0, true, 0};
                for (uint32_t ki = 0; ki < CHUNK_T / 16; ++ki) {
                    AscendC::LoadData(l0B[ki * 16 * VD], l1B2[ki * 16 * 16], ldVs);
                }
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
            {
                AscendC::MmadParams mm;
                mm.m = KD; mm.n = VD; mm.k = CHUNK_T; mm.cmatrixInitVal = true;
                AscendC::Mmad(l0C, l0A, l0B, mm);
            }
            AscendC::SetFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(EVENT_ID0);
            AscendC::PipeBarrier<PIPE_ALL>();
            {
                AscendC::FixpipeParamsV220 fp;
                fp.mSize = KD; fp.nSize = VD;
                fp.srcStride = KD; fp.dstStride = VD;
                fp.quantPre = QuantMode_t::NoQuant; fp.reluEn = false; fp.unitFlag = 0;
                AscendC::Fixpipe<float, float, AscendC::CFG_ROW_MAJOR>(gWsHd, l0C, fp);
            }
            AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(FLAG_HD_READY);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID0);

            // =========================================================================
            // AIC PHASE 4: O_intra = A_mask (64x64) @ V_new (64x128) -> gWsOi
            // =========================================================================
            AscendC::CrossCoreWaitFlag(FLAG_VNEW_READY);
            {
                AscendC::Nd2NzParams ndAm{1, CHUNK_T, CHUNK_T, 0, CHUNK_T, CHUNK_T, 1, 0};
                AscendC::DataCopy(l1A2, gWsAmask, ndAm);
                AscendC::Nd2NzParams ndVn{1, CHUNK_T, VD, 0, VD, CHUNK_T, 1, 0};
                AscendC::DataCopy(l1B2, gWsVnew[0], ndVn);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);

            run_mmad(CHUNK_T, VD, CHUNK_T, l1A2, CHUNK_T, l1B2, CHUNK_T, false);
            {
                AscendC::FixpipeParamsV220 fp;
                fp.mSize = CHUNK_T; fp.nSize = VD;
                fp.srcStride = CHUNK_T; fp.dstStride = VD;
                fp.quantPre = QuantMode_t::NoQuant; fp.reluEn = false; fp.unitFlag = 0;
                AscendC::Fixpipe<float, float, AscendC::CFG_ROW_MAJOR>(gWsOi, l0C, fp);
            }
            AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(FLAG_OI_READY);
            AscendC::SetFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(EVENT_ID0);
        }
    }
    AscendC::PipeBarrier<PIPE_ALL>();
#endif

#ifdef __DAV_C220_VEC__
    AscendC::TPipe pipe;
    // UB Budget (~154 KB < 192 KB AIV UB!):
    AscendC::TBuf<AscendC::TPosition::VECCALC> hFp32Buf;      // 128 x 64 fp32 = 32 KB (RESIDENT H!)
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpABuf;       // 64 x 64 fp32 = 16 KB (also 32x128 fp32)
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpBBuf;       // 64 x 64 fp32 = 16 KB (also 32x128 fp32)
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpCBuf;       // 36 x 128 fp32 = 18 KB (Conv1d raw window + D32 inverse!)
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpBf16Buf;    // 128 x 64 bf16 = 16 KB (32x128 = 8KB, 64x64 = 8KB)
    AscendC::TBuf<AscendC::TPosition::VECCALC> rawBf16Buf;    // 36 x 128 bf16 = 9 KB (Conv1d raw input burst)
    AscendC::TBuf<AscendC::TPosition::VECCALC> qkF32Buf;      // 32 x 64 fp32 = 8 KB
    AscendC::TBuf<AscendC::TPosition::VECCALC> qkMaskBuf;     // 32 x 64 fp32 = 8 KB (also qkBf16)
    AscendC::TBuf<AscendC::TPosition::VECCALC> causalMaskBuf; // 32 x 64 fp32 = 8 KB (inclusive lower-tri!)
    AscendC::TBuf<AscendC::TPosition::VECCALC> strictMaskBuf; // 32 x 64 fp32 = 8 KB (strictly lower-tri!)
    AscendC::TBuf<AscendC::TPosition::VECCALC> tril64Buf;     // 64 x 64 fp32 = 16 KB (for 1-op vectorized cumsum!)
    AscendC::TBuf<AscendC::TPosition::VECCALC> baIdxBuf;      // 160 uint32 = 640 B (ba Gather offsets + colIdx32!)
    AscendC::TBuf<AscendC::TPosition::VECCALC> eye32Buf;      // 32 x 32 fp32 = 4 KB (I_32 for vectorized 32x32 solver!)
    AscendC::TBuf<AscendC::TPosition::VECCALC> convWBuf;      // 3 * 4 * 128 fp32 + 3 * 128 fp32 = 7.5 KB (Q/K/V conv weights+bias!)
    AscendC::TBuf<AscendC::TPosition::VECCALC> baRawBuf;      // 64 * 64 bf16 = 8 KB (mixed_ba burst!)
    AscendC::TBuf<AscendC::TPosition::VECCALC> gBuf;          // 1024 fp32 = 4 KB (g, beta, expG, expDg, negG, brcb)
    AscendC::TBuf<AscendC::TPosition::VECCALC> gNextBuf;      // 512 fp32 = 2 KB (ping-pong next chunk g/beta/expG/expDg/negG/betaExpG!)
    AscendC::TBuf<AscendC::TPosition::VECCALC> normWBuf;      // 128 fp32 = 0.5 KB
    AscendC::TBuf<AscendC::TPosition::VECCALC> rmsBuf;        // 512 fp32 = 2 KB

    pipe.InitBuffer(hFp32Buf, KD * HALF_V * 4);
    pipe.InitBuffer(tmpABuf, CHUNK_T * HALF_V * 4);
    pipe.InitBuffer(tmpBBuf, CHUNK_T * HALF_V * 4);
    pipe.InitBuffer(tmpCBuf, 36 * VD * 4);
    pipe.InitBuffer(tmpBf16Buf, KD * HALF_V * 2);
    pipe.InitBuffer(rawBf16Buf, 36 * VD * 2);
    pipe.InitBuffer(qkF32Buf, HALF_BT * CHUNK_T * 4);
    pipe.InitBuffer(qkMaskBuf, HALF_BT * CHUNK_T * 4);
    pipe.InitBuffer(causalMaskBuf, HALF_BT * CHUNK_T * 4);
    pipe.InitBuffer(strictMaskBuf, HALF_BT * CHUNK_T * 4);
    pipe.InitBuffer(tril64Buf, CHUNK_T * CHUNK_T * 4);
    pipe.InitBuffer(baIdxBuf, (2 * CHUNK_T + HALF_BT) * 4);
    pipe.InitBuffer(eye32Buf, HALF_BT * HALF_BT * 4);
    pipe.InitBuffer(convWBuf, 15 * VD * 4);
    pipe.InitBuffer(baRawBuf, CHUNK_T * 64 * 2);
    pipe.InitBuffer(gBuf, 1024 * 4);
    pipe.InitBuffer(gNextBuf, 512 * 4);
    pipe.InitBuffer(normWBuf, VD * 4);
    pipe.InitBuffer(rmsBuf, 512 * 4);

    auto hFp32      = hFp32Buf.Get<float>();
    auto tmpA       = tmpABuf.Get<float>();
    auto tmpB       = tmpBBuf.Get<float>();
    auto tmpC       = tmpCBuf.Get<float>();
    auto tmpBf16    = tmpBf16Buf.Get<bfloat16_t>();
    auto tmpBf16Hi  = tmpBf16[CHUNK_T * HALF_V];
    auto rawBf16    = rawBf16Buf.Get<bfloat16_t>();
    auto qkF32      = qkF32Buf.Get<float>();
    auto qkMask     = qkMaskBuf.Get<float>();
    auto qkBf16     = qkMaskBuf.Get<bfloat16_t>();
    auto causalMask = causalMaskBuf.Get<float>();
    auto strictMask = strictMaskBuf.Get<float>();
    auto tril64     = tril64Buf.Get<float>();
    auto baIdx      = baIdxBuf.Get<uint32_t>();
    auto colIdx32   = baIdx[2 * CHUNK_T];
    auto eye32      = eye32Buf.Get<float>();
    auto convWAll   = convWBuf.Get<float>();
    auto baRaw      = baRawBuf.Get<bfloat16_t>();
    auto gAll       = gBuf.Get<float>();
    auto gCur       = gAll[0];     // [0..63]
    auto betaCur    = gAll[64];    // [64..127]
    auto expG       = gAll[128];   // [128..191]
    auto expDg      = gAll[192];   // [192..255]
    auto negG       = gAll[256];   // [256..319]
    auto brcbBuf    = gAll[320];   // [320..831] (512 floats)
    auto betaExpG   = gAll[832];   // [832..895]
    auto gNextAll   = gNextBuf.Get<float>();
    auto gNextCur   = gNextAll[0];   // [0..63]
    auto betaNext   = gNextAll[64];  // [64..127]
    auto expGNext   = gNextAll[128]; // [128..191]
    auto expDgNext  = gNextAll[192]; // [192..255]
    auto negGNext   = gNextAll[256]; // [256..319]
    auto betaExpGNext = gNextAll[320]; // [320..383]
    auto normWF32   = normWBuf.Get<float>();
    auto rmsAll     = rmsBuf.Get<float>();
    auto rmsSum     = rmsAll[0];   // [0..31]
    auto rmsBrcb    = rmsAll[32];  // [32..287]

    const uint32_t aivIdx = AscendC::GetBlockIdx();
    const uint32_t aicId  = aivIdx / 2;
    const uint32_t subId  = AscendC::GetSubBlockIdx();
    const uint32_t aicNum = AscendC::GetBlockNum();
    const uint32_t vColOff  = subId * HALF_V;   // 0 or 64
    const uint32_t rowOff   = subId * HALF_BT;  // 0 or 32

    __gm__ uint8_t* wsBase = reinterpret_cast<__gm__ uint8_t*>(p.ws_addr) + static_cast<int64_t>(aicId) * WS_AIC_BYTES;

    AscendC::GlobalTensor<bfloat16_t> gQkvz, gBa, gConvW, gConvBias, gNormW, gConvStateIn, gConvStateOut, gSsmBf16, gOut;
    AscendC::GlobalTensor<float> gALog, gDtBias, gSsmFp32;
    AscendC::GlobalTensor<bfloat16_t> gWsKq, gWsKvb, gWsX64, gWsAmask, gWsH, gWsVnew, gWsA64, gWsEye64;
    AscendC::GlobalTensor<float> gWsKktQk, gWsWqh, gWsU, gWsHd, gWsOi;

    gQkvz.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(mixed_qkvz_gm));
    gBa.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(mixed_ba_gm));
    gConvW.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(conv_w_t_gm));
    gConvBias.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(conv_bias_gm));
    gALog.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(a_log_gm));
    gDtBias.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dt_bias_gm));
    gNormW.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(norm_w_gm));
    gConvStateIn.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(conv_state_in_gm));
    gConvStateOut.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(conv_state_out_gm));
    gSsmBf16.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(ssm_state_gm));
    gSsmFp32.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ssm_state_gm));
    gOut.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out_gm));

    gWsKq.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(wsBase + WS_OFF_KQ));
    gWsKvb.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(wsBase + WS_OFF_KVB));
    gWsKktQk.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wsBase + WS_OFF_KKT_QK));
    gWsX64.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(wsBase + WS_OFF_X64));
    gWsAmask.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(wsBase + WS_OFF_AMASK));
    gWsH.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(wsBase + WS_OFF_H));
    gWsWqh.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wsBase + WS_OFF_WQH));
    gWsU.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wsBase + WS_OFF_U));
    gWsVnew.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(wsBase + WS_OFF_VNEW));
    gWsHd.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wsBase + WS_OFF_HD));
    gWsOi.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wsBase + WS_OFF_OI));
    gWsA64.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(wsBase + WS_OFF_A64));
    gWsEye64.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(wsBase + WS_OFF_EYE64));

    // Precompute static masks ONCE per launch:
    //   causalMask (32x64, i>=j), strictMask (32x64, i>j), tril64 (64x64, i>=j), and gWsEye64 (64x64 I)!
    AscendC::Duplicate(causalMask, 0.0f, HALF_BT * CHUNK_T);
    AscendC::Duplicate(strictMask, 0.0f, HALF_BT * CHUNK_T);
    AscendC::Duplicate(tril64, 0.0f, CHUNK_T * CHUNK_T);
    AscendC::Duplicate(eye32, 0.0f, HALF_BT * HALF_BT);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    {
        __ubuf__ float* pCm = reinterpret_cast<__ubuf__ float*>(causalMask.GetPhyAddr());
        __ubuf__ float* pSm = reinterpret_cast<__ubuf__ float*>(strictMask.GetPhyAddr());
        __ubuf__ float* pTr = reinterpret_cast<__ubuf__ float*>(tril64.GetPhyAddr());
        __ubuf__ float* pE3 = reinterpret_cast<__ubuf__ float*>(eye32.GetPhyAddr());
        __ubuf__ uint32_t* pC32 = reinterpret_cast<__ubuf__ uint32_t*>(colIdx32.GetPhyAddr());
        for (uint32_t lr = 0; lr < HALF_BT; ++lr) {
            uint32_t lim = rowOff + lr;
            __ubuf__ float* rC = pCm + lr * CHUNK_T;
            __ubuf__ float* rS = pSm + lr * CHUNK_T;
            for (uint32_t j = 0; j <= lim; ++j) rC[j] = 1.0f;
            for (uint32_t j = 0; j < lim; ++j)  rS[j] = 1.0f;
            pE3[lr * HALF_BT + lr] = 1.0f;
            pC32[lr] = lr * HALF_BT * 4u;
        }
        for (uint32_t r = 0; r < CHUNK_T; ++r) {
            __ubuf__ float* rT = pTr + r * CHUNK_T;
            for (uint32_t j = 0; j <= r; ++j) rT[j] = 1.0f;
        }
    }
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    // Write 64x64 identity matrix gWsEye64 (32 rows per AIV!) ONCE per launch!
    AscendC::Sub(tmpA, causalMask, strictMask, HALF_BT * CHUNK_T);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(tmpBf16, tmpA, AscendC::RoundMode::CAST_RINT, HALF_BT * CHUNK_T);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    AscendC::DataCopy(gWsEye64[rowOff * CHUNK_T], tmpBf16, HALF_BT * CHUNK_T);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);

    AscendC::DataCopyParams cp64x64_f32_128{CHUNK_T, (HALF_V * 4) / 32, (HALF_V * 4) / 32, 0};
    AscendC::DataCopyParams cp64x64_bf16_to_128{CHUNK_T, (HALF_V * 2) / 32, 0, (HALF_V * 2) / 32};
    AscendC::DataCopyParams cp128x64_bf16_to_128{KD, (HALF_V * 2) / 32, 0, (HALF_V * 2) / 32};
    AscendC::DataCopyParams cp128x64_bf16_from_128{KD, (HALF_V * 2) / 32, (HALF_V * 2) / 32, 0};
    AscendC::DataCopyParams cp128x64_f32_from_128{KD, (HALF_V * 4) / 32, (HALF_V * 4) / 32, 0};
    AscendC::DataCopyParams cp128x64_f32_to_128{KD, (HALF_V * 4) / 32, 0, (HALF_V * 4) / 32};

    const int64_t qColBase = 0;
    const int64_t kColBase = static_cast<int64_t>(p.H_k) * KD;                 // 2048
    const int64_t vColBase = static_cast<int64_t>(2 * p.H_k) * KD;             // 4096
    const int64_t zColBase = static_cast<int64_t>(p.qkv_width);                // 8192

    // Helper: run Conv1d(k=4) + bias + SiLU on 32x128 slice starting at (g_t0 + rowOff), result in tmpA [32, 128] FP32
    auto run_conv1d_silu_head = [&](int32_t seg_idx, int64_t col_off, int32_t bos, int32_t seq_t,
                                    int32_t g_t0, int32_t valid_rows, int32_t slot, int32_t cs_in_idx, bool has_init) __aicore__ {
        int32_t my_rows = valid_rows - static_cast<int32_t>(rowOff);
        if (my_rows < 0) my_rows = 0;
        if (my_rows > static_cast<int32_t>(HALF_BT)) my_rows = static_cast<int32_t>(HALF_BT);
        if (my_rows == 0) {
            AscendC::Duplicate(tmpA, 0.0f, HALF_BT * VD);
            AscendC::PipeBarrier<PIPE_V>();
            return;
        }
        int32_t my_t0 = g_t0 + static_cast<int32_t>(rowOff); // global token index of local row 0
        int32_t need_rows = my_rows + static_cast<int32_t>(CONV_HIST); // up to 35 rows: [my_t0-3 .. my_t0+my_rows-1]
        // Clear rawBf16 first (or fill prefix)
        AscendC::Duplicate(tmpC, 0.0f, static_cast<uint32_t>(need_rows) * VD);
        AscendC::PipeBarrier<PIPE_V>();

        int32_t first_src = my_t0 - static_cast<int32_t>(CONV_HIST);
        if (first_src >= bos) {
            // Fast path: all (my_rows + 3) rows come directly from mixed_qkvz in ONE DMA burst!
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::DataCopyParams cpRaw;
            cpRaw.blockCount = static_cast<uint16_t>(need_rows);
            cpRaw.blockLen = (VD * 2) / 32; // 8 blocks = 256 B
            cpRaw.srcStride = static_cast<uint16_t>(((p.qkvz_stride - VD) * 2) / 32);
            cpRaw.dstStride = 0;
            AscendC::DataCopy(rawBf16, gQkvz[static_cast<int64_t>(first_src) * p.qkvz_stride + col_off], cpRaw);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::Cast(tmpC, rawBf16, AscendC::RoundMode::CAST_NONE, static_cast<uint32_t>(need_rows) * VD);
            AscendC::PipeBarrier<PIPE_V>();
        } else {
            // Sequence boundary (it == 0, subId == 0): prefix from conv_state (if has_init) + suffix from mixed_qkvz!
            int32_t n_hist = bos - first_src; // 1..3
            if (has_init && slot > p.null_block_id) {
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                int32_t hist_start = static_cast<int32_t>(CONV_HIST) - n_hist;
                AscendC::DataCopyParams cpH;
                cpH.blockCount = static_cast<uint16_t>(n_hist);
                cpH.blockLen = (VD * 2) / 32;
                cpH.srcStride = static_cast<uint16_t>(((p.qkv_width - VD) * 2) / 32);
                cpH.dstStride = 0;
                int64_t csOff = static_cast<int64_t>(cs_in_idx) * p.conv_state_in_slot_stride +
                                static_cast<int64_t>(hist_start) * p.qkv_width + col_off;
                AscendC::DataCopy(rawBf16[0], gConvStateIn[csOff], cpH);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                AscendC::Cast(tmpC[0], rawBf16[0], AscendC::RoundMode::CAST_NONE, static_cast<uint32_t>(n_hist) * VD);
            }
            int32_t n_cur = need_rows - n_hist;
            if (n_cur > 0) {
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                AscendC::DataCopyParams cpCur;
                cpCur.blockCount = static_cast<uint16_t>(n_cur);
                cpCur.blockLen = (VD * 2) / 32;
                cpCur.srcStride = static_cast<uint16_t>(((p.qkvz_stride - VD) * 2) / 32);
                cpCur.dstStride = 0;
                AscendC::DataCopy(rawBf16[0], gQkvz[static_cast<int64_t>(bos) * p.qkvz_stride + col_off], cpCur);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                AscendC::Cast(tmpC[static_cast<uint32_t>(n_hist) * VD], rawBf16[0], AscendC::RoundMode::CAST_NONE, static_cast<uint32_t>(n_cur) * VD);
            }
            AscendC::PipeBarrier<PIPE_V>();
        }

        // Vectorized 4-tap Depthwise Conv1d across all my_rows x 128 cols!
        // convWAll layout per seg_idx (0=Q, 1=K, 2=V): [5*128] = w0, w1, w2, w3, bias
        const uint32_t wBase = static_cast<uint32_t>(seg_idx) * 5 * VD;
        AscendC::BinaryRepeatParams w128(1, 1, 1, 16, 16, 0);
        // tap 0
        AscendC::Mul(tmpA[0],  tmpC[0],  convWAll[wBase + 0],  64, static_cast<uint8_t>(my_rows), w128);
        AscendC::Mul(tmpA[64], tmpC[64], convWAll[wBase + 64], 64, static_cast<uint8_t>(my_rows), w128);
        AscendC::PipeBarrier<PIPE_V>();
        // taps 1, 2, 3
        for (uint32_t tap = 1; tap < K_CONV; ++tap) {
            AscendC::Mul(tmpB[0],  tmpC[tap * VD + 0],  convWAll[wBase + tap * VD + 0],  64, static_cast<uint8_t>(my_rows), w128);
            AscendC::Mul(tmpB[64], tmpC[tap * VD + 64], convWAll[wBase + tap * VD + 64], 64, static_cast<uint8_t>(my_rows), w128);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(tmpA, tmpA, tmpB, static_cast<uint32_t>(my_rows) * VD);
            AscendC::PipeBarrier<PIPE_V>();
        }
        if (p.has_conv_bias) {
            AscendC::Add(tmpA[0],  tmpA[0],  convWAll[wBase + 4 * VD + 0],  64, static_cast<uint8_t>(my_rows), w128);
            AscendC::Add(tmpA[64], tmpA[64], convWAll[wBase + 4 * VD + 64], 64, static_cast<uint8_t>(my_rows), w128);
            AscendC::PipeBarrier<PIPE_V>();
        }
        // SiLU(x) = x / (1 + exp(min(-x, 80)))
        const uint32_t elems = static_cast<uint32_t>(my_rows) * VD;
        AscendC::Muls(tmpB, tmpA, -1.0f, elems);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mins(tmpB, tmpB, 80.0f, elems);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Exp(tmpB, tmpB, elems);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(tmpB, tmpB, 1.0f, elems);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Reciprocal(tmpB, tmpB, elems);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(tmpA, tmpA, tmpB, elems);
        if (my_rows < static_cast<int32_t>(HALF_BT)) {
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Duplicate(tmpA[elems], 0.0f, (HALF_BT - static_cast<uint32_t>(my_rows)) * VD);
        }
        AscendC::PipeBarrier<PIPE_V>();
    };

    // Helper: L2Norm on tmpA [32, 128] FP32 in-place
    auto run_l2norm_32x128 = [&](int32_t my_rows) __aicore__ {
        if (my_rows <= 0) return;
        const uint32_t elems = static_cast<uint32_t>(my_rows) * VD;
        AscendC::Mul(tmpB, tmpA, tmpA, elems);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Add(tmpB[0], tmpB[0], tmpB[64], 64, static_cast<uint8_t>(my_rows),
                     AscendC::BinaryRepeatParams(1, 1, 1, 16, 16, 16));
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::WholeReduceSum<float>(rmsSum, tmpB, 64, static_cast<uint8_t>(my_rows), 1, 1, 16);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(rmsSum, rmsSum, p.l2_eps, HALF_BT);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Sqrt(rmsSum, rmsSum, HALF_BT);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Reciprocal(rmsSum, rmsSum, HALF_BT);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Brcb(rmsBrcb, rmsSum, 4, AscendC::BrcbRepeatParams(1, 8));
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::BinaryRepeatParams brcb128(1, 1, 0, 16, 16, 1);
        AscendC::Mul(tmpA[0],  tmpA[0],  rmsBrcb, 64, static_cast<uint8_t>(my_rows), brcb128);
        AscendC::Mul(tmpA[64], tmpA[64], rmsBrcb, 64, static_cast<uint8_t>(my_rows), brcb128);
        AscendC::PipeBarrier<PIPE_V>();
    };

    for (int32_t task = static_cast<int32_t>(aicId); task < num_tasks; task += static_cast<int32_t>(aicNum)) {
        int32_t i_n = task / p.H_v;
        int32_t i_h = task % p.H_v;
        int32_t i_k = i_h / gqa;
        int32_t bos = gCuSeq.GetValue(i_n);
        int32_t eos = gCuSeq.GetValue(i_n + 1);
        int32_t seq_t = eos - bos;
        if (seq_t <= 0) continue;
        int32_t NT = (seq_t + static_cast<int32_t>(CHUNK_T) - 1) / static_cast<int32_t>(CHUNK_T);
        int32_t slot = gSidx.GetValue(i_n);
        bool has_init = (gHasInit.GetValue(i_n) != 0);

        const int64_t qCol = qColBase + static_cast<int64_t>(i_k) * KD;
        const int64_t kCol = kColBase + static_cast<int64_t>(i_k) * KD;
        const int64_t vCol = vColBase + static_cast<int64_t>(i_h) * VD;
        const int64_t zCol = zColBase + static_cast<int64_t>(i_h) * VD;

        // Preload A_log[i_h], dt_bias[i_h], norm_w, ba Gather offsets, and Conv1d weights/bias ONCE per task!
        float neg_exp_alog = -1.0f;
        float dt_b = 0.0f;
        {
            // Build Gather byte offsets for column i_h (b) and column H_v + i_h (a) in tmpC [64, 64] fp32
            __ubuf__ uint32_t* pIdx = reinterpret_cast<__ubuf__ uint32_t*>(baIdx.GetPhyAddr());
            for (uint32_t r = 0; r < CHUNK_T; ++r) {
                pIdx[r]           = static_cast<uint32_t>((r * static_cast<uint32_t>(p.ba_stride) + static_cast<uint32_t>(i_h)) * 4u);
                pIdx[CHUNK_T + r] = static_cast<uint32_t>((r * static_cast<uint32_t>(p.ba_stride) + static_cast<uint32_t>(p.H_v + i_h)) * 4u);
            }
            AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);

            // Load scalar A_log & dt_bias via small vector load
            AscendC::DataCopy(gAll[0], gALog, 32);
            AscendC::DataCopy(gAll[32], gDtBias, 32);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::Exp(gAll[0], gAll[0], 32);
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
            neg_exp_alog = -gAll.GetValue(i_h);
            dt_b = gAll.GetValue(32 + i_h);
        }
        if (p.use_gated_norm) {
            int64_t nwOff = p.norm_w_per_head ? (static_cast<int64_t>(i_h) * VD) : 0;
            AscendC::DataCopy(rawBf16, gNormW[nwOff], VD);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::Cast(normWF32, rawBf16, AscendC::RoundMode::CAST_NONE, VD);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        }
        // Load conv weights (4 taps x 128) + bias for Q(0), K(1), V(2)
        const int64_t segCols[3] = {qCol, kCol, vCol};
        for (int32_t s = 0; s < 3; ++s) {
            for (uint32_t tap = 0; tap < K_CONV; ++tap) {
                AscendC::DataCopy(rawBf16[tap * VD], gConvW[static_cast<int64_t>(tap) * p.qkv_width + segCols[s]], VD);
            }
            if (p.has_conv_bias) {
                AscendC::DataCopy(rawBf16[K_CONV * VD], gConvBias[segCols[s]], VD);
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::Cast(convWAll[s * 5 * VD], rawBf16, AscendC::RoundMode::CAST_NONE,
                          static_cast<uint32_t>(p.has_conv_bias ? 5 : 4) * VD);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
        }

        const int32_t cs_in_idx = p.conv_in_by_seq ? i_n : slot;
        // Load initial H_fp32 (128 x 64 [K, V_half] per AIV) from ssm_state if has_init
        if (has_init && slot > p.null_block_id) {
            if (p.ssm_is_vk) {
                // vLLM-Ascend [num_slots, H_v, V, K]: AIV owns 64 contiguous rows V=[vColOff..vColOff+63], K=[0..127]!
                int64_t ssmVkOff = static_cast<int64_t>(slot) * p.ssm_state_slot_stride +
                                   static_cast<int64_t>(i_h) * VD * KD + static_cast<int64_t>(vColOff) * KD;
                if (p.ssm_is_bf16) {
                    AscendC::DataCopy(tmpBf16, gSsmBf16[ssmVkOff], HALF_V * KD);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
                    __ubuf__ uint16_t* pSrc = reinterpret_cast<__ubuf__ uint16_t*>(tmpBf16.GetPhyAddr());
                    __ubuf__ uint16_t* pDst = reinterpret_cast<__ubuf__ uint16_t*>(tmpA.GetPhyAddr());
                    for (uint32_t v = 0; v < HALF_V; ++v) {
                        __ubuf__ uint16_t* rowSrc = pSrc + v * KD;
                        for (uint32_t k = 0; k < KD; ++k) {
                            pDst[k * HALF_V + v] = rowSrc[k];
                        }
                    }
                    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
                    AscendC::Cast(hFp32, tmpA.ReinterpretCast<bfloat16_t>(), AscendC::RoundMode::CAST_NONE, KD * HALF_V);
                    AscendC::PipeBarrier<PIPE_V>();
                } else {
                    __ubuf__ float* pDst = reinterpret_cast<__ubuf__ float*>(hFp32.GetPhyAddr());
                    for (uint32_t vh = 0; vh < 2; ++vh) {
                        AscendC::DataCopy(tmpA, gSsmFp32[ssmVkOff + static_cast<int64_t>(vh * 32) * KD], 32 * KD);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
                        __ubuf__ float* pSrc = reinterpret_cast<__ubuf__ float*>(tmpA.GetPhyAddr());
                        for (uint32_t lv = 0; lv < 32; ++lv) {
                            __ubuf__ float* rowSrc = pSrc + lv * KD;
                            uint32_t v = vh * 32 + lv;
                            for (uint32_t k = 0; k < KD; ++k) {
                                pDst[k * HALF_V + v] = rowSrc[k];
                            }
                        }
                        AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(EVENT_ID0);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
                }
            } else {
                int64_t ssmOff = static_cast<int64_t>(slot) * p.ssm_state_slot_stride +
                                 static_cast<int64_t>(i_h) * KD * VD + vColOff;
                if (p.ssm_is_bf16) {
                    AscendC::DataCopy(tmpBf16, gSsmBf16[ssmOff], cp128x64_bf16_from_128);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                    AscendC::Cast(hFp32, tmpBf16, AscendC::RoundMode::CAST_NONE, KD * HALF_V);
                    AscendC::PipeBarrier<PIPE_V>();
                } else {
                    AscendC::DataCopy(hFp32, gSsmFp32[ssmOff], cp128x64_f32_from_128);
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                }
            }
        } else {
            AscendC::Duplicate(hFp32, 0.0f, KD * HALF_V);
            AscendC::PipeBarrier<PIPE_V>();
        }

        // Helper: run Phase 1 (Gating + 3x Conv1d+SiLU + 2x L2Norm) for target_it into ping-pong ws_slot!
        // Writes gNextAll[0..383] and gWsKq/gWsKvb[ws_slot], leaving gAll[0..319] of current chunk untouched!
        auto run_phase1_to_slot = [&](int32_t tgt_it) __aicore__ {
            int32_t p_t0 = tgt_it * static_cast<int32_t>(CHUNK_T);
            int32_t p_rem = seq_t - p_t0;
            int32_t p_valid = (p_rem >= static_cast<int32_t>(CHUNK_T)) ? static_cast<int32_t>(CHUNK_T) : p_rem;
            int32_t p_gt0 = bos + p_t0;
            int32_t p_my_rows = p_valid - static_cast<int32_t>(rowOff);
            if (p_my_rows < 0) p_my_rows = 0;
            if (p_my_rows > static_cast<int32_t>(HALF_BT)) p_my_rows = static_cast<int32_t>(HALF_BT);
            const int64_t kqBase  = static_cast<int64_t>(tgt_it & 1) * WS_KQ_ELEMS;
            const int64_t kvbBase = static_cast<int64_t>(tgt_it & 1) * WS_KVB_ELEMS;

            {
                AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                AscendC::DataCopy(baRaw, gBa[static_cast<int64_t>(p_gt0) * p.ba_stride],
                                  static_cast<uint32_t>(p_valid * p.ba_stride));
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

                AscendC::Cast(tmpC, baRaw, AscendC::RoundMode::CAST_NONE, static_cast<uint32_t>(p_valid * p.ba_stride));
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Gather(tmpA[0],  tmpC, baIdx[0],       0, CHUNK_T);
                AscendC::Gather(tmpA[64], tmpC, baIdx[CHUNK_T], 0, CHUNK_T);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Adds(tmpA[64], tmpA[64], dt_b, CHUNK_T);
                AscendC::PipeBarrier<PIPE_V>();

                AscendC::Muls(betaNext, tmpA[0], -1.0f, CHUNK_T);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mins(betaNext, betaNext, 80.0f, CHUNK_T);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Exp(betaNext, betaNext, CHUNK_T);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Adds(betaNext, betaNext, 1.0f, CHUNK_T);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Reciprocal(betaNext, betaNext, CHUNK_T);

                AscendC::Abs(tmpB[0], tmpA[64], CHUNK_T);
                AscendC::Maxs(tmpA[128], tmpA[64], 0.0f, CHUNK_T);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Muls(tmpB[0], tmpB[0], -1.0f, CHUNK_T);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Exp(tmpB[0], tmpB[0], CHUNK_T);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Adds(tmpB[0], tmpB[0], 1.0f, CHUNK_T);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Ln(tmpB[0], tmpB[0], CHUNK_T);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(tmpB[0], tmpB[0], tmpA[128], CHUNK_T);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Muls(tmpB[0], tmpB[0], neg_exp_alog, CHUNK_T);
                AscendC::PipeBarrier<PIPE_V>();

                if (p_valid < static_cast<int32_t>(CHUNK_T)) {
                    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                    __ubuf__ float* pGr = reinterpret_cast<__ubuf__ float*>(tmpB.GetPhyAddr());
                    __ubuf__ float* pBt = reinterpret_cast<__ubuf__ float*>(betaNext.GetPhyAddr());
                    for (int32_t r = p_valid; r < static_cast<int32_t>(CHUNK_T); ++r) {
                        pGr[r] = 0.0f;
                        pBt[r] = 0.0f;
                    }
                    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
                }

                AscendC::Mul(tmpA, tril64, tmpB[0], CHUNK_T, CHUNK_T,
                             AscendC::BinaryRepeatParams(1, 1, 1, 8, 8, 0));
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::WholeReduceSum<float>(gNextCur, tmpA, CHUNK_T, CHUNK_T, 1, 1, 8);
                AscendC::PipeBarrier<PIPE_V>();

                AscendC::Exp(expGNext, gNextCur, CHUNK_T);
                AscendC::Muls(negGNext, gNextCur, -1.0f, CHUNK_T);
                AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(betaExpGNext, betaNext, expGNext, CHUNK_T);
                AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                float g_last = gNextCur.GetValue(p_valid - 1);
                AscendC::Adds(expDgNext, negGNext, g_last, CHUNK_T);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mins(expDgNext, expDgNext, 0.0f, CHUNK_T);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Exp(expDgNext, expDgNext, CHUNK_T);
                AscendC::PipeBarrier<PIPE_V>();
            }

            // 1a. K -> gWsKq[kqBase + rowOff*KD] & K_be -> gWsKvb[kvbBase + rowOff*KD]
            run_conv1d_silu_head(1, kCol, bos, seq_t, p_gt0, p_valid, slot, cs_in_idx, has_init);
            run_l2norm_32x128(p_my_rows);
            AscendC::Cast(tmpBf16, tmpA, AscendC::RoundMode::CAST_RINT, HALF_BT * KD);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::DataCopy(gWsKq[kqBase + rowOff * KD], tmpBf16, HALF_BT * KD);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);

            AscendC::Brcb(rmsBrcb, betaExpGNext[rowOff], 4, AscendC::BrcbRepeatParams(1, 8));
            AscendC::PipeBarrier<PIPE_V>();
            {
                AscendC::BinaryRepeatParams brcb128(1, 1, 0, 16, 16, 1);
                AscendC::Mul(tmpA[0],  tmpA[0],  rmsBrcb, 64, HALF_BT, brcb128);
                AscendC::Mul(tmpA[64], tmpA[64], rmsBrcb, 64, HALF_BT, brcb128);
                AscendC::PipeBarrier<PIPE_V>();
            }
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::Cast(tmpBf16, tmpA, AscendC::RoundMode::CAST_RINT, HALF_BT * KD);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::DataCopy(gWsKvb[kvbBase + rowOff * KD], tmpBf16, HALF_BT * KD);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);

            // 1b. Q -> gWsKq[kqBase + (64+rowOff)*KD]
            run_conv1d_silu_head(0, qCol, bos, seq_t, p_gt0, p_valid, slot, cs_in_idx, has_init);
            run_l2norm_32x128(p_my_rows);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::Cast(tmpBf16, tmpA, AscendC::RoundMode::CAST_RINT, HALF_BT * KD);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::DataCopy(gWsKq[kqBase + (CHUNK_T + rowOff) * KD], tmpBf16, HALF_BT * KD);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);

            // 1c. V_b -> gWsKvb[kvbBase + (64+rowOff)*VD]
            run_conv1d_silu_head(2, vCol, bos, seq_t, p_gt0, p_valid, slot, cs_in_idx, has_init);
            AscendC::Brcb(rmsBrcb, betaNext[rowOff], 4, AscendC::BrcbRepeatParams(1, 8));
            AscendC::PipeBarrier<PIPE_V>();
            {
                AscendC::BinaryRepeatParams brcb128(1, 1, 0, 16, 16, 1);
                AscendC::Mul(tmpA[0],  tmpA[0],  rmsBrcb, 64, HALF_BT, brcb128);
                AscendC::Mul(tmpA[64], tmpA[64], rmsBrcb, 64, HALF_BT, brcb128);
                AscendC::PipeBarrier<PIPE_V>();
            }
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::Cast(tmpBf16, tmpA, AscendC::RoundMode::CAST_RINT, HALF_BT * VD);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::DataCopy(gWsKvb[kvbBase + (CHUNK_T + rowOff) * VD], tmpBf16, HALF_BT * VD);

            AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(FLAG_QKV_READY);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
        };

        // Prologue: prepare chunk 0 into slot 0 and wake AIC Phase 1!
        run_phase1_to_slot(0);

        for (int32_t it = 0; it < NT; ++it) {
            int32_t t0 = it * static_cast<int32_t>(CHUNK_T);
            int32_t rem = seq_t - t0;
            int32_t valid_rows = (rem >= static_cast<int32_t>(CHUNK_T)) ? static_cast<int32_t>(CHUNK_T) : rem;
            int32_t g_t0 = bos + t0;
            int32_t my_rows = valid_rows - static_cast<int32_t>(rowOff);
            if (my_rows < 0) my_rows = 0;
            if (my_rows > static_cast<int32_t>(HALF_BT)) my_rows = static_cast<int32_t>(HALF_BT);

            // Promote precomputed gNextAll[0..319] -> gAll[0..319] in 1 vector op (5 repeats = 10ns!)
            AscendC::Adds(gAll, gNextAll, 0.0f, 5 * CHUNK_T);
            AscendC::PipeBarrier<PIPE_V>();

            // While AIC computes [K;Q]@K^T: publish H_bf16 AND precompute exp(g_i - g_j) causal mask!
            AscendC::Cast(tmpBf16, hFp32, AscendC::RoundMode::CAST_RINT, KD * HALF_V);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
            AscendC::DataCopy(gWsH[vColOff], tmpBf16, cp128x64_bf16_to_128);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);

            AscendC::Brcb(brcbBuf, gCur[rowOff], 4, AscendC::BrcbRepeatParams(1, 8));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Add(qkMask, negG, brcbBuf, CHUNK_T, HALF_BT,
                         AscendC::BinaryRepeatParams(1, 1, 0, 8, 0, 1));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mins(qkMask, qkMask, 0.0f, HALF_BT * CHUNK_T);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Exp(qkMask, qkMask, HALF_BT * CHUNK_T);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(qkMask, qkMask, causalMask, HALF_BT * CHUNK_T); // [32, 64] lower-tri exp(g_i-g_j)

            // =========================================================================
            // AIV PHASE 2: Wait KKT_QK_READY -> A_mask + Exact 32x32 Inverse (D_top / D_bot) + (-L_bl)
            // =========================================================================
            AscendC::CrossCoreWaitFlag(FLAG_KKT_QK_READY);

            // 2a. A_mask = (Q @ K^T) * qkMask -> gWsAmask[rowOff*64]
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::DataCopy(qkF32, gWsKktQk[(CHUNK_T + rowOff) * CHUNK_T], HALF_BT * CHUNK_T);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::Mul(qkF32, qkF32, qkMask, HALF_BT * CHUNK_T);
            if (my_rows < static_cast<int32_t>(HALF_BT)) {
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Duplicate(qkF32[my_rows * CHUNK_T], 0.0f, (HALF_BT - my_rows) * CHUNK_T);
            }
            AscendC::PipeBarrier<PIPE_V>();
            // Wait gWsH (EVENT_ID1) before reusing tmpBf16Hi (overlaps tmpBf16[4096..8191])!
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
            AscendC::Cast(tmpBf16Hi, qkF32, AscendC::RoundMode::CAST_RINT, HALF_BT * CHUNK_T);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
            AscendC::DataCopy(gWsAmask[rowOff * CHUNK_T], tmpBf16Hi, HALF_BT * CHUNK_T);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);

            // 2b. ZERO-SCALAR: Load K@K^T -> X = -L (strictly lower-tri) -> gWsX64 & A_1 = I - L -> gWsA64!
            // MUST wait V_MTE2 before overwriting qkF32 (read by Cast above)!
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::DataCopy(qkF32, gWsKktQk[rowOff * CHUNK_T], HALF_BT * CHUNK_T);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

            // qkF32 = (K@K^T) * qkMask * strictMask * (-beta) = -L (strictly lower triangular!)
            AscendC::Mul(qkF32, qkF32, qkMask, HALF_BT * CHUNK_T);
            AscendC::Muls(tmpA[0], betaCur[rowOff], -1.0f, HALF_BT);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(qkF32, qkF32, strictMask, HALF_BT * CHUNK_T);
            AscendC::Brcb(rmsBrcb, tmpA[0], 4, AscendC::BrcbRepeatParams(1, 8));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(qkF32, qkF32, rmsBrcb, CHUNK_T, HALF_BT,
                         AscendC::BinaryRepeatParams(1, 1, 0, 8, 8, 1));
            AscendC::PipeBarrier<PIPE_V>();

            // 2b-solve: 100% VECTORIZED PIPE_V Exact FP32 32x32 forward-sub (ZERO scalar loops!)
            //   Extract 32x32 diagonal block (-L_diag, diag==0) from qkF32[rowOff] -> tmpA [32, 32]
            //   For k = 1..30: A[k+1..31, :] += A[k+1..31, k] * A[k, :]  (4 PIPE_V ops/step!)
            //   Then A += eye32 -> write back into qkF32[rowOff] -> publish gWsA64[rowOff*64]!
            AscendC::Adds(tmpA, qkF32[rowOff], 0.0f, HALF_BT, HALF_BT, AscendC::UnaryRepeatParams(1, 1, 4, 8));
            AscendC::PipeBarrier<PIPE_V>();
            for (uint32_t k = 1; k < HALF_BT - 1; ++k) {
                uint32_t nRows = (HALF_BT - 1) - k;
                AscendC::Gather(rmsSum, tmpA, colIdx32, k * 4, HALF_BT);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Brcb(rmsBrcb, rmsSum, 4, AscendC::BrcbRepeatParams(1, 8));
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(tmpB, tmpA[k * HALF_BT], rmsBrcb[(k + 1) * 8], HALF_BT, static_cast<uint8_t>(nRows),
                             AscendC::BinaryRepeatParams(1, 1, 0, 4, 0, 1));
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(tmpA[(k + 1) * HALF_BT], tmpA[(k + 1) * HALF_BT], tmpB, nRows * HALF_BT);
                AscendC::PipeBarrier<PIPE_V>();
            }
            AscendC::Add(tmpA, tmpA, eye32, HALF_BT * HALF_BT);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Adds(qkF32[rowOff], tmpA, 0.0f, HALF_BT, HALF_BT, AscendC::UnaryRepeatParams(1, 1, 8, 4));
            AscendC::PipeBarrier<PIPE_V>();

            // Publish exact 32x32 A_top (AIV0) / [-L_bl, A_bot] (AIV1) to gWsA64[rowOff*64] (ONE DataCopy!)
            AscendC::Cast(tmpBf16, qkF32, AscendC::RoundMode::CAST_RINT, HALF_BT * CHUNK_T);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID2);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::DataCopy(gWsA64[rowOff * CHUNK_T], tmpBf16, HALF_BT * CHUNK_T);

            AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(FLAG_A32_READY);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);

            // =========================================================================
            // DOUBLE OVERLAP: While AIC computes Phase 2(it) (Euler + W + U + [W;Q]@H),
            // AIV immediately precomputes Phase 1(it + 1) into ping-pong slot (it+1)&1!
            // =========================================================================
            if (it + 1 < NT) {
                run_phase1_to_slot(it + 1);
            }

            // =========================================================================
            // AIV PHASE 3: Wait WQH_U_READY -> V_new = U - W@H -> publish V_new_s & V_new
            // =========================================================================
            AscendC::Brcb(brcbBuf, expDg, 8, AscendC::BrcbRepeatParams(1, 8));
            AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID1);
            float exp_glast = expG.GetValue(valid_rows - 1);

            AscendC::CrossCoreWaitFlag(FLAG_WQH_U_READY);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::DataCopy(tmpB, gWsU[vColOff], cp64x64_f32_128);
            AscendC::DataCopy(tmpA, gWsWqh[vColOff], cp64x64_f32_128);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

            AscendC::Sub(tmpB, tmpB, tmpA, CHUNK_T * HALF_V); // tmpB = V_new [64, 64]
            AscendC::PipeBarrier<PIPE_V>();
            if (valid_rows < static_cast<int32_t>(CHUNK_T)) {
                AscendC::Duplicate(tmpB[valid_rows * HALF_V], 0.0f, (CHUNK_T - valid_rows) * HALF_V);
                AscendC::PipeBarrier<PIPE_V>();
            }
            // V_new_s = V_new * exp(g_last - g)
            AscendC::Mul(tmpA, tmpB, brcbBuf, HALF_V, CHUNK_T,
                         AscendC::BinaryRepeatParams(1, 1, 0, 8, 8, 1));
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(tmpBf16, tmpA, AscendC::RoundMode::CAST_RINT, CHUNK_T * HALF_V);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
            AscendC::DataCopy(gWsVnew[CHUNK_T * VD + vColOff], tmpBf16, cp64x64_bf16_to_128);
            AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(FLAG_VNEW_S_READY);

            AscendC::Cast(tmpBf16Hi, tmpB, AscendC::RoundMode::CAST_RINT, CHUNK_T * HALF_V);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
            AscendC::DataCopy(gWsVnew[vColOff], tmpBf16Hi, cp64x64_bf16_to_128);
            AscendC::CrossCoreSetFlag<0x2, PIPE_MTE3>(FLAG_VNEW_READY);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);

            // Scale resident H_fp32 while AIC computes H_delta
            AscendC::Brcb(brcbBuf, expG, 8, AscendC::BrcbRepeatParams(1, 8));
            AscendC::Muls(hFp32, hFp32, exp_glast, KD * HALF_V);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);

            // Wait H_delta -> update resident H_fp32
            AscendC::CrossCoreWaitFlag(FLAG_HD_READY);
            AscendC::DataCopy(tmpA, gWsHd[vColOff], cp64x64_f32_128);
            AscendC::DataCopy(tmpB, gWsHd[CHUNK_T * VD + vColOff], cp64x64_f32_128);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::Add(hFp32[0], hFp32[0], tmpA, CHUNK_T * HALF_V);
            AscendC::Add(hFp32[CHUNK_T * HALF_V], hFp32[CHUNK_T * HALF_V], tmpB, CHUNK_T * HALF_V);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);

            // =========================================================================
            // AIV PHASE 4: Row-Split Output + Fused RMSNormGated(O, Z, norm_w, eps) -> gOut
            // =========================================================================
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);

            AscendC::DataCopy(tmpA, gWsWqh[CHUNK_T * VD + rowOff * VD], HALF_BT * VD);
            AscendC::CrossCoreWaitFlag(FLAG_OI_READY);
            AscendC::DataCopy(tmpB, gWsOi[rowOff * VD], HALF_BT * VD);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);

            // Prefetch Z directly from mixed_qkvz[g_t0 + rowOff, zCol..zCol+128]!
            if (my_rows > 0 && p.use_gated_norm) {
                AscendC::DataCopyParams cpZ;
                cpZ.blockCount = static_cast<uint16_t>(my_rows);
                cpZ.blockLen = (VD * 2) / 32;
                cpZ.srcStride = static_cast<uint16_t>(((p.qkvz_stride - VD) * 2) / 32);
                cpZ.dstStride = 0;
                int64_t zOff = static_cast<int64_t>(g_t0 + static_cast<int32_t>(rowOff)) * p.qkvz_stride + zCol;
                AscendC::DataCopy(rawBf16, gQkvz[zOff], cpZ);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
            }

            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
            if (my_rows > 0) {
                AscendC::BinaryRepeatParams brcb128(1, 1, 0, 16, 16, 1);
                AscendC::Mul(tmpA[0],  tmpA[0],  brcbBuf[rowOff * 8], 64, HALF_BT, brcb128);
                AscendC::Mul(tmpA[64], tmpA[64], brcbBuf[rowOff * 8], 64, HALF_BT, brcb128);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Add(tmpA, tmpA, tmpB, HALF_BT * VD);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Muls(tmpA, tmpA, p.scale, HALF_BT * VD);
                AscendC::PipeBarrier<PIPE_V>();

                const uint32_t my_elems = static_cast<uint32_t>(my_rows) * VD;
                if (p.use_gated_norm) {
                    AscendC::Mul(tmpB, tmpA, tmpA, my_elems);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Add(tmpB[0], tmpB[0], tmpB[64], 64, static_cast<uint8_t>(my_rows),
                                 AscendC::BinaryRepeatParams(1, 1, 1, 16, 16, 16));
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::WholeReduceSum<float>(rmsSum, tmpB, 64, static_cast<uint8_t>(my_rows), 1, 1, 16);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Muls(rmsSum, rmsSum, 1.0f / static_cast<float>(VD), HALF_BT);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Adds(rmsSum, rmsSum, p.norm_eps, HALF_BT);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Sqrt(rmsSum, rmsSum, HALF_BT);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Reciprocal(rmsSum, rmsSum, HALF_BT);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Brcb(rmsBrcb, rmsSum, 4, AscendC::BrcbRepeatParams(1, 8));
                    AscendC::PipeBarrier<PIPE_V>();

                    AscendC::Mul(tmpA[0],  tmpA[0],  rmsBrcb, 64, static_cast<uint8_t>(my_rows), brcb128);
                    AscendC::Mul(tmpA[64], tmpA[64], rmsBrcb, 64, static_cast<uint8_t>(my_rows), brcb128);
                    AscendC::PipeBarrier<PIPE_V>();

                    AscendC::BinaryRepeatParams w128(1, 1, 1, 16, 16, 0);
                    AscendC::Mul(tmpA[0],  tmpA[0],  normWF32[0],  64, static_cast<uint8_t>(my_rows), w128);
                    AscendC::Mul(tmpA[64], tmpA[64], normWF32[64], 64, static_cast<uint8_t>(my_rows), w128);
                    AscendC::PipeBarrier<PIPE_V>();

                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID2);
                    AscendC::Cast(tmpB, rawBf16, AscendC::RoundMode::CAST_NONE, my_elems);
                    AscendC::PipeBarrier<PIPE_V>();

                    if (p.use_gated_norm == 1) {
                        AscendC::Mul(tmpA, tmpA, tmpB, my_elems);
                        AscendC::PipeBarrier<PIPE_V>();
                    }
                    AscendC::Muls(tmpB, tmpB, -1.0f, my_elems);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Mins(tmpB, tmpB, 80.0f, my_elems);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Exp(tmpB, tmpB, my_elems);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Adds(tmpB, tmpB, 1.0f, my_elems);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Reciprocal(tmpB, tmpB, my_elems);
                    AscendC::PipeBarrier<PIPE_V>();
                    AscendC::Mul(tmpA, tmpA, tmpB, my_elems);
                    AscendC::PipeBarrier<PIPE_V>();
                }
                AscendC::Cast(tmpBf16Hi, tmpA, AscendC::RoundMode::CAST_RINT, my_elems);
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
                {
                    const int64_t out_stride = static_cast<int64_t>(p.H_v) * VD;
                    AscendC::DataCopyParams cpOut;
                    cpOut.blockCount = static_cast<uint16_t>(my_rows);
                    cpOut.blockLen = (VD * 2) / 32;
                    cpOut.srcStride = 0;
                    cpOut.dstStride = static_cast<uint16_t>(((out_stride - VD) * 2) / 32);
                    int64_t oOff = static_cast<int64_t>(g_t0 + static_cast<int32_t>(rowOff)) * out_stride +
                                   static_cast<int64_t>(i_h) * VD;
                    AscendC::DataCopy(gOut[oOff], tmpBf16Hi, cpOut);
                }
                AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
            }
        } // end chunk loop

        // =========================================================================
        // SEQUENCE END: In-place writeback of ssm_state & conv_state (NO gather/scatter!)
        // =========================================================================
        if (p.update_states && slot > p.null_block_id) {
            if (p.ssm_is_vk) {
                int64_t ssmVkOff = static_cast<int64_t>(slot) * p.ssm_state_slot_stride +
                                   static_cast<int64_t>(i_h) * VD * KD + static_cast<int64_t>(vColOff) * KD;
                if (p.ssm_is_bf16) {
                    AscendC::Cast(tmpBf16, hFp32, AscendC::RoundMode::CAST_RINT, KD * HALF_V);
                    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                    __ubuf__ uint16_t* pSrc = reinterpret_cast<__ubuf__ uint16_t*>(tmpBf16.GetPhyAddr());
                    __ubuf__ uint16_t* pDst = reinterpret_cast<__ubuf__ uint16_t*>(tmpA.GetPhyAddr());
                    for (uint32_t k = 0; k < KD; ++k) {
                        __ubuf__ uint16_t* rowSrc = pSrc + k * HALF_V;
                        for (uint32_t v = 0; v < HALF_V; ++v) {
                            pDst[v * KD + k] = rowSrc[v];
                        }
                    }
                    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
                    AscendC::DataCopy(gSsmBf16[ssmVkOff], tmpA.ReinterpretCast<bfloat16_t>(), HALF_V * KD);
                } else {
                    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
                    __ubuf__ float* pSrc = reinterpret_cast<__ubuf__ float*>(hFp32.GetPhyAddr());
                    __ubuf__ float* pDst = reinterpret_cast<__ubuf__ float*>(tmpA.GetPhyAddr());
                    for (uint32_t vh = 0; vh < 2; ++vh) {
                        for (uint32_t k = 0; k < KD; ++k) {
                            __ubuf__ float* rowSrc = pSrc + k * HALF_V + vh * 32;
                            for (uint32_t lv = 0; lv < 32; ++lv) {
                                pDst[lv * KD + k] = rowSrc[lv];
                            }
                        }
                        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
                        AscendC::DataCopy(gSsmFp32[ssmVkOff + static_cast<int64_t>(vh * 32) * KD], tmpA, 32 * KD);
                        AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
                    }
                }
            } else {
                int64_t ssmOff = static_cast<int64_t>(slot) * p.ssm_state_slot_stride +
                                 static_cast<int64_t>(i_h) * KD * VD + vColOff;
                if (p.ssm_is_bf16) {
                    AscendC::Cast(tmpBf16, hFp32, AscendC::RoundMode::CAST_RINT, KD * HALF_V);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                    AscendC::DataCopy(gSsmBf16[ssmOff], tmpBf16, cp128x64_bf16_to_128);
                } else {
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
                    AscendC::DataCopy(gSsmFp32[ssmOff], hFp32, cp128x64_f32_to_128);
                }
            }
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);

            // Write last 3 raw rows to conv_state[slot, 0..2, col] (subId == 0 only; Q/K only when i_h % gqa == 0!)
            if (subId == 0) {
                int32_t s_start = (i_h % gqa == 0) ? 0 : 2; // 0..2 (Q,K,V) for even i_h; 2 (V only) for odd i_h
                for (int32_t s = s_start; s < 3; ++s) {
                    int64_t col = segCols[s];
                    int64_t csInBase  = static_cast<int64_t>(cs_in_idx) * p.conv_state_in_slot_stride + col;
                    int64_t csOutBase = static_cast<int64_t>(slot) * p.conv_state_out_slot_stride + col;
                    if (seq_t >= static_cast<int32_t>(CONV_HIST)) {
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                        AscendC::DataCopyParams cpIn;
                        cpIn.blockCount = CONV_HIST;
                        cpIn.blockLen = (VD * 2) / 32;
                        cpIn.srcStride = static_cast<uint16_t>(((p.qkvz_stride - VD) * 2) / 32);
                        cpIn.dstStride = 0;
                        AscendC::DataCopy(rawBf16, gQkvz[static_cast<int64_t>(eos - static_cast<int32_t>(CONV_HIST)) * p.qkvz_stride + col], cpIn);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
                    } else {
                        // Short sequence (< 3 tokens): shift old conv_state (or zeros if !has_init) + append seq_t rows
                        AscendC::Duplicate(rawBf16.ReinterpretCast<uint16_t>(), static_cast<uint16_t>(0), CONV_HIST * VD);
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
                        int32_t keep = static_cast<int32_t>(CONV_HIST) - seq_t;
                        if (has_init && keep > 0) {
                            AscendC::DataCopyParams cpOld;
                            cpOld.blockCount = static_cast<uint16_t>(keep);
                            cpOld.blockLen = (VD * 2) / 32;
                            cpOld.srcStride = static_cast<uint16_t>(((p.qkv_width - VD) * 2) / 32);
                            cpOld.dstStride = 0;
                            AscendC::DataCopy(rawBf16[0], gConvStateIn[csInBase + static_cast<int64_t>(seq_t) * p.qkv_width], cpOld);
                        }
                        AscendC::DataCopyParams cpNew;
                        cpNew.blockCount = static_cast<uint16_t>(seq_t);
                        cpNew.blockLen = (VD * 2) / 32;
                        cpNew.srcStride = static_cast<uint16_t>(((p.qkvz_stride - VD) * 2) / 32);
                        cpNew.dstStride = 0;
                        AscendC::DataCopy(rawBf16[keep * VD], gQkvz[static_cast<int64_t>(bos) * p.qkvz_stride + col], cpNew);
                        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
                    }
                    AscendC::DataCopyParams cpCsOut;
                    cpCsOut.blockCount = CONV_HIST;
                    cpCsOut.blockLen = (VD * 2) / 32;
                    cpCsOut.srcStride = 0;
                    cpCsOut.dstStride = static_cast<uint16_t>(((p.qkv_width - VD) * 2) / 32);
                    AscendC::DataCopy(gConvStateOut[csOutBase], rawBf16, cpCsOut);
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(EVENT_ID0);
                }
            }
        }
    }
    AscendC::PipeBarrier<PIPE_ALL>();
#endif
}

extern "C" int rtGetC2cCtrlAddr(uint64_t* addr, uint32_t* len);

void launch_gdn_mega_prefill_v6(
    uint32_t blockDim, void* stream,
    void* mixed_qkvz, void* mixed_ba, void* conv_w_t, void* conv_bias,
    void* a_log, void* dt_bias, void* norm_w,
    void* conv_state_in, void* conv_state_out, void* ssm_state,
    void* cu_seqlens, void* state_indices, void* has_init_state,
    void* out, void* ws,
    GdnMegaPrefillV6Params p)
{
    p.ws_addr = reinterpret_cast<uint64_t>(ws);
    uint64_t ffts_addr = 0;
    uint32_t ffts_len = 0;
    rtGetC2cCtrlAddr(&ffts_addr, &ffts_len);
    p.ffts_addr = ffts_addr;

    gdn_mega_prefill_v6_kernel<<<blockDim, nullptr, stream>>>(
        reinterpret_cast<uint8_t*>(mixed_qkvz),
        reinterpret_cast<uint8_t*>(mixed_ba),
        reinterpret_cast<uint8_t*>(conv_w_t),
        reinterpret_cast<uint8_t*>(conv_bias),
        reinterpret_cast<uint8_t*>(a_log),
        reinterpret_cast<uint8_t*>(dt_bias),
        reinterpret_cast<uint8_t*>(norm_w),
        reinterpret_cast<uint8_t*>(conv_state_in),
        reinterpret_cast<uint8_t*>(conv_state_out),
        reinterpret_cast<uint8_t*>(ssm_state),
        reinterpret_cast<uint8_t*>(cu_seqlens),
        reinterpret_cast<uint8_t*>(state_indices),
        reinterpret_cast<uint8_t*>(has_init_state),
        reinterpret_cast<uint8_t*>(out),
        p);
}
