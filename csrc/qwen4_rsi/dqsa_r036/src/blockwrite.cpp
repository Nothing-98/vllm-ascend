// S26 WP-Y1, TP1 1215 C8. Input = Q+gate interleaved by head, K, V, IQ, IK.
// One or three clamped position axes per token. Weights are offset and rounded offline.
#include "kernel_operator.h"
using namespace AscendC;
using B = bfloat16_t;
namespace {
__aicore__ inline void fence() { PipeBarrier<PIPE_V>(); }
__aicore__ inline void roundB(LocalTensor<float> x, LocalTensor<B> tmp, uint32_t n) {
    Cast(tmp,x,RoundMode::CAST_RINT,n); fence();
    Cast(x,tmp,RoundMode::CAST_NONE,n); fence();
}
}
namespace {
template<int COUNT, int DIM>
__aicore__ inline void rotate(LocalTensor<float> x,LocalTensor<float> tr,LocalTensor<float> y,LocalTensor<B> tmp) {
    constexpr uint8_t pitch=DIM/8;
    BinaryRepeatParams muls{1,1,1,4,pitch,0};
    BinaryRepeatParams adds{1,1,1,pitch,4,4};
    auto a=y,b=y[COUNT*32],c=y[COUNT*64],d=y[COUNT*96];
    Mul(a,x,tr,32,COUNT,muls);
    Mul(b,x[32],tr[32],32,COUNT,muls);
    Mul(c,x[32],tr,32,COUNT,muls);
    Mul(d,x,tr[32],32,COUNT,muls);
    fence();
    if constexpr (DIM==128) roundB(a,tmp,COUNT*128);
    Sub(x,a,b,32,COUNT,adds);Add(x[32],c,d,32,COUNT,adds);fence();
}
}
extern "C" __global__ __aicore__ void dq_prewrite(
    GM_ADDR src, GM_ADDR weight, GM_ADDR cs, GM_ADDR q, GM_ADDR gate,
    GM_ADDR K, GM_ADDR V, GM_ADDR KS, GM_ADDR INV, GM_ADDR SLOT, uint32_t np, GM_ADDR iq, GM_ADDR ik, GM_ADDR pos, uint32_t m, uint32_t mode, uint32_t cacheRows, uint32_t axes) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    TBuf<TPosition::VECCALC> arena;
    pipe.InitBuffer(arena, 160*1024);
    auto mem=arena.Get<float>();
    auto x=mem[0],sq=mem[5120],w=mem[10240],acc=mem[20704],padded=mem[20800],r=mem[20992],tr=mem[21024],rot=mem[21120];
    constexpr uint32_t tmpOffset=2*5120+24000;
    static_assert(tmpOffset%8==0 && tmpOffset+512<=160*1024/4);
    auto tmp=mem[tmpOffset].ReinterpretCast<B>();
    GlobalTensor<int64_t> positions; positions.SetGlobalBuffer((__gm__ int64_t*)pos);
    GlobalTensor<B> in,cache,oq,og,ok,ov,oi,ot;
    GlobalTensor<float> weights;
    in.SetGlobalBuffer((__gm__ B*)src); cache.SetGlobalBuffer((__gm__ B*)cs);
    weights.SetGlobalBuffer((__gm__ float*)weight);
    oq.SetGlobalBuffer((__gm__ B*)q);og.SetGlobalBuffer((__gm__ B*)gate);
    GlobalTensor<int8_t> gKCache,gVCache;
    GlobalTensor<int64_t> slots;
    GlobalTensor<float> gKeyScales,inv;
    slots.SetGlobalBuffer((__gm__ int64_t*)SLOT);
    gKCache.SetGlobalBuffer((__gm__ int8_t*)K);
    gVCache.SetGlobalBuffer((__gm__ int8_t*)V);
    gKeyScales.SetGlobalBuffer((__gm__ float*)KS);
    inv.SetGlobalBuffer((__gm__ float*)INV);
    auto invVsUb=mem[35584];
    DataCopy(invVsUb,inv,512U);
    constexpr uint32_t HEAD_DIM=256,KV_HEADS=2;
    constexpr float K_SCALE_EPS=1.1920928955078125e-7f;
    DataCopyParams nzWriteParams{8,1,0,3};
    DataCopyExtParams ksWriteParams{1,4,0,0,0};
    oi.SetGlobalBuffer((__gm__ B*)iq);ot.SetGlobalBuffer((__gm__ B*)ik);
    // 5120 weights, 5120 head offsets, 24x8 reduction offsets, 32 reciprocal widths.
    DataCopy(w,weights,10464U);
    auto lanes=mem[35200].ReinterpretCast<uint32_t>();
    if(axes==3) DataCopy(mem[35200],weights[10464],64U);
    Duplicate(acc,0.f,96U);
    PipeBarrier<PIPE_ALL>();
    const bool overlap=(mode & 2U)!=0;
    uint32_t step=GetBlockNum();
    const uint32_t first=GetBlockIdx();
    uint32_t iter=0;
    for(uint32_t row=first;row<m;row+=step,++iter){
        // Two input/output banks. Reuse a bank only after the previous store.
        const uint32_t bank=overlap?(iter&1U):0;
        auto bf=mem[24000+bank*5120].ReinterpretCast<B>();
        auto extra=bf[5120],trig=bf[9856];
        if(overlap && iter>=2) WaitFlag<HardEvent::MTE3_MTE2>(bank);
        const uint32_t base=row*9856U;
        for(uint32_t axis=0;axis<axes;++axis) {
            const int64_t p=(mode&1U)?positions.GetValue(row+axis*m):static_cast<int64_t>(row);
            const uint32_t cp=p<0?0U:(p>=cacheRows?cacheRows-1U:static_cast<uint32_t>(p));
            DataCopy(trig[axis*64],cache[cp*64],64U);
        }
        DataCopyParams heads{16,16,16,0};
        DataCopy(bf,in[base],heads);
        DataCopy(extra,in[base+256],heads);
        DataCopy(bf[4096],in[base+8192],512U);
        DataCopy(extra[4096],in[base+8704],512U);
        DataCopy(bf[4608],in[base+9216],512U);
        DataCopy(extra[4608],in[base+9728],128U);

        SetFlag<HardEvent::MTE2_V>(bank);WaitFlag<HardEvent::MTE2_V>(bank);
        Cast(x,bf,RoundMode::CAST_NONE,5120U);if(axes==3) {
            Cast(rot,trig,RoundMode::CAST_NONE,192U);fence();
            Gather(tr,rot,lanes,0U,64U);
        } else { Cast(tr,trig,RoundMode::CAST_NONE,64U); }
        fence();
        Mul(sq,x,x,5120U);fence();
        WholeReduceSum<float>(acc,sq,64,80,1,1,8);fence();
        Gather(padded,acc,mem[20480].ReinterpretCast<uint32_t>(),0U,192U);fence();
        BlockReduceSum<float>(r,padded,3,64,1,1,8);fence();
        Mul(r,r,mem[20672],24U);fence();
        Adds(r,r,1.e-6f,24U);fence();
        Sqrt(r,r,24U);fence();
        // Avoid extra rounding at BF16 midpoints before the indexer's rotary products.
        Gather(sq[4608],r,mem[19968].ReinterpretCast<uint32_t>(),0U,512U);
        Mul(x[4608],x[4608],w[4608],512U);fence();
        Duplicate(padded,1.f,24U);fence();
        Div(r,padded,r,24U);fence();
        Gather(sq,r,mem[15360].ReinterpretCast<uint32_t>(),0U,4608U);fence();
        Mul(x,x,sq,4608U);Div(x[4608],x[4608],sq[4608],512U);fence();
        Mul(x,x,w,4608U);fence();
        roundB(x[4608],tmp,512);
        rotate<18,256>(x,tr,rot,tmp);
        rotate<4,128>(x[4608],tr,rot,tmp);
        Cast(bf,x,RoundMode::CAST_RINT,5120U);
        SetFlag<HardEvent::V_MTE3>(bank);WaitFlag<HardEvent::V_MTE3>(bank);
        DataCopy(oq[row*4096],bf,4096U); DataCopy(og[row*4096],extra,4096U);
        auto slot=slots.GetValue(row);
        if(slot>=0 && slot<(int64_t)np*128){
            const auto page=slot/128,token=slot%128;
            auto kBf16Ub=bf[4096], vBf16Ub=extra[4096];
            auto kF32Ub=mem[0],vF32Ub=mem[512],kAbsUb=mem[1024];
            auto kF16Ub=mem[1536].ReinterpretCast<half>(),vF16Ub=mem[1792].ReinterpretCast<half>();
            auto kI8Ub=mem[2048].ReinterpretCast<int8_t>(),vI8Ub=mem[2176].ReinterpretCast<int8_t>();
            auto redUb=mem[2304];
            fence();
        // K dynamic symmetric INT8 quantization (both kv heads together)
        AscendC::Cast(kF32Ub, kBf16Ub, AscendC::RoundMode::CAST_NONE, KV_HEADS * HEAD_DIM);
        AscendC::Cast(vF32Ub, vBf16Ub, AscendC::RoundMode::CAST_NONE, KV_HEADS * HEAD_DIM);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Abs(kAbsUb, kF32Ub, KV_HEADS * HEAD_DIM);
        AscendC::Mul(vF32Ub, vF32Ub, invVsUb, KV_HEADS * HEAD_DIM);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::ReduceMax(redUb[0], kAbsUb[0], kAbsUb[0], HEAD_DIM, false);
        AscendC::ReduceMax(redUb[1], kAbsUb[HEAD_DIM], kAbsUb[HEAD_DIM], HEAD_DIM, false);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

        float ks0 = redUb.GetValue(0) * (1.0f / 127.0f);
        float ks1 = redUb.GetValue(1) * (1.0f / 127.0f);
        if (ks0 < K_SCALE_EPS) ks0 = K_SCALE_EPS;
        if (ks1 < K_SCALE_EPS) ks1 = K_SCALE_EPS;
        redUb.SetValue(0, ks0);
        redUb.SetValue(8, ks1); // 32B aligned offset for DataCopyPad

        AscendC::Muls(kF32Ub[0], kF32Ub[0], 1.0f / ks0, HEAD_DIM);
        AscendC::Muls(kF32Ub[HEAD_DIM], kF32Ub[HEAD_DIM], 1.0f / ks1, HEAD_DIM);
        // Clamp V to [-128, 127]
        AscendC::Mins(vF32Ub, vF32Ub, 127.0f, KV_HEADS * HEAD_DIM);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Maxs(vF32Ub, vF32Ub, -128.0f, KV_HEADS * HEAD_DIM);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Cast(kF16Ub, kF32Ub, AscendC::RoundMode::CAST_RINT, KV_HEADS * HEAD_DIM);
        AscendC::Cast(vF16Ub, vF32Ub, AscendC::RoundMode::CAST_RINT, KV_HEADS * HEAD_DIM);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(kI8Ub, kF16Ub, AscendC::RoundMode::CAST_RINT, KV_HEADS * HEAD_DIM);
        AscendC::Cast(vI8Ub, vF16Ub, AscendC::RoundMode::CAST_RINT, KV_HEADS * HEAD_DIM);

        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);


            for(int h=0;h<2;h++){
                auto offset=(page*2+h)*32768+(token/4)*1024+(token%4)*32;
                DataCopy(gKCache[offset],kI8Ub[h*256],nzWriteParams);
                DataCopy(gVCache[offset],vI8Ub[h*256],nzWriteParams);
                DataCopyPad(gKeyScales[(page*2+h)*128+token],redUb[h*8],ksWriteParams);
            }
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        }
        DataCopy(oi[row*512],bf[4608],512U); DataCopy(ot[row*128],extra[4608],128U);
        if(overlap) {
            if(row+step*2<m) SetFlag<HardEvent::MTE3_MTE2>(bank);
        } else { PipeBarrier<PIPE_ALL>(); }
    }
    PipeBarrier<PIPE_ALL>();
}

extern "C" void launch_prewrite(void* stream,void** x,uint32_t n,uint32_t np,uint32_t r,uint32_t axes){
#define P(i) reinterpret_cast<uint8_t*>(x[i])
    if(n) dq_prewrite<<<n>48?48:n, nullptr, stream>>>(P(0),P(1),P(2),P(3),P(4),P(5),P(6),P(7),P(8),P(9),np,P(10),P(11),P(12),n,3,r,axes);
#undef P
}
