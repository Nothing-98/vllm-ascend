// SPDX-License-Identifier: Apache-2.0
#include "kernel_operator.h"
using namespace AscendC;
extern "C" __global__ __aicore__ void qsa_pool4(GM_ADDR raw, GM_ADDR pooled, uint32_t rows, uint32_t stride) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr uint32_t G=16, D=128, T=G*D;
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    pipe.InitBuffer(buf, 16*T+32);
    auto b=buf.Get<bfloat16_t>();
    auto acc=b[4*T].ReinterpretCast<float>();
    auto tmp=acc[T];
    GlobalTensor<bfloat16_t> x,y;
    x.SetGlobalBuffer((__gm__ bfloat16_t*)raw);
    y.SetGlobalBuffer((__gm__ bfloat16_t*)pooled);
    DataCopyParams cp{G,D/16,static_cast<uint16_t>((4*stride-D)/16),0};
    for (uint32_t g=GetBlockIdx()*G;g<rows/4;g+=GetBlockNum()*G) {
        for (uint32_t j=0;j<4;++j) DataCopy(b[j*T],x[(g*4+j)*stride],cp);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Cast(acc,b,RoundMode::CAST_NONE,T);
        for(uint32_t j=1;j<4;++j) {
            Cast(tmp,b[j*T],RoundMode::CAST_NONE,T);
            PipeBarrier<PIPE_V>();
            Add(acc,acc,tmp,T);
            PipeBarrier<PIPE_V>();
        }
        Muls(acc,acc,0.25f,T);
        PipeBarrier<PIPE_V>();
        Cast(b,acc,RoundMode::CAST_RINT,T);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(y[g*D],b,T);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}
