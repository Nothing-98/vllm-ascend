#include "kernel_operator.h"
using namespace AscendC;
using B=bfloat16_t;
namespace {
__aicore__ inline void fence(){ PipeBarrier<PIPE_V>(); }
}
extern "C" __global__ __aicore__ void hc_quant_v2(GM_ADDR yy,GM_ADDR ww,GM_ADDR oo,GM_ADDR qq,GM_ADDR ss,uint32_t m,uint32_t mode) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GlobalTensor<B> Y,W,O;
    GlobalTensor<int8_t> Q;
    GlobalTensor<float> S;
    Y.SetGlobalBuffer((__gm__ B*)yy);W.SetGlobalBuffer((__gm__ B*)ww);
    O.SetGlobalBuffer((__gm__ B*)oo);Q.SetGlobalBuffer((__gm__ int8_t*)qq);
    S.SetGlobalBuffer((__gm__ float*)ss);
    TPipe pipe; TBuf<TPosition::VECCALC> arena;
    pipe.InitBuffer(arena,144*1024);
    auto f=arena.Get<float>();
    auto y=f[0],w=f[8192],work=f[16384],mx=f[20000],den=f[20032],s=f[20064];
    auto src=f[21024].ReinterpretCast<B>();
    auto dst=f[29216].ReinterpretCast<B>();
    auto q=f[31000].ReinterpretCast<int8_t>();
    auto h=f[31616].ReinterpretCast<half>();
    for(uint32_t row=GetBlockIdx();row<m;row+=GetBlockNum()){
        DataCopy(src,Y[row*8192],8192U);
        DataCopy(src[8192],W[row*8192],8192U);
        PipeBarrier<PIPE_ALL>();
        Cast(y,src,RoundMode::CAST_NONE,8192U);
        Cast(w,src[8192],RoundMode::CAST_NONE,8192U);fence();
        Muls(w,w,-1.f,8192U);fence();
        Exp(w,w,8192U);fence();
        Adds(w,w,1.f,8192U);fence();
        if(mode&4U){
            Div(y,y,w,8192U);
        }else{
            Reciprocal(w,w,8192U);fence();Mul(y,y,w,8192U);
        }
        fence();
        Add(y,y,y[2048],2048U);fence();
        Add(y,y,y[4096],2048U);fence();
        Add(y,y,y[6144],2048U);fence();
        Muls(y,y,.25f,2048U);fence();
        Cast(dst,y,RoundMode::CAST_RINT,2048U);fence();
        Cast(y,dst,RoundMode::CAST_NONE,2048U);fence();
        Abs(w,y,2048U);fence();
        if (mode&16U) {
            WholeReduceMax<float>(work,w,64,32,1,1,8,ReduceOrder::ORDER_ONLY_VALUE);fence();
            WholeReduceMax<float>(mx,work,32,1,1,1,4,ReduceOrder::ORDER_ONLY_VALUE);fence();
        } else {
            ReduceMax<float>(mx,w,work,2048U,false);fence();
        }
        Duplicate(den,127.f,8U);fence();
        if(mode&1U)Div(s,mx,den,8U);else Muls(s,mx,1.f/127.f,8U);
        fence();
        Maxs(mx,mx,1.e-37f,8U);fence();
        Div(den,den,mx,8U);PipeBarrier<PIPE_ALL>();
        if(mode&2U){
            Duplicate(w,s.GetValue(0),2048U);fence();Maxs(w,w,1.e-37f,2048U);fence();
            Div(y,y,w,2048U);
        }else Muls(y,y,den.GetValue(0),2048U);
        fence();
        auto z=w.ReinterpretCast<int32_t>();
        Cast(z,y,RoundMode::CAST_RINT,2048U);fence();
        Cast(h,z,RoundMode::CAST_NONE,2048U);fence();
        Cast(q,h,RoundMode::CAST_RINT,2048U);PipeBarrier<PIPE_ALL>();
        if (!(mode&8U)) DataCopy(O[row*2048],dst,2048U);
        DataCopy(Q[row*2048],q,2048U);
        DataCopyPad(S[row],s,DataCopyExtParams{1,4,0,0,0});
        PipeBarrier<PIPE_ALL>();
    }
}
extern "C" void launch_hc_v2(void* st,void* y,void* w,void* out,void* q,void* s,uint32_t m,uint32_t mode) {
    if(m)hc_quant_v2<<<m>48?48:m,nullptr,st>>>(y,w,out,q,s,m,mode);
}
