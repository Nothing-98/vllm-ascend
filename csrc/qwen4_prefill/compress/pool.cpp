#include "kernel_operator.h"
using namespace AscendC;
using B=bfloat16_t;
#define PV PipeBarrier<PIPE_V>()
#define PALL PipeBarrier<PIPE_ALL>()
#define SIGNAL(a) SetFlag<HardEvent::a>(EVENT_ID0);WaitFlag<HardEvent::a>(EVENT_ID0)
extern "C" __global__ __aicore__ void qsa_r6(GM_ADDR X, GM_ADDR W, GM_ADDR R, GM_ADDR P, GM_ADDR I, GM_ADDR Y, GM_ADDR S, GM_ADDR Q, GM_ADDR A, GM_ADDR L, GM_ADDR H, GM_ADDR Btab, GM_ADDR Hp, uint32_t n, uint32_t stride, uint32_t page, uint32_t pitch, uint32_t capacity, uint32_t nrope, uint32_t p0, uint32_t p2, uint32_t nb, uint32_t ns, uint32_t hb, uint32_t ht, uint32_t rb, uint32_t rt, uint32_t rd, uint32_t bt, uint32_t nq, uint32_t usePos, float eps) {
 KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
 constexpr uint32_t D=128;
 GlobalTensor<B> x,w,r; GlobalTensor<int8_t> y;GlobalTensor<half> scales;
 x.SetGlobalBuffer((__gm__ B*)X); w.SetGlobalBuffer((__gm__ B*)W);r.SetGlobalBuffer((__gm__ B*)R);
 y.SetGlobalBuffer((__gm__ int8_t*)Y);scales.SetGlobalBuffer((__gm__ half*)S);
 auto slots=(__gm__ int64_t*)I; auto pos=(__gm__ int64_t*)P;
 TPipe pipe; TBuf<TPosition::VECCALC> buf; pipe.InitBuffer(buf,16384);
 auto b=buf.Get<B>(); auto acc=b[1024].ReinterpretCast<float>();auto t=acc[128],wt=t[512],cs=wt[128],p=cs[128],v=p[128],f=v[128],m=f[128];
 auto oi=b[4608].ReinterpretCast<int32_t>();auto oh=b[5120].ReinterpretCast<half>(); auto out=b[5376].ReinterpretCast<int8_t>();
 DataCopy(b[512],w,D); SIGNAL(MTE2_V); Cast(wt,b[512],RoundMode::CAST_NONE,D);PV;Adds(wt,wt,1.f,D);PV;
 #if defined(__DAV_C220_VEC__)
 uint64_t orig=get_ctrl(); set_ctrl(orig | (1ULL<<56));
#endif
 GlobalTensor<B> hist;hist.SetGlobalBuffer((__gm__ B*)H);
 auto ids=(__gm__ int32_t*)Q;auto starts=(__gm__ int32_t*)A;auto logical=(__gm__ int64_t*)L;
 auto blocks=(__gm__ int32_t*)Btab;auto rpos=(__gm__ int64_t*)Hp;
 for(uint32_t base=GetBlockIdx()*4;base<n;base+=GetBlockNum()*4) for(uint32_t row=base;row<base+4;row++){
    auto id=slots[row];if(id<0||id>=capacity)continue;
    int32_t owner=ids[row];if(owner<0||owner>=nq)continue;
    int32_t first=static_cast<int32_t>(row)-3;
    int32_t begin=starts[owner];
    int64_t offset=logical[row]-3;
    if(offset<0 || row>=starts[owner+1] || row<begin)continue;
    int64_t idx[3]={offset,offset,offset};
    if(first>=begin){
        DataCopyParams cp{4,8,static_cast<uint16_t>((stride-D)/16),0};
        DataCopy(b,x[first*stride],cp);
        if(usePos){ for(int k=0;k<3;k++)idx[k]=pos[first*p0+k*p2];}
    } else {
        int32_t block=blocks[owner*bt];
        if(block<0||block>=nb)continue;
        for(int k=0;k<4;k++){
            if(first+k<begin)DataCopy(b[k*D],hist[block*hb+((offset+k)%ns)*ht],D);
            else DataCopy(b[k*D],x[(first+k)*stride],D);
        }
        if(usePos){for(int k=0;k<3;k++)idx[k]=rpos[block*rb+(offset%ns)*rt+k*rd];}
    }
    for(int k=0;k<3;k++){if(idx[k]<0)idx[k]=0; if(idx[k]>=nrope)idx[k]=nrope-1;}
    bool multi=idx[1]!=idx[0]||idx[2]!=idx[0];
    DataCopy(b[640],r[idx[0]*64],64);
    if(multi){
        DataCopy(b[704],r[idx[1]*64],64); DataCopy(b[768],r[idx[2]*64],64);
        SIGNAL(MTE2_S);
        auto u=b.ReinterpretCast<uint16_t>();
        for(int k=0;k<32;k++){
            const int src=640+64*(k%3)+k;
            if(k%3){u.SetValue(640+k,u.GetValue(src));u.SetValue(672+k,u.GetValue(src+32));}
        }
        SIGNAL(S_V);
    } else {SIGNAL(MTE2_V);}
    Cast(t,b,RoundMode::CAST_NONE,512); Cast(cs,b[640],RoundMode::CAST_NONE,64);PV;
    Add(acc,t,t[D],D);PV;Add(acc,acc,t[2*D],D);PV;Add(acc,acc,t[3*D],D);PV;Muls(acc,acc,0.25f,D);PV;
    Cast(b,acc,RoundMode::CAST_RINT,D);PV;Cast(acc,b,RoundMode::CAST_NONE,D);PV;Mul(v,acc,acc,D);PV;
    Add(m,v,v[64],64);PV;WholeReduceSum<float>(f,m,64,1,1,1,8);PV;
    Muls(f,f,1.f/128,8);PV;Adds(f,f,eps,8);PV;SIGNAL(V_S);float den=__builtin_sqrtf(f.GetValue(0));Duplicate(f,den,8); Duplicate(m,1.f,8);PV;Div(f,m,f,8);SIGNAL(V_S);
    float inv=f.GetValue(0); Muls(v,acc,inv,D);PV;Mul(v,v,wt,D);PV;Cast(b,v,RoundMode::CAST_RINT,D);PV;Cast(v,b,RoundMode::CAST_NONE,D);PV;
    Mul(p,v,cs,32);Mul(p[32],v[32],cs,32);Mul(p[64],v[32],cs[32],32);Mul(p[96],v,cs[32],32);PV;
    Cast(b,p,RoundMode::CAST_RINT,D);PV;Cast(p,b,RoundMode::CAST_NONE,D);PV;
    Sub(v,p,p[64],32);Add(v[32],p[32],p[96],32);PV;Cast(b,v,RoundMode::CAST_RINT,64);PV;Cast(v,b,RoundMode::CAST_NONE,64);PV;
    Abs(t,v,D);PV;Max(m,t,t[64],64);PV;WholeReduceMax<float>(f,m,64,1,1,1,8,ReduceOrder::ORDER_ONLY_VALUE);PV;
    SIGNAL(V_S);float scale=f.GetValue(0)/127.f;Duplicate(f,scale,8);PV;Maxs(f,f,1.1920928955078125e-7f,8);PV;
    Cast(oh,f,RoundMode::CAST_RINT,8);SIGNAL(V_S);
    float sc=f.GetValue(0);SIGNAL(V_MTE3); DataCopyExtParams cpS{1,2,0,0,0};DataCopyPad(scales[(id/page)*(pitch/2)+(id%page)],oh,cpS);SIGNAL(MTE3_V);
    Duplicate(m,sc,D);PV;Div(v,v,m,D);PV;Cast(oi,v,RoundMode::CAST_RINT,D);PV;Cast(p,oi,RoundMode::CAST_NONE,D);PV;Cast(oh,p,RoundMode::CAST_RINT,D);PV;Cast(out,oh,RoundMode::CAST_NONE,D);SIGNAL(V_MTE3);
    DataCopy(y[(id/page)*pitch+(id%page)*D],out,D);SIGNAL(MTE3_V);SIGNAL(V_MTE2);
 }
 #if defined(__DAV_C220_VEC__)
 set_ctrl(orig);
#endif
}
