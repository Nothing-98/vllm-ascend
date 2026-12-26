#include "kernel_operator.h"
using namespace AscendC;
// Each request owns D logical spill blocks and H evictable slots. Entries
// 0..R-1 are permanent. Sentinel H links the oldest and newest slots.
constexpr int D=16384,H=2048,T=2048,L=H+16,S=D+3*L;
extern "C" __global__ __aicore__ void s38_resolve(GM_ADDR keys,GM_ADDR state,GM_ADDR ids,GM_ADDR plan,GM_ADDR counts,int b,int g,int r,int d){
 KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
 TPipe pipe; TBuf<TPosition::VECCALC> arena; pipe.InitBuffer(arena,128*1024);
 auto a=arena.Get<int16_t>();auto k=a[S].ReinterpretCast<int32_t>();
 auto out=k[T],pairs=k[2*T],order=k[4*T],pending=k[5*T];
 GlobalTensor<int32_t> src,dst,miss,ct;GlobalTensor<int16_t> st;
 src.SetGlobalBuffer((__gm__ int32_t*)keys);dst.SetGlobalBuffer((__gm__ int32_t*)ids);
 miss.SetGlobalBuffer((__gm__ int32_t*)plan);ct.SetGlobalBuffer((__gm__ int32_t*)counts);
 st.SetGlobalBuffer((__gm__ int16_t*)state);
 for(int i=GetBlockIdx();i<b;i+=GetBlockNum()){
  const int n=g*512;
  DataCopy(a,st[i*S],S);DataCopy(k,src[i*n],n);
  SetFlag<HardEvent::MTE2_S>(EVENT_ID0);WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
  auto map=(__ubuf__ int16_t*)a.GetPhyAddr();auto rev=map+D,prev=rev+L,next=prev+L;
  int nc=0,np=0,nm=0;
  // Resolve permanent resident indices in vector lanes; only exceptions touch LRU.
  auto fp=k[7*T].ReinterpretCast<float>();
  auto mask=k[8*T].ReinterpretCast<uint8_t>();
  auto neg=mask[256];
  SetFlag<HardEvent::MTE2_V>(EVENT_ID2);WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
  Adds(out,k,(int32_t)(i*(r+H)),n);
  Cast(fp,k,RoundMode::CAST_NONE,n);PipeBarrier<PIPE_V>();
  CompareScalar(mask,fp,(float)r,CMPMODE::GE,n);
  CompareScalar(neg,fp,0.0f,CMPMODE::LT,n);PipeBarrier<PIPE_V>();
  auto m=mask.ReinterpretCast<uint16_t>();
  Or(m,m,neg.ReinterpretCast<uint16_t>(),n/16);
  SetFlag<HardEvent::V_S>(EVENT_ID2);WaitFlag<HardEvent::V_S>(EVENT_ID2);
  for(int word=0;word<n/32;word++){
   uint32_t bits=mask.ReinterpretCast<uint32_t>().GetValue(word);
   while(bits){
   int j=32*word+__builtin_ctz(bits);bits&=bits-1;
   int x=k.GetValue(j);

   if((unsigned)(x-r)>=(unsigned)d){out.SetValue(j,-1);continue;}
   int id=x-r,v=map[id];
   if(v>=0){
    // Detach all hits before selecting any victim. Negation folds duplicates.
    if(v){ int z=v-1,lo=prev[z],hi=next[z];next[lo]=hi;prev[hi]=lo; }
    map[id]=-1-v;order.SetValue(nc++,id);
   }else v=-1-v;
   if(v)out.SetValue(j,i*(r+H)+r+v-1);
   else pending.SetValue(np++,j);
  }
  }
  for(int j=0;j<nc;j++){
   int id=order.GetValue(j),z=-2-map[id];
   if(z<0){
    z=next[H];int hi=next[z];next[H]=hi;prev[hi]=H;
    if(rev[z]>=0)map[rev[z]]=0;
    rev[z]=id;
    pairs.SetValue(nm*2,i*d+id);pairs.SetValue(nm*2+1,i*H+z);nm++;
   }
   map[id]=z+1;
   int tail=prev[H];prev[z]=tail;next[z]=H;next[tail]=z;prev[H]=z;
  }
  for(int j=0;j<np;j++){
   int y=pending.GetValue(j);out.SetValue(y,i*(r+H)+r+map[k.GetValue(y)-r]-1);
  }
  auto cnt=k[6*T];cnt.SetValue(0,nm);
  SetFlag<HardEvent::S_MTE3>(EVENT_ID1);WaitFlag<HardEvent::S_MTE3>(EVENT_ID1);
  SetFlag<HardEvent::V_MTE3>(EVENT_ID2);WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
  DataCopy(st[i*S],a,S);DataCopy(dst[i*n],out,n);DataCopy(ct[i*8],cnt,8);
  if(nm)DataCopy(miss[i*2*T],pairs,(nm*2+7)&~7);
  SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
  SetFlag<HardEvent::MTE3_V>(EVENT_ID0);WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
  SetFlag<HardEvent::MTE3_S>(EVENT_ID0);WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
 }
}
// Host stores each block HND (2 x 1024 B for each of K and V) with two padded 16 B scales.
// HND output = separate K,V [page,2,128,256] and FP32 scale [page,2,128].
extern "C" __global__ __aicore__ void s38_gather(GM_ADDR pool,GM_ADDR hot,GM_ADDR plan,GM_ADDR counts,int b,int stride,int banks,int parts,int nz){
 KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
 TPipe pipe;TBuf<TPosition::VECCALC> arena;pipe.InitBuffer(arena,128*1024);
 auto mem=arena.Get<uint8_t>();auto list=mem[96*1024].ReinterpretCast<int32_t>();
 GlobalTensor<uint8_t> host,cache;GlobalTensor<int32_t> miss,ct;
 host.SetGlobalBuffer(pool);cache.SetGlobalBuffer(hot);miss.SetGlobalBuffer((__gm__ int32_t*)plan);ct.SetGlobalBuffer((__gm__ int32_t*)counts);
 int round=0;
 for(int task=GetBlockIdx();task<b*parts;task+=GetBlockNum()){
  int i=task/parts,lane=task%parts, n=ct.GetValue(i*8);
  if(n<=lane||n>T)continue;
  DataCopy(list,miss[i*2*T],(2*n+7)&~7);
  SetFlag<HardEvent::MTE2_S>(EVENT_ID1);WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);
  for(int j=lane;j<n;j+=parts){
   int src=list.GetValue(2*j),z=list.GetValue(2*j+1),bank=round%banks;
   auto x=mem[bank*4224];
   if(round>=banks)WaitFlag<HardEvent::MTE3_MTE2>(bank);
   DataCopy(x,host[(uint64_t)src*stride],(uint32_t)(nz?4160:4128));
   SetFlag<HardEvent::MTE2_MTE3>(bank);WaitFlag<HardEvent::MTE2_MTE3>(bank);
   if(nz){
    int page=z>>5, offset=(z&31)*1024,plane=b*H*2048;
    DataCopyParams cp{2,32,0,992};
    DataCopy(cache[page*65536+offset],x,cp);
    DataCopy(cache[plane+page*65536+offset],x[2048],cp);
    DataCopyExtParams sp{2,16,0,496,0};
    DataCopyPad(cache[2*plane+page*1024+(z&31)*16],x[4096],sp);
   }else DataCopy(cache[z*4128],x,4128);
   SetFlag<HardEvent::MTE3_MTE2>(bank);round++;
  }
  PipeBarrier<PIPE_ALL>();
 }
 for(int i=0;i<banks&&i<round;i++)WaitFlag<HardEvent::MTE3_MTE2>(i);
}
#define P(i) reinterpret_cast<uint8_t*>(x[i])
extern "C" void resolve(void* s,void** x,int b,int g,int r,int d){
 s38_resolve<<<b,nullptr,s>>>(P(0),P(1),P(2),P(3),P(4),b,g,r,d);
}
extern "C" void gather(void* s,void** x,int b,int stride,int banks,int parts,int nz){
 s38_gather<<<48,nullptr,s>>>(P(5),P(6),P(3),P(4),b,stride,banks,parts,nz);
}
