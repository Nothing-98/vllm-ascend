#ifndef S42_HOT_SLOTS
#define S42_HOT_SLOTS 4096
#endif
#include "kernel_operator.h"
using namespace AscendC;
// Each request owns D logical spill blocks and H evictable slots. Entries
// 0..R-1 are permanent. Sentinel H links the oldest and newest slots.
constexpr int D=16384,H=S42_HOT_SLOTS,T=2048,L=H+16,S=D+3*L;
extern "C" __global__ __aicore__ void s38_resolve(GM_ADDR keys,GM_ADDR state,GM_ADDR ids,GM_ADDR plan,GM_ADDR counts,GM_ADDR slot_rows,GM_ADDR bt,GM_ADDR req,GM_ADDR pos,GM_ADDR lengths,int b,int g,int r,int d,int capacity,int stride,int nr){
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
  // Host validates unique active slot ownership. Padding must not reuse a hot plan.
  auto rid=reinterpret_cast<__gm__ int32_t*>(req)[i*g];
  int owner=-1;
  if((unsigned)rid<(unsigned)nr && reinterpret_cast<__gm__ int32_t*>(pos)[i*g]>=0 && reinterpret_cast<__gm__ int32_t*>(lengths)[rid]>0){
    int first=reinterpret_cast<__gm__ int32_t*>(bt)[rid*stride];
    if((unsigned)first<65536u)owner=reinterpret_cast<__gm__ int32_t*>(slot_rows)[first];
  }
  if((unsigned)owner>=(unsigned)capacity){
    Duplicate(out,(int32_t)-1,n);
    Duplicate(k[6*T],(int32_t)0,8);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID2);WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
    DataCopy(dst[i*n],out,n);
    DataCopy(ct[i*8],k[6*T],8);
    continue;
  }
  DataCopy(a,st[owner*S],S);DataCopyExtParams cp{1,2048,0,0,0};
  DataCopyPadExtParams<int32_t> pd{false,0,0,0};
  for(int row=0;row<g;row++)DataCopyPad(k[row*512],src[(i*g+row)*515],cp,pd);
  SetFlag<HardEvent::MTE2_S>(EVENT_ID0);WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
  auto map=(__ubuf__ int16_t*)a.GetPhyAddr();auto rev=map+D,prev=rev+L,next=prev+L;
  int nc=0,np=0,nm=0;
  // Resolve permanent resident indices in vector lanes; only exceptions touch LRU.
  auto fp=k[7*T].ReinterpretCast<float>();
  auto mask=k[8*T].ReinterpretCast<uint8_t>();
  auto neg=mask[256];
  SetFlag<HardEvent::MTE2_V>(EVENT_ID2);WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
  Adds(out,k,(int32_t)(owner*(r+H)),n);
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
   if(v)out.SetValue(j,owner*(r+H)+r+v-1);
   else pending.SetValue(np++,j);
  }
  }
  for(int j=0;j<nc;j++){
   int id=order.GetValue(j),z=-2-map[id];
   if(z<0){
    z=next[H];int hi=next[z];next[H]=hi;prev[hi]=H;
    if(rev[z]>=0)map[rev[z]]=0;
    rev[z]=id;
    pairs.SetValue(nm*2,owner*d+id);pairs.SetValue(nm*2+1,owner*H+z);nm++;
   }
   map[id]=z+1;
   int tail=prev[H];prev[z]=tail;next[z]=H;next[tail]=z;prev[H]=z;
  }
  for(int j=0;j<np;j++){
   int y=pending.GetValue(j);out.SetValue(y,owner*(r+H)+r+map[k.GetValue(y)-r]-1);
  }
  auto cnt=k[6*T];cnt.SetValue(0,nm);cnt.SetValue(1,nc);cnt.SetValue(2,1);
  SetFlag<HardEvent::S_MTE3>(EVENT_ID1);WaitFlag<HardEvent::S_MTE3>(EVENT_ID1);
  SetFlag<HardEvent::V_MTE3>(EVENT_ID2);WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
  DataCopy(st[owner*S],a,S);DataCopy(dst[i*n],out,n);DataCopy(ct[i*8],cnt,8);
  if(nm)DataCopy(miss[i*2*T],pairs,(nm*2+7)&~7);
  SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
  SetFlag<HardEvent::MTE3_V>(EVENT_ID0);WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
  SetFlag<HardEvent::MTE3_S>(EVENT_ID0);WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
 }
}
// Host stores each block HND (2 x 1024 B for each of K and V) with two padded 16 B scales.
// HND output = separate K,V [page,2,128,256] and FP32 scale [page,2,128].
extern "C" __global__ __aicore__ void s38_gather(GM_ADDR pool,GM_ADDR hot,GM_ADDR plan,GM_ADDR counts,int b,int stride,int banks,int parts,int nz,int capacity){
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
    int page=z>>5, offset=(z&31)*1024,plane=capacity*H*2048;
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
extern "C" void resolve(void* s,void** x,int b,int g,int r,int d,int capacity,int stride,int nr){
 s38_resolve<<<b,nullptr,s>>>(P(0),P(1),P(2),P(3),P(4),P(7),P(8),P(9),P(10),P(11),b,g,r,d,capacity,stride,nr);
}
extern "C" void gather(void* s,void** x,int b,int stride,int banks,int parts,int nz,int capacity){
 s38_gather<<<24,nullptr,s>>>(P(5),P(6),P(3),P(4),b,stride,banks,parts,nz,capacity);
}

extern "C" __global__ __aicore__ void s44_tail(GM_ADDR physical,GM_ADDR side,GM_ADDR table,GM_ADDR lengths,GM_ADDR slots,GM_ADDR page_out,int rows,int width,int stride,int pages){
 KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
 TPipe pipe; TBuf<TPosition::VECCALC> arena;pipe.InitBuffer(arena,16384);
 auto buf=arena.Get<uint8_t>();auto line=buf[8448].ReinterpretCast<int32_t>();
 GlobalTensor<uint8_t> src,dst;GlobalTensor<int32_t> pt;
 src.SetGlobalBuffer(physical);dst.SetGlobalBuffer(side);pt.SetGlobalBuffer((__gm__ int32_t*)page_out);
 auto idx=(__gm__ int32_t*)table;auto len=(__gm__ int32_t*)lengths;auto map=(__gm__ int32_t*)slots;
 for(int i=GetBlockIdx();i<rows;i+=GetBlockNum()){
   int sink=idx[i*stride];
   int slot=(unsigned)sink<65536u ? map[sink]:0;
   if((unsigned)slot>64u)slot=0;
   int base=slot*1088;
   int end=len[i]>0?(len[i]-1)/128:0;
   if(end>=width)end=width-1;
   int left=end>0?end-1:end;
   if(slot>0 && len[i]>0){
     for(int j=left;j<=end;j++){
       int p=idx[i*stride+j];
       if((unsigned)p<(unsigned)pages) DataCopy(buf[(j-left)*4224],src[(int64_t)p*4224],4224);
     }
     SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
     for(int j=left;j<=end;j++){
       int p=idx[i*stride+j];
       if((unsigned)p<(unsigned)pages) DataCopy(dst[(int64_t)(base+j)*4224],buf[(j-left)*4224],4224);
     }
   }
   ArithProgression<int32_t>(line,base,1,1088);
   SetFlag<HardEvent::V_MTE3>(EVENT_ID1);WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
   DataCopyExtParams cp{1,(uint32_t)(width*4),0,0,0};
   DataCopyPad(pt[i*width],line,cp);
   PipeBarrier<PIPE_ALL>();
 }
}
extern "C" void tail(void* s,void** x,int rows,int width,int stride,int pages){
 s44_tail<<<rows>48?48:rows,nullptr,s>>>(P(0),P(1),P(2),P(3),P(4),P(5),rows,width,stride,pages);
}
