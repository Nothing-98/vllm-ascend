#ifndef S42_HOT_SLOTS
#define S42_HOT_SLOTS 4096
#endif
constexpr int S42_STATE_BYTES = (16384 + 3 * (S42_HOT_SLOTS + 16)) * 2;
#include "kernel_operator.h"
using namespace AscendC;
// One AIV per half page, two independent C8 heads. All source strides in elements.
extern "C" __global__ __aicore__ void s46_mirror(GM_ADDR keys,GM_ADDR vals,GM_ADDR scales,GM_ADDR pages,GM_ADDR pool,GM_ADDR seed,GM_ADDR state,int k0,int k1,int s0,int s1){
 KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
 TPipe pipe; TBuf<TPosition::VECCALC> buf; pipe.InitBuffer(buf, 16*4224+1024);
 auto row=buf.Get<uint8_t>();auto sc=row[16*4224].ReinterpretCast<int32_t>();
 GlobalTensor<uint8_t> k,v,dst;GlobalTensor<int32_t> s;
 k.SetGlobalBuffer((__gm__ uint8_t*)keys);v.SetGlobalBuffer((__gm__ uint8_t*)vals);
 s.SetGlobalBuffer((__gm__ int32_t*)scales);dst.SetGlobalBuffer((__gm__ uint8_t*)pool);
 if(GetBlockIdx()==0){
   GlobalTensor<uint8_t> src,dm;src.SetGlobalBuffer((__gm__ uint8_t*)seed);dm.SetGlobalBuffer((__gm__ uint8_t*)state);
   DataCopy(row,src,S42_STATE_BYTES);SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
   DataCopy(dm,row,S42_STATE_BYTES);PipeBarrier<PIPE_ALL>();
 }
 for(int i=GetBlockIdx();i<1000;i+=GetBlockNum()){
   int page=((__gm__ int32_t*)pages)[i/2];
   int64_t ko=(int64_t)page*k0+(i%2)*16384;
   int64_t so=(int64_t)page*s0+(i%2)*64;
   DataCopyParams cp{16,32,0,100};
   for(int h=0;h<2;h++){
     DataCopy(row[h*1024],k[ko+h*k1],cp);
     DataCopy(row[2048+h*1024],v[ko+h*k1],cp);
     DataCopy(sc[h*64],s[so+h*s1],64);
   }
   SetFlag<HardEvent::MTE2_S>(EVENT_ID1);WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);
   auto a=(__ubuf__ int32_t*)row.GetPhyAddr();auto z=(__ubuf__ int32_t*)sc.GetPhyAddr();
   for(int j=0;j<16;j++){
     for(int q=0;q<32;q++)a[j*1056+1024+q]=0;
     for(int h=0;h<2;h++)for(int t=0;t<4;t++)a[j*1056+1024+h*8+t]=z[h*64+j*4+t];
   }
   SetFlag<HardEvent::S_MTE3>(EVENT_ID2);WaitFlag<HardEvent::S_MTE3>(EVENT_ID2);
   DataCopy(dst[(int64_t)i*16*4224],row,16*4224);PipeBarrier<PIPE_ALL>();
 }
}
extern "C" void mirror(void* stream,uint8_t** p,int k0,int k1,int s0,int s1){
 s46_mirror<<<48,nullptr,stream>>>(p[0],p[1],p[2],p[3],p[4],p[5],p[6],k0,k1,s0,s1);
}
