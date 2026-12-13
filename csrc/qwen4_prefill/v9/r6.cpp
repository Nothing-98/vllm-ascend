#define CATLASS_ARCH 2201
#include "fla_o/chunk_fwd_o_struct.h"
#include "fla_o/gemm/kernel/gdn_fwd_o_kernel.hpp"
namespace g6 {
namespace AC=AscendC;
using B=bfloat16_t;
using Row=Catlass::layout::RowMajor;
using Col=Catlass::layout::ColumnMajor;
using O=Catlass::Gemm::Kernel::GDNFwdOKernel<B,float,float>;
using R=Arch::Resource<O::ArchTag>;
using FB=AC::GlobalTensor<B>;
using FF=AC::GlobalTensor<float>;
using LF=AC::LocalTensor<float>;
using LB=AC::LocalTensor<B>;
template<class T>
__aicore__ inline AC::GlobalTensor<T> gm(GM_ADDR ptr) {
  AC::GlobalTensor<T> t;
  t.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(ptr));
  return t;
}
template<typename La,typename Lb,int M,int N,int K>
__aicore__ inline void mm(R& r, FB a,FB b,FF c){
 using TileCopy=Catlass::Gemm::Tile::PackedTileCopyTla<O::ArchTag,B,La,B,Lb,float,Row>;
 using Block=Catlass::Gemm::Block::BlockMmadTla<O::DispatchPolicyTla,O::L1TileShapeQKTla,O::L0TileShapeQKTla,B,B,float,void,TileCopy>;
 Block block(r);
 GemmCoord dim{M,N,K};
 auto ta=tla::MakeTensor(a,tla::MakeLayout<B,La>(dim.m(),dim.k()),Arch::PositionGM{});
 auto tb=tla::MakeTensor(b,tla::MakeLayout<B,Lb>(dim.k(),dim.n()),Arch::PositionGM{});
 auto tc=tla::MakeTensor(c,tla::MakeLayout<float,Row>(dim.m(),dim.n()),Arch::PositionGM{});
 block.preSetFlags();
 block(ta,tb,tc,dim);
 block.finalWaitFlags();

}
__aicore__ inline void rowmul(LF y, LF x, LF s, LF ws) {
 AC::Brcb(ws,s,4,{1,8}); AC::PipeBarrier<PIPE_V>();
 AC::Mul(y,x,ws,64,32,{1,1,0,16,16,1});
 AC::Mul(y[64],x[64],ws,64,32,{1,1,0,16,16,1});
 AC::PipeBarrier<PIPE_V>();
}
#define ALL AC::PipeBarrier<PIPE_ALL>()
#define VB AC::PipeBarrier<PIPE_V>()
#define LF_AT(n) r.ubBuf.GetBufferByByte<float>((n)*1024)
#define LB_AT(n) r.ubBuf.GetBufferByByte<B>((n)*1024)
__aicore__ inline void norm(R& r, LF x, LB z, LB wt,float eps){
 auto tmp=LF_AT(32),y=LF_AT(48),sum=LF_AT(64),aux=LF_AT(68),scale=LF_AT(72), br=LF_AT(76);
 auto w=LF_AT(80);
 AC::Cast(w,wt,AC::RoundMode::CAST_NONE,128);
 AC::Mul(tmp,x,x,4096); VB;
 AC::Add(y,tmp,tmp[64],64,32,{1,1,1,8,16,16}); VB;
 AC::WholeReduceSum(sum,y,64,32,1,1,8); VB;
 AC::Duplicate(aux,128.f,32); VB;
 AC::Div(sum,sum,aux,32); VB;
 AC::Adds(sum,sum,eps,32); VB;
 AC::Sqrt(sum,sum,32); AC::Duplicate(aux,1.f,32); VB;
 AC::Div(scale,aux,sum,32); VB;
 rowmul(y,x,scale,br);
 AC::Mul(x,y,w,64,32,{1,1,1,16,16,0});
 AC::Mul(x[64],y[64],w[64],64,32,{1,1,1,16,16,0});
 AC::Cast(tmp,z,AC::RoundMode::CAST_NONE,4096); VB;
 AC::Muls(y,tmp,-1.f,4096); VB;
 AC::Exp(y,y,4096); VB;
 AC::Adds(y,y,1.f,4096); VB;
 AC::Div(x,x,y,4096); VB;
}
}
using namespace g6;
extern "C" __global__ __aicore__ void r6_fla(GM_ADDR q,GM_ADDR k,GM_ADDR w,GM_ADDR u,GM_ADDR g,GM_ADDR state,
 GM_ADDR cu,GM_ADDR z,GM_ADDR weight,GM_ADDR fs,GM_ADDR out,GM_ADDR ws,uint32_t n,uint32_t batch,uint32_t stride,float scale,float eps){
 KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
 R r;
 uint32_t core=AC::GetBlockIdx(), sub=0;
 if ASCEND_IS_AIV {core >>=1;sub=AC::GetSubBlockIdx();}
 auto Q=gm<B>(q),K=gm<B>(k),W=gm<B>(w),U=gm<B>(u),S=gm<B>(state),F=gm<B>(fs),Z=gm<B>(z),Y=gm<B>(out);
 auto G=gm<float>(g);
 auto lens=gm<int64_t>(cu);

 if ASCEND_IS_AIV {
   auto mask=LF_AT(146);
   AC::Duplicate(mask,0.f,2048);VB;
   for(uint32_t i=0;i<32;i++) AC::Duplicate(mask[i*64],1.f,sub*32+i+1);
   if(stride)AC::DataCopy(LB_AT(156),gm<B>(weight),128);
   ALL;
 }
 for(uint32_t pair=core;pair<batch*32;pair+=48){
  uint32_t length0=lens.GetValue(pair/32+1)-lens.GetValue(pair/32);
  uint32_t length1=pair+24<batch*32 ? lens.GetValue((pair+24)/32+1)-lens.GetValue((pair+24)/32):0;
  uint32_t length=length0>length1?length0:length1;
  for(uint32_t j=0;j<length;j+=64){
   for(uint32_t phase=0;phase<2;++phase){
   for(uint32_t lane=0;lane<2;++lane){
    if(j>=(lane==0?length0:length1))continue;
    uint32_t task=pair+24*lane;
    uint32_t hidx=task%32,b=task/32,st=lens.GetValue(b),end=lens.GetValue(b+1),i=st+j;
    Arch::CrossCoreFlag ready(lane*5),qa(lane*5+1),vm(lane*5+2),upd(lane*5+3),done(lane*5+4);
 auto wb=ws+(core+lane*24)*262144;
 auto h=gm<B>(wb),vn=gm<B>(wb+32768),vd=gm<B>(wb+49152),am=gm<B>(wb+112*1024);
 auto wh=gm<float>(wb+65536),qk=gm<float>(wb+96*1024),qh=gm<float>(wb+120*1024),pv=gm<float>(wb+152*1024),dh=gm<float>(wb+184*1024);

    if ASCEND_IS_AIV {
     if(j==0&&phase==0){
      AC::DataCopy(LB_AT(160+lane*16),S[task*16384+sub*8192],8192);ALL;
      AC::DataCopy(h[sub*8192],LB_AT(160+lane*16),8192);
      Arch::CrossCoreSetFlag<0x2,PIPE_MTE3>(ready);
     }
    }
   uint32_t off=(hidx*n+i)*128,qo=((hidx/2)*n+i)*128;
   if ASCEND_IS_AIC {
     if(phase==0){
     mm<Row,Col,64,64,128>(r,Q[qo],K[qo],qk);
     Arch::CrossCoreWaitFlag(ready);
     mm<Row,Col,64,128,128>(r,W[off],h,wh);
     Arch::CrossCoreSetFlag<0x2,PIPE_FIX>(qa);
     mm<Row,Col,64,128,128>(r,Q[qo],h,qh);
     }else{
     Arch::CrossCoreWaitFlag(vm);
     mm<Col,Row,128,128,64>(r,vd,K[qo],dh);
     Arch::CrossCoreSetFlag<0x2,PIPE_FIX>(upd);
     mm<Row,Row,64,128,64>(r,am,vn,pv);
     Arch::CrossCoreSetFlag<0x2,PIPE_FIX>(done);
     }
   }
   if ASCEND_IS_AIV {
    auto gate=LF_AT(128+lane*4), gl=LF_AT(129+lane*4),fac=LF_AT(130+lane*4),br=LF_AT(140);
    auto xx=LF_AT(0),yy=LF_AT(32),aa=LF_AT(64),bb=LF_AT(80);
    auto ub=LB_AT(96),u1=LB_AT(104),u2=LB_AT(112),u3=LB_AT(120);
    uint32_t vo=sub*4096,ao=sub*2048;
    if(phase==0){
    AC::DataCopy(gate,G[hidx*n+i],64);
    AC::DataCopy(ub,U[off+vo],4096);ALL;
    float last=gate.GetValue(63);
    AC::Duplicate(gl,last,32); VB;
    AC::Sub(fac,gl,gate[sub*32],32); AC::Cast(xx,ub,AC::RoundMode::CAST_NONE,4096); VB;
    AC::Exp(fac,fac,32); AC::Exp(gl,gl,32); VB;
    AC::Brcb(br,gate[sub*32],4,{1,8});VB;
    AC::Duplicate(aa,0.f,2048); VB;
    AC::Add(aa,aa,br,64,32,{1,1,0,8,8,1});VB;
    AC::Sub(aa,aa,gate,64,32,{1,1,1,8,8,0});VB;
    AC::Mins(aa,aa,0.f,2048); VB;
    AC::Exp(aa,aa,2048); VB;
    AC::Mul(aa,aa,LF_AT(146),2048);
    Arch::CrossCoreWaitFlag(qa);
    AC::DataCopy(yy,wh[vo],4096); AC::DataCopy(bb,qk[ao],2048);ALL;
    AC::Sub(xx,xx,yy,4096); AC::Mul(aa,aa,bb,2048); VB;
    AC::Cast(u1,xx,AC::RoundMode::CAST_RINT,4096);
    AC::Cast(u3,aa,AC::RoundMode::CAST_RINT,2048); VB;
    rowmul(yy,xx,fac,br);
    AC::Cast(u2,yy,AC::RoundMode::CAST_RINT,4096);ALL;
    AC::DataCopy(vn[vo],u1,4096);AC::DataCopy(am[ao],u3,2048);AC::DataCopy(vd[vo],u2,4096);
    Arch::CrossCoreSetFlag<0x2,PIPE_MTE3>(vm);
    ALL;
    }else{
    auto hs=LB_AT(160+lane*16);
    AC::Cast(xx,hs,AC::RoundMode::CAST_NONE,8192); ALL;
    AC::Muls(xx,xx,gl.GetValue(0),8192);
    AC::Exp(fac,gate[sub*32],32);
    if(stride) AC::DataCopy(ub,Z[(i+32*sub)*stride+hidx*128],AC::DataCopyParams{32,8,(uint16_t)((stride-128)/16),0});
    Arch::CrossCoreWaitFlag(upd);
    AC::DataCopy(yy,dh[sub*8192],8192);AC::DataCopy(aa,qh[vo],4096);ALL;
    AC::Add(xx,xx,yy,8192);VB;
    AC::Cast(hs,xx,AC::RoundMode::CAST_RINT,8192);ALL;
    if(i+64<end){
      AC::DataCopy(h[sub*8192],hs,8192);
    }else AC::DataCopy(F[task*16384+sub*8192],hs,8192);
    if(i+64<end)Arch::CrossCoreSetFlag<0x2,PIPE_MTE3>(ready);
    Arch::CrossCoreWaitFlag(done);
    AC::DataCopy(yy,pv[vo],4096);
    rowmul(xx,aa,fac,br); ALL;
    AC::Add(xx,yy,xx,4096);VB;
    AC::Muls(xx,xx,scale,4096);VB;
    AC::Cast(u1,xx,AC::RoundMode::CAST_RINT,4096);VB;
    if(stride){
      AC::Cast(xx,u1,AC::RoundMode::CAST_NONE,4096);VB;
      norm(r,xx,ub,LB_AT(156),eps);
      AC::Cast(u1,xx,AC::RoundMode::CAST_RINT,4096);
    }
    ALL;
    AC::DataCopy(Y[((i+32*sub)*32+hidx)*128],u1,AC::DataCopyParams{32,8,0,248});
    ALL;
    }
   }
   }
   }
  }
 }
}
