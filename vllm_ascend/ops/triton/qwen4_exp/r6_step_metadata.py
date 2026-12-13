"""PP prefill only. Use actual circular/raw/ratio-4 semantics from qsa_indexer.py."""
import os
import torch
from vllm.triton_utils import triton, tl

@triton.jit
def _r6_meta(Q,S,Table,Main,R,P,V,Slot,W,N,NW,Stride,Cols,
             B:tl.constexpr, Ratio:tl.constexpr, Page:tl.constexpr,
             Ring:tl.constexpr, HasW:tl.constexpr, BLOCK:tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    valid=i<N
    req=tl.full((BLOCK,),0,tl.int32)
    pos=tl.full((BLOCK,),-1,tl.int32)
    end=tl.full((BLOCK,),0,tl.int32)
    vis=tl.full((BLOCK,),0,tl.int32)
    wr=tl.full((BLOCK,),-1,tl.int32)
    wi=tl.full((BLOCK,),-1,tl.int32)
    off=0
    for r in tl.static_range(B):
        l=tl.load(Q+r).to(tl.int32)
        h=tl.load(Q+r+1).to(tl.int32)
        s=tl.load(S+r).to(tl.int32)
        sel=(i>=l)&(i<h)
        req=tl.where(sel,r,req)
        end=tl.where(sel,h,end)
        pos=tl.where(sel,s-h+i,pos)
        vis=tl.where(sel,tl.minimum((s-h+i+1)//Ratio,s//Ratio),vis)
        if HasW:
            cnt=tl.where(h>l,tl.maximum(1,s//Ratio-(s-h+l)//Ratio),0)
            pick=(i>=off)&(i<off+cnt)
            wr=tl.where(pick,r,wr)
            wi=tl.where(pick,i-off,wi)
            off=off+cnt
    tl.store(R+i,req,valid)
    tl.store(P+i,pos,valid)
    tl.store(V+i,tl.maximum(vis,0),valid)
    if Ring>0:
        blk=tl.load(Table+req*Stride,valid,0).to(tl.int32)
        slot=tl.where((pos>=0)&(blk>0)&(i+Ring>=end),blk*Ring+pos%Ring,-1)
        tl.store(Slot+i,slot,valid)
    elif Ratio>1:
        cp=pos//Ratio
        col=cp//Page
        ok=valid&(pos>=0)&((pos+1)%Ratio==0)&(col<Cols)
        blk=tl.load(Table+req*Stride+col,ok,-1).to(tl.int32)
        raw=tl.load(Main+i,valid,-1)
        slot=tl.where(ok&(blk>=0)&(raw>=0),blk*Page+cp%Page,-1)
        tl.store(Slot+i,slot,valid)
    if HasW:
        tl.store(W+2*i,wr,i<NW)
        tl.store(W+2*i+1,wi,i<NW)

def build(c,rb,pb,vb,sb,*,storage_block_size,compress_ratio,circular_buffer_size=0,
          k_work_metadata_buffer=None,request_capacity=None):
    from vllm.models.qwen4_exp.common.qsa_indexer import _build_qsa_metadata_torch as ref
    def slow():
        return ref(c,rb,pb,vb,sb,storage_block_size=storage_block_size,compress_ratio=compress_ratio,
            circular_buffer_size=circular_buffer_size,k_work_metadata_buffer=k_work_metadata_buffer,request_capacity=request_capacity)
    n=c.num_actual_tokens
    q=c.query_start_loc
    b=q.numel()-1
    t=c.block_table_tensor
    w=k_work_metadata_buffer
    if not (128<=n<=8192 and 1<=b<=4 and n==int(c.query_start_loc_cpu[-1]) and
            c.seq_lens.numel()==b and t.ndim==2 and t.shape[0]>=b and t.shape[1]>0 and t.stride(1)==1
            and compress_ratio in (1,4) and all(x.is_contiguous() for x in (q,c.seq_lens,c.slot_mapping,rb,pb,vb,sb))
            and (w is None or (w.is_contiguous() and w.shape[1]==2 and w.shape[0]<=n))):
        return slow()
    _r6_meta[(triton.cdiv(n,256),)](q,c.seq_lens,t,c.slot_mapping,rb,pb,vb,sb,
        w if w is not None else rb,n,0 if w is None else w.shape[0],t.stride(0),t.shape[1],
        b,compress_ratio,storage_block_size,circular_buffer_size,w is not None,256)
    out=(rb[:n],pb[:n],vb[:n],(sb if circular_buffer_size or compress_ratio>1 else c.slot_mapping)[:n])
    if os.getenv('R6_CHECK_META')=='1':
        wk=torch.empty_like(w) if w is not None else None
        refout=ref(c,*[torch.empty_like(x) for x in (rb,pb,vb,sb)],storage_block_size=storage_block_size,
            compress_ratio=compress_ratio,circular_buffer_size=circular_buffer_size,k_work_metadata_buffer=wk,request_capacity=request_capacity)
        assert all(torch.equal(x,y) for x,y in zip(out,refout)) and (w is None or torch.equal(w,wk)),(n,b,compress_ratio)
    key=(b,compress_ratio,circular_buffer_size,storage_block_size)
    if key not in seen:
        seen.add(key)
        print("R6_META_ACTIVE",key,n,flush=True)
    return out
seen=set()
