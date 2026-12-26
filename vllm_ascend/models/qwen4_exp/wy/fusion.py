"""Single-row kernel, with the framework's rounding and masking rules."""
import torch
from vllm.triton_utils import triton, tl
from vllm_ascend.ops.triton.qwen4_exp.qsa import _compress_qsa_groups_kernel
from vllm_ascend.ops.triton.qwen4_exp.qsa_rmsnorm_mrope import _qsa_rmsnorm_mrope_kernel
from vllm_ascend.ops.triton.qwen4_exp.store_qsa_c8_kv_rows import _store_c8_kv_rows
from vllm_ascend.models.qwen4_exp.c8_formats import qsa_int8_c8_indexer_cache_views
from vllm_ascend.ops.triton.qwen4_exp.qsa_layout import resolve_qsa_kv_layout

@triton.jit
def _iq_kv_group(iq,w,trig,iqout,pos,k,v,slots,kc,vc,ks,vs,
                 raw,xyz,ring,rp,table,owner,starts,logical,compressed,kw,code,scale,
                 N, nr, nb, cap, ps0,ps1, xr,xa,kr,kh,vr,vh,
                 kc0,kc1,kc2,vc0,vc1,vc2,ks0,ks1,ks2,rr,rt,pr,pt,ts,
                 page:tl.constexpr, multi:tl.constexpr, trigrows:tl.constexpr,
                 cs0:tl.constexpr,ss0:tl.constexpr,rowsper:tl.constexpr,nslots:tl.constexpr):
    _qsa_rmsnorm_mrope_kernel(iq,w,trig,iqout,640,128,1,0,64,512,128,4,128,1e-6,11,10,64,multi,128,4,
                               pos,ps0,ps1,trigrows,True)
    _store_c8_kv_rows(k,v,slots,kc,vc,ks,vs,1,kr,kh,1,vr,vh,1,kc0,kc1,kc2,vc0,vc1,vc2,ks0,ks1,ks2,
                      N,cap,page,2,256,256,True,127.0,-128.0,1.1920928955078125e-7)
    if tl.program_id(0) < N // 4:
        _compress_qsa_groups_kernel(raw,xyz,ring,rp,table,owner,starts,logical,compressed,owner,raw,xyz,
            640,1,xr,xa,rr,rt,1,pr,pt,1,ts,1,640,1,xr,xa,N,N,nb,nr,
            8,4,128,128,True,False,kw,trig,code,scale,trigrows,64,cs0,128,1,ss0,1,rowsper,nslots,
            1e-6,True,True,127.0,1.1920928955078125e-7,64,11,10,True)

def run(a,index,positions,key,value,main,side,meta):
    from vllm_ascend.models.qwen4_exp.qsa import qsa_indexer,qsa_store_key_position_rows_fused
    idx=a.indexer
    n=main.num_actual_tokens
    ring=idx.raw_key_cache.key_cache
    rp=idx.raw_key_cache.rope_position_cache
    buf=idx.compressed_key_cache.kv_cache
    slots=main.slot_mapping.reshape(-1)
    if (n%4 or len(side.query_start_loc)!=2 or not n or n!=len(index) or index.shape!=(n,640) or not index.is_contiguous()
            or rp is None or rp.stride(-1)!=1 or ring.stride(-1)!=1 or ring.size(1)!=8
            or not isinstance(buf,torch.Tensor) or buf.dtype!=torch.int8 or buf.size(1) not in (32,128)
            or not slots.is_contiguous() or len(slots)!=n or not meta.slot_mapping.is_contiguous()
            or key.stride(-1)!=1 or value.stride(-1)!=1 or len(a.kv_cache)!=3
            or not side.token_to_req.is_contiguous() or not side.query_start_loc.is_contiguous()
            or not side.logical_positions.is_contiguous() or not a.fa_v.scale.is_contiguous()):
        return None
    kc,vc,ks=a.kv_cache
    if ks.ndim==4:ks=ks.squeeze(-1)
    if resolve_qsa_kv_layout(kc)[1]=="PA_BNBD":
        kc,vc=kc.transpose(1,2),vc.transpose(1,2)
    ks=ks.transpose(1,2)
    if kc.shape[2:]!=(2,256) or ks.shape!=kc.shape[:3] or kc.stride(-1)!=1 or vc.stride(-1)!=1:
        return None
    code,sc=qsa_int8_c8_indexer_cache_views(buf)
    cache=idx.rotary_emb._match_cos_sin_cache_dtype(index)
    if cache.shape[1]!=64 or not cache.is_contiguous():return None
    xyz=qsa_indexer.canonical_qsa_rope_positions(positions).to(device=ring.device)
    raw=index[:,512:].view(n,1,128)
    out=index.new_empty((n,4,128))
    _iq_kv_group[(n,1)](index,idx.q_layernorm.weight,cache,out,positions,key,value,slots,kc,vc,ks,a.fa_v.scale,
        raw,xyz,ring,rp,side.block_table,side.token_to_req,side.query_start_loc,side.logical_positions,
        meta.slot_mapping,idx.k_layernorm.weight,code,sc,n,len(side.query_start_loc)-1,len(ring),len(kc)*kc.size(1),
        positions.stride(0) if positions.ndim==2 else 0,positions.stride(-1),xyz.stride(0),xyz.stride(2),
        *key.stride()[:2],*value.stride()[:2],*kc.stride()[:3],*vc.stride()[:3],*ks.stride(),
        *ring.stride()[:2],*rp.stride()[:2],side.block_table.stride(0),kc.size(1),positions.ndim==2,
        len(cache),code.stride(0),sc.stride(0),buf.size(1),len(buf)*buf.size(1),num_warps=1,num_stages=1)
    qsa_store_key_position_rows_fused(ring,rp,side.slot_mapping,raw,xyz)
    return out
