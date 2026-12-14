# SPDX-License-Identifier: Apache-2.0
"""A3 Qwen4 GDN prefill for physical VK histories. Eager execution only."""
import ctypes as ct
import torch
from functools import lru_cache

@lru_cache(maxsize=64)
def _metadata(device,stream,cu,ids):
    return (torch.tensor(cu,device=device,dtype=torch.int64), torch.tensor(ids,device=device,dtype=torch.int64))

@lru_cache(None)
def _mixloader(path):
    print("R5_MIX_ACTIVE",path,flush=True)
    launch=ct.CDLL(path).aclrtlaunch_r4_fla_ho
    launch.argtypes=[ct.c_uint32]+[ct.c_void_p]*14+[ct.c_uint32,ct.c_uint32,ct.c_float]
    launch.restype=ct.c_int
    return launch

def _resident(path,k,w,u,g,state,cu,ids,q,scale):
    n = k.size(2)
    assert k.shape == (1,16,n,128) and w.shape == u.shape == (1,32,n,128)
    assert g.shape == (1,32,n) and g.dtype == torch.float32 and g.is_contiguous()
    assert state.shape == (len(cu)-1,32,128,128)
    assert k.device.type == 'npu' and g.device == k.device
    assert all(x.device == k.device and x.is_contiguous() and x.dtype==torch.bfloat16 for x in (k,w,u,state))
    assert cu[0]==0 and cu[-1]==n and all(y>x for x,y in zip(cu,cu[1:]))
    assert ids == tuple(j for a,(x,y) in enumerate(zip(cu,cu[1:])) for i in range((y-x+63)//64) for j in (a,i))
    stream=torch.npu.current_stream(k.device).npu_stream
    seq,index=_metadata(k.device,stream,cu,ids)
    h=k.new_empty((1,len(ids)//2,32,128,128))
    nv=torch.empty_like(u)
    fs=torch.empty_like(state)
    ws=k.new_empty((8<<20,),dtype=torch.uint8)
    assert q.shape==k.shape and q.dtype==k.dtype and q.device==k.device and q.is_contiguous()
    out=q.new_empty((1,n,32,128))
    code=_mixloader(path)(24,stream,*(x.data_ptr() for x in (q,k,w,u,g,state,seq,index,h,nv,fs,out,ws)),n,len(cu)-1,float(scale))
    if code:raise RuntimeError(f'GDN HO launch failed {code}')
    return out,fs

def split(q,k,v,g,beta,state,cu,ids,scale,path):
    from fla_npu.ops import ascendc as f
    meta=dict(cu_seqlens=cu,chunk_indices=ids,chunk_size=64)
    g0,b0=[x.transpose(1,2).float().contiguous() for x in (g,beta)]
    qh,kh,_,_,_,gc,w,u,_=f.chunk_gated_delta_rule_fwd_prepare(
        q,k,v,g0,b0,**meta,use_qk_l2norm_in_kernel=True,output_a=False)
    return _resident(path,kh,w,u,gc,state,cu,ids,qh,scale)
