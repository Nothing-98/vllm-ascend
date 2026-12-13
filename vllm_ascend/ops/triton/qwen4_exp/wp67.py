"""Opt-in WP6/7 Prefill kernels for Qwen4 A3."""
import torch
from vllm.triton_utils import tl, triton

@triton.jit
def _gate_hc(S,G,R,H,A,Y,T,D:tl.constexpr,M:tl.constexpr,N:tl.constexpr):
    row=tl.program_id(0)*M+tl.arange(0,M)
    col=tl.program_id(1)*N+tl.arange(0,N)
    mask=row[:,None]<T
    d=row[:,None]*D+col[None,:]
    g=tl.load(G+row,row<T,0).to(tl.float32)
    s=tl.load(S+d,mask,0).to(tl.float32)
    r=tl.load(R+d,mask,0).to(tl.float32)
    z=tl.sigmoid(g).to(tl.bfloat16).to(tl.float32)
    u=(s*z[:,None]).to(tl.bfloat16).to(tl.float32)
    y=(u+r).to(tl.bfloat16).to(tl.float32)
    for i in tl.static_range(4):
        a=tl.load(A+row*4+i,row<T,0).to(tl.float32)
        off=row[:,None]*(4*D)+i*D+col[None,:]
        h=tl.load(H+off,mask,0).to(tl.float32)
        tl.store(Y+off,h+y*a[:,None],mask)

def gate_hc(s,g,r,h,a,m=2,n=1024):
    t,d=s.shape
    assert d==2048 and d%n==0 and g.shape==(t,1) and r.shape==s.shape
    assert h.shape==(t,4*d) and a.shape==(t,4)
    assert all(x.dtype==torch.bfloat16 and x.is_contiguous() and x.device==h.device for x in (s,g,r,h,a))
    y=torch.empty_like(h)
    _gate_hc[(triton.cdiv(t,m),d//n)](s,g,r,h,a,y,t,d,m,n,enable_fp_fusion=False)
    return y

class _PendingEmbedding:
    def __init__(self, output, stream):
        self.output = output
        self.stream = stream

    def consume(self):
        current = torch.npu.current_stream()
        current.wait_stream(self.stream)
        self.output.record_stream(current)
        return self.output


def prefetch_embedding(lookup, ids, qsl, ctx):
    """Keep completion request-local and order both producer and consumer."""
    stream = torch.npu.Stream(device=ids.device)
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        for tensor in (ids, qsl, ctx):
            tensor.record_stream(stream)
        result = lookup(ids, qsl, ctx)
    return _PendingEmbedding(result, stream)
