import torch
import triton,triton.language as tl

@triton.jit
def _r6_gate(X,G,Y,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B)
    x=tl.load(X+i).to(tl.float32)
    g=tl.load(G+i).to(tl.float32)
    s=tl.div_rn(1.0,1.0+tl.exp(-g)).to(tl.bfloat16)
    y=(x*s.to(tl.float32)).to(tl.bfloat16)
    tl.store(Y+i,y)

def gate(x,g):
    if not getattr(gate,'seen',False):
        print("R6_GATE_ACTIVE",x.shape,flush=True)
        gate.seen=True
    y=torch.empty_like(x)
    _r6_gate[(x.numel()//8192,)](x,g,y,8192)
    return y
