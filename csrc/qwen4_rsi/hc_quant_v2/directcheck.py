"""Directly poison captured outputs and change input data between graph replays."""
import types
import torch
import torch_npu
torch.npu.set_device(0)
import vllm_ascend.w9_step as w
from vllm_ascend.ops.triton.qwen4_exp import hc_cv_fusion as cv
torch.manual_seed(928)
assert w.HQ and w.ENABLED
fc=types.SimpleNamespace(attn_metadata={})
w.is_forward_context_available=lambda:True
w.get_forward_context=lambda:fc
for n in (72, 73, 112, 160, 193, 208, 224, 256):
    y=torch.randn((n,8192),device="npu",dtype=torch.bfloat16)
    wt=torch.randn_like(y)
    y[0].zero_()
    def run():
        w.begin(None)
        output=torch.empty((n,2048),device='npu',dtype=y.dtype)
        cv._gate_and_quant(y,wt,output,w.current())
        q,s=w.projection(output.view(n,-1), torch.int8)
        assert q is w.current().project[1]
        return output,q,s
    run()
    g=torch.npu.NPUGraph()
    with torch.npu.graph(g):
        out=run()
    g.replay()
    expected=tuple(z.clone() for z in out)
    for j in range(30):
        for z in out:z.fill_(float('nan') if z.is_floating_point() else -128)
        g.replay()
        assert all(torch.equal(r,c) for r,c in zip(out,expected)),(n,j)
    for repeat in range(2):
        if repeat:
            y[1:].neg_()
            g.replay()
            assert not torch.equal(out[0],expected[0])
        ref=torch.empty_like(out[0])
        cv.gate_vec(y,wt,ref)
        q,s=torch_npu.npu_dynamic_quant(ref)
        assert torch.isfinite(out[0]).all() and torch.isfinite(out[2]).all()
        diffs=[(a!=b).sum().item() for a,b in zip(out,(ref,q,s))]
        print(n,repeat,'direct poison x30 PASS, differences BF16 INT8 scale',diffs,flush=True)
        assert torch.equal(out[0],ref) and torch.equal(out[2],s)
        assert (q.short()-out[1].short()).abs().max().item()<=1
    del g,out,expected
print('directcheck PASS',flush=True)