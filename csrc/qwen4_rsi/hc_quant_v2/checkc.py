import torch, torch_npu
torch.npu.set_device(0)
from vllm_ascend.ops.triton.qwen4_exp.prepare_qsa_visible_lengths_triton import prepare_qsa_lengths
for n in (1,2,3,40,52,56,128):
    lengths=torch.arange(n,dtype=torch.int32,device='npu')
    qsl=torch.arange(n+1,dtype=torch.int32,device='npu')
    outputs=(torch.empty_like(lengths),torch.empty_like(lengths),torch.empty_like(qsl))
    def run():
        prepare_qsa_lengths(lengths,qsl,*outputs,n,n,4)
    def verify():
        x=lengths.cpu()
        assert all(torch.equal(g.cpu(),z) for g,z in zip(outputs,(x//4,x%4,qsl.cpu().clamp_max(n))))
    run();verify()
    graph=torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        run()
    for j in range(30):
        lengths.add_(4097)
        qsl[-1:].fill_(n+j)
        for z in outputs:z.fill_(-123)
        graph.replay()
        verify()
    print('PASS QLI K lengths and query boundaries',n,'30 replays',flush=True)
    del graph
