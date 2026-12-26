"""P18.5, producer-only. Prepack before graph capture, never cache graph temporaries."""
import torch
import torch_npu
from . import native, launch
BF = torch.bfloat16

def pack_norm(q, k, iq):
    sizes = [256]*18 + [128]*4
    offsets = torch.repeat_interleave(torch.arange(22,dtype=torch.int32),torch.tensor(sizes))*4
    parts = torch.full((24,8),80*4,dtype=torch.int32)
    base = 0
    for i,n in enumerate(sizes):
        parts[i,:n//64] = torch.arange(base,base+n//64)*4
        base += n//64
    trig = torch.tensor([4*(j+64*((j%32)%3)) for j in range(64)],dtype=torch.int32)
    def norm(x):
        return (x.flatten().float()+1).to(BF).float()
    tail = torch.cat([offsets.view(torch.float32), parts.flatten().view(torch.float32),
                      torch.tensor([1/n for n in sizes]+[0.]*10),trig.view(torch.float32)])
    return torch.cat([norm(q).repeat(16),norm(k).repeat(2),
                      (iq.flatten().float()+1).repeat(4),tail.to(q.device)])

class Indexer:
    def __init__(self, weight, scales, norms):
        if (weight.shape != (2048,9856) or weight.dtype != torch.int8 or
            scales.numel()!=9856 or norms.shape!=(10528,) or norms.dtype!=torch.float32):
            raise ValueError("incompatible projection or norm layout")
        self.weight, self.scales, self.norms = weight, scales.flatten().to(BF), norms
        self.offsets = torch.tensor([(i%32%3*64+i)*4 for i in range(64)],
                                    dtype=torch.int32,device=weight.device)
        self.prep = native("prep","launch_qsa",10,4)
        self.store = native("c8","launch_c8",14,15)

    def project(self,x,trig,positions):
        m = len(x)
        if not (x.shape==(m,2048) and x.dtype==BF and x.device.type=="npu" and
                positions.shape in ((m,),(3,m)) and positions.dtype==torch.long and
                trig.ndim==2 and trig.shape[1]==64 and trig.dtype==BF and trig.is_contiguous() and
                x.device==trig.device==positions.device==self.weight.device==self.norms.device):
            raise ValueError("unsupported projection geometry")
        codes,scale = torch_npu.npu_dynamic_quant(x)
        z = torch_npu.npu_quant_matmul(codes,self.weight,self.scales,pertoken_scale=scale,output_dtype=BF)
        ys = [x.new_empty((m,n)) for n in (4096,4096,512,512,512,128)]
        if m:
            launch(self.prep,(z,self.norms,trig,*ys,positions.contiguous()),m,3,len(trig),positions.ndim*2-1)
        return ys

    def compress(self,args,w,trig,buf):
        raw,xyz,ring,table,owners,starts,pos,slot,ratio,rp = args
        if (not isinstance(buf,torch.Tensor) or buf.dtype!=torch.int8 or buf.ndim!=4
            or buf.shape[1] not in (32,128) or buf.shape[2:]!=(1,132) or ratio!=4
            or raw.shape[1:]!=(1,128) or ring.shape[1:]!=(8,1,128) or table.ndim!=2
            or table.stride(1)!=1 or table.size(1)<1 or len(table)<len(starts)-1 or len(starts)<2
            or not (owners.shape==pos.shape==slot.shape==(len(raw),)) or xyz.shape!=(len(raw),1,3)
            or raw.stride(-1)!=1 or ring.stride(-1)!=1 or ring.stride(0)!=8*ring.stride(1)
            or w.numel()!=128 or trig.ndim!=2 or trig.size(1)!=64 or not len(trig)
            or any(v.dtype!=BF for v in (w,raw,ring,trig))
            or any(v.dtype!=torch.int32 for v in (owners,starts,table))
            or any(v.dtype!=torch.long for v in (xyz,pos,slot))
            or any(not v.is_contiguous() for v in (owners,starts,pos,slot,w,trig,buf))
            or (rp is not None and (rp.shape!=(len(ring),8,1,3) or rp.dtype!=torch.long
                or rp.stride(-1)!=1 or rp.stride(0)!=8*rp.stride(1)))):
            return False
        tensors=(raw,xyz,ring,table,owners,starts,pos,slot,rp if rp is not None else raw,
                 raw,w,trig,buf,self.offsets)
        if not len(raw) or any(v.device!=buf.device for v in tensors):
            return False
        launch(self.store,tensors,len(owners),len(starts)-1,len(ring),len(raw),len(buf),
               len(trig),32+2*int(rp is not None),8,ring.stride(1),rp.stride(1) if rp is not None else 0,
               xyz.stride(0),xyz.stride(2),table.stride(0),buf.size(1),raw.stride(0))
        return True

def bind(layer):
    from vllm_ascend.models.qwen4_exp.qsa_projection_quant import can_fuse_qsa_qkv_indexer_projection
    cfg = layer.vllm_config
    if (layer.is_mtp_qsa or layer.hisparse_cache is not None or layer.fuse_indexer_projection
        or getattr(cfg.kv_transfer_config,"kv_role",None)!="kv_producer"
        or cfg.parallel_config.tensor_parallel_size!=1 or cfg.parallel_config.prefill_context_parallel_size!=1
        or cfg.parallel_config.decode_context_parallel_size!=1):
        return
    a,b = layer.qkv_proj,layer.indexer.index_qk_proj
    if not can_fuse_qsa_qkv_indexer_projection(a,b) or not layer.attn_output_gate:
        raise ValueError("expected unmerged dynamic W8A8 QKV + Indexer")
    if any(abs(float(n.variance_epsilon)-1e-6)>1e-12 for n in
           (layer.q_norm,layer.k_norm,layer.indexer.q_layernorm,layer.indexer.k_layernorm)):
        raise ValueError("P18.5 requires eps=1e-6")
    def nd(t,width):
        if t.shape != (2048,width):
            raise ValueError("bind after quantized weights have been transposed")
        return torch_npu.npu_format_cast(t,2)
    merged = torch_npu.npu_format_cast(torch.cat([nd(a.weight,9216),nd(b.weight,640)],1),29)
    scales = torch.cat([t.weight_scale.flatten() for t in (a,b)])
    params = pack_norm(layer.q_norm.weight,layer.k_norm.weight,layer.indexer.q_layernorm.weight)
    layer._wy = layer.indexer._wy = Indexer(merged,scales,params)

def forward(layer,pos,x):
    packed=layer._wy
    codes,scales=torch_npu.npu_dynamic_quant(x)
    z=torch_npu.npu_quant_matmul(codes,packed.weight,packed.scales,pertoken_scale=scales,output_dtype=BF)
    main,index=z.split((9216,640),dim=1)
    from vllm_ascend.models.qwen4_exp.mega_kernels import is_qli_preprep_enabled, is_qsa_prewrite_enabled
    if is_qsa_prewrite_enabled() or is_qli_preprep_enabled():
        w5_out = layer._forward_int8_c8_wave5(pos, x, main, index)
        if w5_out is not None:
            return w5_out
    q,k,v,g=layer._project_qkv_gate(main.contiguous(),pos)
    index=index.contiguous()
    out = x.new_empty((len(x),16,256))
    layer._run_qsa(x,pos,q.view(-1,16,256),k.view(-1,2,256),v.view(-1,2,256),out,
                   wy_index=index)
    return layer.o_proj(out.flatten(1)*torch.sigmoid(g))[0]
