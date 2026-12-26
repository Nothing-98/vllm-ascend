"""Wave-3, A3 DP2, TP=PP=1, unsharded input embedding."""
import os
import torch
import torch_npu
import torch.distributed as dist
from . import native,launch
W=124160

class Head:
    def __init__(self,weight,group):
        self.rank=dist.get_rank(group)
        assert dist.get_world_size(group)==2 and weight.shape==(W*2,2048)
        assert weight.dtype==torch.bfloat16 and weight.device.type=='npu'
        self.group=group
        self.weight=torch_npu.npu_format_cast(weight.chunk(2)[self.rank].clone(memory_format=torch.contiguous_format),29).T
        self.argmax=native('arg','launch_am',3,3)
        self.finish=native('finish','launch_merge',2,3)

    def gather(self,x):
        out=x.new_empty((len(x)*2,*x.shape[1:]))
        dist.all_gather_into_tensor(out,x.contiguous(),group=self.group)
        return out

    def project(self,x,capacity,greedy,masked=None):
        b=capacity
        if not 0<=len(x)<=b<=256 or not b or x.dtype!=torch.bfloat16 or x.shape[1:]!=(2048,):
            raise ValueError("expected group-aligned BF16 logits input")
        padded=x
        if len(x)<b:
            padded=x.new_empty((b,2048))
            padded[:len(x)].copy_(x)
            padded[len(x):].zero_()
        if b<=128:
            z=self.gather(padded)
        else:
            z=torch.cat([self.gather(chunk).view(2,len(chunk),2048)
                         for chunk in padded.split(128)],dim=1).view(2*b,2048)
        # r369 A3: do not change the K-reduction order when M crosses 128.
        # Keep NT NZ storage and use the unsplit reduction tiles tested against full NZ.
        def project_tile(rows):
            m=len(rows)
            if m>384:
                pad=513-m
            else:
                pad=int(m>128 and m%16==0)
            if pad:
                rows=torch.nn.functional.pad(rows,(0,0,0,pad))
            return torch.mm(rows,self.weight)[:m]
        tiles=z.chunk(2) if 256<=len(z)<=384 else (z,)
        if not greedy:
            logits=project_tile(z) if len(tiles)==1 else torch.cat([project_tile(part) for part in tiles],0)
            dst=torch.empty_like(logits)
            # r369 switches to AICPU at four rows per peer in eager mode.
            # A graph-only test at sixteen rows would miss that regression.
            for start in range(0,b,2):
                n=min(2,b-start)
                send=logits.view(2,b,W)[:,start:start+n].contiguous().view(2*n,W)
                recv=torch.empty_like(send)
                dist.all_to_all_single(recv,send,group=self.group)
                dst.view(2,b,W)[:,start:start+n].copy_(recv.view(2,n,W))
            return dst.view(2,b,W).transpose(0,1).contiguous().view(b,-1)[:len(x)]
        # Never concatenate the two large score tensors just to reduce their rows.
        tmp=z.new_empty((len(tiles[0]),64),dtype=torch.float32)
        pair=tmp.new_empty((2*b,2))
        for tile, result in zip(tiles, pair.chunk(len(tiles))):
            logits=project_tile(tile)
            if masked is not None:
                logits.index_fill_(1,masked,float("-inf"))
            launch(self.argmax,(logits,tmp,result),len(tile),W,self.rank*W)
        recv=self.gather(pair.view(torch.int32))
        ids=recv.new_empty((b,),dtype=torch.int64)
        launch(self.finish,(recv,ids),b,self.rank,b*2)
        return ids[:len(x)]


def enabled():
    return os.getenv("S30_HEAD", "off") in ("greedy", "dense")


def greedy():
    return os.getenv("S30_HEAD") == "greedy"


def bind(spec, target=None):
    from vllm.distributed import get_dp_group
    from vllm_ascend.utils import lmhead_tp_enable, embedding_tp_enable
    if lmhead_tp_enable() or embedding_tp_enable() or os.getenv("VLLM_QWEN4_HALF_HEAD") == "1":
        raise ValueError("disable finegrained TP and S29 half head before S30")
    if os.getenv("HCCL_OP_EXPANSION_MODE") != "AIV":
        raise ValueError("S30 requires HCCL_OP_EXPANSION_MODE=AIV")
    head = spec.model.lm_head
    if head.tp_size != 1 or getattr(head, "bias", None) is not None:
        raise ValueError("S30 requires unsharded, bias-free Qwen4 head")
    if target is not None and target.lm_head is not head:
        raise ValueError("S30 requires a shared Target/Draft LM head")
    emb = getattr(spec.model.model, "embed_tokens", None)
    if emb is not None and (getattr(emb, "tp_size", 1) != 1 or emb.weight.data_ptr() == head.weight.data_ptr()):
        raise ValueError("S30 requires replicated, untied embeddings")
    if greedy() and (getattr(spec, "acceptance_estimator", None) is not None or
                     getattr(spec, "draft_logits", None) is not None):
        raise ValueError("S30 greedy requires deterministic MTP drafting")
    packed = Head(head.weight.detach(), get_dp_group().device_group)
    masked = spec.vllm_config.model_config.masked_token_ids or ()
    lo = packed.rank * W
    local = [i-lo for i in masked if lo <= i < lo+W]
    packed.mask = torch.tensor(local, dtype=torch.long, device=packed.weight.device) if local else None
    head.weight.data = packed.weight.T
    head._s30 = spec._s30 = packed


def validate(params):
    if params is None:
        return
    if params.prompt_logprobs is not None:
        raise ValueError("S30 does not support prompt logprobs")
    if not greedy():
        return
    if (params.temperature != 0 or params.logprobs is not None or
            params.repetition_penalty != 1 or params.frequency_penalty or
            params.presence_penalty or params.min_tokens or any(
                getattr(params, name, None) for name in (
                    "bad_words", "logit_bias", "structured_outputs",
                    "allowed_token_ids", "logits_processors",
                    "thinking_token_budget", "watermarking")) or bool(
                set((getattr(params, "extra_args", None) or {}).keys()) - {"kv_transfer_params"})):
        raise ValueError("S30 greedy requires unconstrained temperature=0. Use dense for other requests.")


from vllm.triton_utils import triton, tl


@triton.jit
def _accept3(ids, tokens, indices, pos, seq, cu, mapping, prefill, output, counts, rejects, n,
             WIDTH: tl.constexpr):
    row = tl.arange(0, 64)
    valid = row < n
    start = tl.load(cu + row, valid, other=0)
    end = tl.load(cu + row + 1, valid, other=0)
    state = tl.load(mapping + row, valid, other=0)
    limit = tl.load(prefill + state, valid, other=0)
    active = tl.load(seq + row, valid, other=0) >= limit
    matched = active & valid
    count = matched.to(tl.int32)
    value = tl.load(ids + start, valid, other=0)
    tl.store(output + row * WIDTH, value, valid)
    for j in tl.static_range(1, WIDTH):
        available = valid & (start+j < end)
        ix = tl.load(indices + start+j, available, other=0)
        p = tl.load(pos + ix, available, other=0)
        token = tl.load(tokens + ix, available, other=-1)
        matched = matched & available & (p-j >= limit) & (token == value)
        count += matched.to(tl.int32)
        value = tl.load(ids + start+j, available, other=-1)
        tl.store(output + row * WIDTH+j, tl.where(matched, value, -1), valid)
    tl.store(counts + row, count, valid)
    tl.store(rejects + row, tl.where(active, end-start-count, 0), valid)


def verify(runner, ids, batch, grammar):
    from vllm.v1.worker.gpu.sample.output import SamplerOutput
    if grammar is not None:
        raise ValueError("use dense mode for grammar constraints")
    prefill = runner.sampler.req_states.prefill_len.gpu
    size = len(batch.idx_mapping)
    width = 4 if batch.num_draft_tokens else 1
    if size > 64 or batch.positions.ndim != 1:
        raise ValueError("expected max 64 requests with logical positions")
    sampled = ids.new_empty((size, width))
    n = ids.new_empty(size, dtype=torch.int32)
    rejected = torch.empty_like(n)
    _accept3[(1,)](ids, batch.input_ids, batch.logits_indices, batch.positions, batch.seq_lens,
                    batch.cu_num_logits, batch.idx_mapping, prefill, sampled, n, rejected, size,
                    WIDTH=width, num_warps=1)
    return SamplerOutput(sampled_token_ids=sampled, logprobs_tensors=None, num_nans=None,
                         num_sampled=n, num_rejected=rejected), n, rejected
