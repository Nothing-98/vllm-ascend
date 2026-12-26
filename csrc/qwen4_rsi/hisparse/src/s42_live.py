"""R042 D-only. Physical tables stay registered. No shared page is retired by the worker."""
import os
from pathlib import Path
from handoff import Ack
from protocol45 import Transfers,attach
EN=os.environ.get('S42')=='1'
LIMIT=int(os.environ.get('S42_LIMIT', '40'))  # <=42; QLI sides stay fixed 43*PAGES for gather29.so
MAX_DEMOTE=int(os.environ.get('S42_MAX_DEMOTE', '4'))
SK_MODE=os.environ.get('S42_SK_MODE', 'sk3').lower()
PAGES=1088
live=None

def group(cfg):
    found=[]
    for i,g in enumerate(cfg.kv_cache_groups):
        names=set(g.kv_cache_specs)
        suffix='.indexer.compressed_key_cache'
        roots={x[:-len(suffix)] for x in names if x.endswith(suffix)}
        if roots:
            if len(roots)!=11 or {x+'.attn' for x in roots}|{x+suffix for x in roots}!=names or g.block_size!=1280:
                raise RuntimeError(('S42 layout',i,len(roots),g.block_size,sorted(names)[:3]))
            found.append(i)
    if len(found)!=1:raise RuntimeError(('S42 groups',found))
    return found[0]

def schedule(s,out):
    if not EN:return
    out.s42_serving=True
    if not hasattr(s,'s42'):
        s.s42=Transfers(group(s.kv_cache_config))
        print('S42 schedule',s.s42.group,'fence',s.defer_block_free,flush=True)
    x=s.s42
    for rid in set(out.finished_req_ids)|set(out.preempted_req_ids or ()):
        x.invalidate(rid)
    for req in out.scheduled_new_reqs:x.invalidate(req.req_id)
    if not Path('/pd-run/evidence/allow').is_file():
        if x.pending or x.cancel:x.schedule(s,out,[])
        return
    # Require an actual previously returned decode token, never RDMA-only work.
    ids=[k for k in out.scheduled_cached_reqs.req_ids if k in s.requests and
         s.requests[k].num_output_tokens>=1 and s.requests[k].num_prompt_tokens>=131000 and
         s.requests[k].num_computed_tokens>=s.requests[k].num_prompt_tokens and
         k not in x.retired and k not in x.pending]
    x.schedule(s,out,ids[:max(0,min(MAX_DEMOTE,LIMIT-len(x.retired)-len(x.pending)))])
def receive(s,out,result):
    if EN and hasattr(s,'s42'):
        count=s.s42.receive(s,out,result)
        for _ in range(count//56):print('S42 ACK blocks',56,'seq',s.processed_step_seq+1,'owners',len(s.s42.retired),flush=True)
def init(r,cfg):
    global live
    if EN:
        live=Live(group(cfg))
def update(r,sch):
    if live is not None and getattr(sch,"s42_serving",False):live.step(r,sch)
def finish(out):
    if live is not None and live.finish_check and live.finish_check[0] is None:
        done=N.Event();done.record(N.current_stream())
        live.finish_check=(done,live.finish_check[1])
    if live is not None and (live.ready or live.retired) and out is not None:
        out=attach(out,live.ready,live.retired)
        live.ready=[];live.retired=[]
    return out
def index(cache,meta):
    if live is None:return cache,meta.block_table
    return live.index(cache,meta)
def attn(args,b,g,gate,ws):
    return live.attn(args,b,g,gate,ws)
def fallback(t,m):
    if live is not None:
        if live.demoted: raise RuntimeError(('S42 unsupported reader',t,m))
        live.note('fallback',t,m)

class Live:
    def __init__(self,grp):
        global torch,N,C,empty
        import torch, ctypes as C
        from hnd_engine import Engine,empty
        N=torch.npu
        self.g=grp
        self.byreq={};self.demoted={};self.ready=[];self.seen=set()
        self.slot=torch.zeros(65536,dtype=torch.int32,device='npu')
        self.hot=torch.full_like(self.slot,-1)
        self.ql={};self.main={};self.stepnum=0
        self.sides=torch.zeros((11,43*PAGES,32,1,132),dtype=torch.int8,device='npu')
        self.logical=torch.arange(PAGES,dtype=torch.int32,device='npu')
        self.initial=empty(1).npu()
        self.lib=C.CDLL('/pd-run/lib/gather29.so')
        self.split=C.CDLL('/pd-run/lib/prep29.so' if (SK_MODE=='sk1' or os.path.exists('/pd-run/sk1')) else '/pd-run/lib/tail29.so')
        self.prep=self.split.run_prepare
        self.fn=self.split.run_attn
        self.fn.argtypes=[C.c_void_p,C.POINTER(C.c_void_p)]+[C.c_int]*4+[C.c_float]+[C.c_int]*6
        self.prep.argtypes=self.fn.argtypes
        for op,n in [(self.lib.tail,4),(self.lib.resolve,7),(self.lib.gather,6)]:
            op.restype=None
            op.argtypes=[C.c_void_p,C.POINTER(C.c_void_p)]+[C.c_int]*n
        self.eng=[]
        for j in range(11):
            e=Engine(LIMIT,4,r=14720,d=17920)
            e.keys=torch.empty((64,4,512),dtype=torch.int32,device='npu')
            e.ids=torch.empty_like(e.keys)
            e.count=torch.zeros((64,8),dtype=torch.int32,device='npu')
            e.plan=torch.empty((64,2048,2),dtype=torch.int32,device='npu')
            self.eng.append(e)
        self.fault=torch.zeros((64,8),dtype=torch.int32,device='npu')
        self.mirror_stream=N.Stream()
        import numpy as np
        self.np=np
        self.offsets=np.arange(10,dtype=np.int32)
        self.value=torch.arange(-1,LIMIT+1,dtype=torch.int32).pin_memory()
        self.banks=[]
        for _ in range(2):
            pinned=torch.empty((128,PAGES),dtype=torch.int32,pin_memory=True)
            self.banks.append([pinned,pinned.numpy(),torch.empty_like(pinned,device="npu"),[None]*128,0])
        self.mirror=C.CDLL('/pd-run/lib/mirror29.so').mirror
        self.mirror.restype=None
        self.mirror.argtypes=[C.c_void_p,C.POINTER(C.c_void_p)]+[C.c_int]*4
        self.gather_stream=N.Stream()
        self.pending=None
        self.dual=os.getenv('S46_OVERLAP','1')=='1'
        self.copies={};self.switched={};self.retired=[]
        self.trapped={}
        self.finish_check=None
        print('S42 init',os.getpid(),grp,'LIMIT',LIMIT,'MAX_DEMOTE',MAX_DEMOTE,'SK_MODE',SK_MODE,'COLD_BLOCKS',56,flush=True)
    def note(self,*args):
        if args not in self.seen:
            print('S42',*args,flush=True)
            self.seen.add(args)
    def index(self,cache,meta):
        addr=cache.data_ptr()
        if addr not in self.ql:
            if len(self.ql)>=11:raise RuntimeError('unexpected QLI owner')
            self.ql[addr]=(cache,self.sides[len(self.ql)])
            self.note('QLI',len(self.ql),tuple(cache.shape),tuple(cache.stride()),tuple(meta.block_table.shape))
        buf,side=self.ql[addr]
        tbl=meta.block_table[:meta.seq_lens.numel()]
        assert cache.shape[1:]==(32,1,132) and tbl.size(1)<=PAGES
        # The first subpage is never released. Its physical id moves with the request.
        assert cache.stride(0)==4224 and cache.element_size()==1 and tbl.stride(1)==1 and tbl.dtype==torch.int32
        from vllm_ascend import w9_step as w9
        lengths=w9.meta(meta.seq_lens)
        pages=torch.empty_like(tbl,memory_format=torch.contiguous_format)
        ptr=(C.c_void_p*6)(*(z.data_ptr() for z in (cache,side,tbl,lengths,self.slot,pages)))
        if tbl.size(0):self.lib.tail(N.current_stream().npu_stream,ptr,tbl.size(0),tbl.size(1),tbl.stride(0),cache.size(0))
        return side,pages
    def map_value(self,dst,i,v):
        if not (0<=i<dst.size(0) and -1<=v<=LIMIT):raise ValueError((i,v))
        dst.narrow(0,i,1).copy_(self.value.narrow(0,v+1,1),non_blocking=True)

    def indices(self,blocks,which):
        # Distinct staging rings for main and mirror. Never refill in-flight CPU storage.
        bank=self.banks[which]
        cpu,arr,dev,events,i=bank
        for _ in range(len(events)):
            if events[i] is None or events[i].query():break
            i=(i+1)%len(events)
        else:raise RuntimeError('S46 index staging busy')
        bank[-1]=(i+1)%len(events)
        pages=(self.np.asarray(blocks,dtype=self.np.int32)[:,None]*10+self.offsets).reshape(-1)[:PAGES]
        n=len(pages)
        arr[i,:n]=pages
        x=dev[i,:n]
        x.copy_(cpu[i,:n],non_blocking=True)
        if events[i] is None:events[i]=N.Event()
        events[i].record(N.current_stream())
        return x

    def early(self,layer,meta,side,ids):
        if not self.dual or getattr(meta,'qsa_idle_eager',False):return
        if self.pending is not None:raise RuntimeError('S46 previous consumer missing')
        addr=layer.kv_cache[0].data_ptr()
        if addr not in self.main:return
        t=meta.num_actual_tokens
        reuse=layer.indexer.skip_topk
        lens=side.seq_lens
        if not reuse and getattr(meta,'c8_prefill_kv_length',None) is not None and lens.numel()==1:return
        g=1 if reuse or getattr(meta,'qsa_request_cu_q',None) is None else max(1,int(meta.max_query_len or 1))
        if not t or g not in (1,4) or t%g or t//g>64 or ids.shape!=(t,515):return
        b=t//g
        if g==4 and lens.numel()<b:return
        e=self.eng[self.main[addr][-1]]
        from vllm_ascend import w9_step as w9
        refs=[ids.to(torch.int32).contiguous(), w9.meta(meta.block_table[:lens.numel()]),
              w9.meta(side.token_to_req[:t]), w9.meta(side.logical_positions[:t]), w9.meta(lens)]
        ids,bt,req,pos,lens=refs
        assert req.numel()>=t and pos.numel()>=t
        p=(C.c_void_p*12)(*(z.data_ptr() for z in (ids,e.state,e.ids,e.plan,e.count)),e.pool.ptr,e.hot.data_ptr(),self.hot.data_ptr(),bt.data_ptr(),req.data_ptr(),pos.data_ptr(),lens.data_ptr())
        ready,resolved,done=N.Event(),N.Event(),N.Event()
        aux=self.gather_stream
        ready.record(N.current_stream())
        aux.wait_event(ready)
        self.lib.resolve(aux.npu_stream,p,b,g,e.r,e.d,LIMIT,bt.stride(0),bt.size(0))
        resolved.record(aux)
        self.lib.gather(aux.npu_stream,p,b,e.stride,2,1,1,LIMIT)
        done.record(aux)
        self.pending=((addr,b,g),refs,ready,resolved,done)
        self.note('early',b,g)
    def attn(self,x,b,g,gate,ws):
        k,v,ks=x[8:11];bt=x[2];addr=k.data_ptr()
        if addr not in self.main:
            if len(self.main)>=11:raise RuntimeError('unexpected K owner')
            self.main[addr]=(k,v,ks,len(self.main))
            self.note('HND',len(self.main),tuple(k.shape),tuple(ks.shape))
        j=self.main[addr][-1]
        e=self.eng[j]
        self.note('run',b,g,bt.size(0),bt.size(1))
        ids=x[1]
        # Group order and request order can differ, resolve the permanent first page.
        assert ids.numel()==b*g*515 and ids.is_contiguous() and bt.is_contiguous()
        p=(C.c_void_p*12)(ids.data_ptr(),e.state.data_ptr(),e.ids.data_ptr(),e.plan.data_ptr(),e.count.data_ptr(),e.pool.ptr,e.hot.data_ptr(),self.hot.data_ptr(),bt.data_ptr(),x[3].data_ptr(),x[4].data_ptr(),x[5].data_ptr())
        stream=N.current_stream().npu_stream
        if self.pending is None:
            self.lib.resolve(stream,p,b,g,e.r,e.d,LIMIT,bt.stride(0),bt.size(0))
            self.lib.gather(stream,p,b,e.stride,2,1,1,LIMIT)
        else:
            key,refs,ready,resolved,done=self.pending
            if key!=(addr,b,g):raise RuntimeError(('S46 gather mismatch',key,(addr,b,g)))
            N.current_stream().wait_event(resolved)
        xx=x[:23]+[e.state,self.hot,*e.views(),self.fault,x[23],x[24]]
        ptr=(C.c_void_p*len(xx))(*(z.data_ptr() for z in xx))
        args=(stream,ptr,b,g,bt.shape[1],int(gate),.0625,515,LIMIT,k.stride(0),k.stride(1),ks.stride(0),ks.stride(1))
        rc=self.prep(*args)
        if rc:raise RuntimeError(('prepare50',rc))
        if self.pending is not None:
            N.current_stream().wait_event(done)
            self.pending=None
        rc=self.fn(*args)
        if rc:raise RuntimeError(('dual',rc))
        return True

    def step(self,r,sch):
        if self.ready:raise RuntimeError('previous result was not returned')
        if Path('/pd-run/evidence/check_fault').exists():
            if self.fault.cpu().any():raise RuntimeError('missing cold key')
            print('S45 fault check clean',os.getpid(),flush=True)
        self.stepnum+=1
        if self.finish_check:
            ev,acks=self.finish_check
            for ack in acks:self.switched[ack.req,ack.generation]=ev
            self.finish_check=None
        for key in getattr(sch,'s38_cancel',()):
            pending=self.copies.pop(key,None)
            if pending:
                self.trapped[key]=pending[1]
                # A later reuse on the same mirror stream is ordered after this copy.
            ev=self.switched.pop(key,None)
            if ev is not None:self.trapped[key]=ev
            if key not in self.trapped or self.trapped[key].query():
                self.trapped.pop(key,None)
                self.retired.append(key)
        for rid in set(sch.finished_req_ids)|set(sch.preempted_req_ids or ())|{a.req_id for a in sch.scheduled_new_reqs}:
            for key in tuple(self.switched):
                if key[0]==rid:self.switched.pop(key)
            if rid in self.byreq:
                row,blocks=self.byreq.pop(rid)
                self.map_value(self.hot,blocks[0]*10,-1)
                self.map_value(self.slot,blocks[0]*10,0)
                self.demoted.pop(rid,None)
        for a in sch.scheduled_new_reqs:
            blocks=list(a.packed_block_ids[self.g])
            if not blocks:continue
            row=min(set(range(1,LIMIT+1))-{x[0] for x in self.byreq.values()})
            if min(blocks)<0 or not blocks[0]:raise RuntimeError('missing sink')
            self.byreq[a.req_id]=(row,blocks)
            self.map_value(self.slot,blocks[0]*10,row)
            self.map_value(self.hot,blocks[0]*10,-1)
            self.note('admission',len(blocks),len(self.ql),len(self.main),a.num_computed_tokens)
            if len(self.ql)!=11 or len(self.main)!=11:raise RuntimeError('must bind all 22 owners before admission')
            idx=self.indices(blocks,0)
            for buf,side in self.ql.values():
                side.narrow(0,row*PAGES,len(idx)).copy_(buf.index_select(0,idx))
        cached=sch.scheduled_cached_reqs
        for rid,delta in zip(cached.req_ids,cached.new_block_ids):
            if delta is not None and rid in self.byreq:self.byreq[rid][1].extend(delta[self.g])
        moves=getattr(sch,'s38_moves',())
        if moves:
            fresh=sum(a.req not in self.demoted and (a.req,a.generation) not in self.copies for a in moves)
            if fresh:print('S52 fresh',fresh,'moves',len(moves),flush=True)
        for ack in moves:
            if ack.req not in sch.num_scheduled_tokens:raise RuntimeError('stale move')
            key=(ack.req,ack.generation)
            if ack.req in self.demoted:
                if key in self.switched and self.switched[key].query():
                    self.ready.append(ack)
                    del self.switched[key]
                continue
            row,blocks=self.byreq[ack.req]
            if tuple(blocks[46:102])!=ack.old:raise RuntimeError('physical id drift')
            if key not in self.copies:
                import time
                t0=time.perf_counter()
                slot=min(set(range(LIMIT))-set(self.demoted.values())-{x[0] for x in self.copies.values()})
                # All 11 QLI copies have been made at admission. The only later
                # writes are the tail updates, outside the 560 sealed subpages.
                self.mirror_stream.wait_stream(N.current_stream())
                with N.stream(self.mirror_stream):
                    idx=self.indices(ack.old,1)
                    t1=time.perf_counter()
                    self.pack_cold(slot,idx)
                    t2=time.perf_counter()
                    mirror=N.Event()
                    mirror.record(self.mirror_stream)
                self.copies[key]=(slot,mirror,self.stepnum,round((time.perf_counter()-t0)*1000,3))
                print('S46 idx_ms',round((t1-t0)*1000,3),'pack_ms',round((t2-t1)*1000,3),flush=True)
                continue
            slot,mirror,start,enqueue=self.copies[key]
            if not mirror.query():continue
            self.copies.pop(key)
            self.map_value(self.hot,blocks[0]*10,slot)
            table=r.block_tables.block_tables[self.g]
            row_idx=r.req_states.req_id_to_index[ack.req]
            table.stage_write(row_idx,46,[0]*56)
            blocks[46:102]=[0]*56
            self.demoted[ack.req]=slot
            if self.finish_check is None:self.finish_check=(None,[])
            self.finish_check[1].append(ack)
            print('S42 changed',ack.seq,slot,row,'wait_steps',self.stepnum-start,'enqueue_ms',enqueue,flush=True)
    def pack_cold(self,slot,idx):
        assert len(idx)==560 and len(self.main)==11 and 0<=slot<LIMIT
        stream=self.mirror_stream.npu_stream
        for k,v,ks,j in self.main.values():
            e=self.eng[j]
            assert e.state.stride(0)==27696 and e.stride==4224
            p=(C.c_void_p*7)(k.data_ptr(),v.data_ptr(),ks.data_ptr(),idx.data_ptr(),e.pool.ptr+slot*17920*4224,self.initial.data_ptr(),e.state.data_ptr()+slot*55392)
            self.mirror(stream,p,k.stride(0),k.stride(1),ks.stride(0),ks.stride(1))
