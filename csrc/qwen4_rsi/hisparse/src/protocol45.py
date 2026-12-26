"""Keep sealed source pages pinned until the worker confirms the mirror and table switch."""
from dataclasses import dataclass,fields,replace
from vllm.v1.outputs import ModelRunnerOutput
from handoff import Ack,commit
@dataclass(slots=True)
class FencedOutput(ModelRunnerOutput):
    s38_acks: tuple=()
    s38_retired: tuple=()

def attach(result,ready,retired):
    if not ready and not retired:return result
    real=getattr(result,'model_runner_output',result)
    if type(real) is not ModelRunnerOutput:raise TypeError(type(real))
    if any(ack.req not in real.req_ids for ack in ready):raise RuntimeError('misrouted result')
    extended=FencedOutput(**{f.name:getattr(real,f.name) for f in fields(real)},s38_acks=tuple(ready),s38_retired=tuple(retired))
    if real is result:return extended
    result.model_runner_output=extended
    return result

class Transfers:
    def __init__(self,group):
        self.group=group
        self.pending={}
        self.retired=set()
        self.pins={}
        self.cancel=set()
    def invalidate(self,req):
        p=self.pending.pop(req,None)
        if p:self.cancel.add((req,p.generation))
        self.retired.discard(req)
    def schedule(self,scheduler,out,eligible):
        if not scheduler.defer_block_free or not out.total_num_scheduled_tokens:return
        manager=scheduler.kv_cache_manager.coordinator.single_type_managers[self.group]
        if manager.enable_caching:return
        seq=scheduler.sched_step_seq
        actions=[replace(a,seq=seq) for a in self.pending.values() if a.req in out.num_scheduled_tokens]
        out.s38_cancel=tuple(self.cancel)
        for req in eligible:
            if req not in out.num_scheduled_tokens or req in self.pending or req in self.retired:continue
            pages=manager.req_to_blocks.get(req,())
            if len(pages)<103 or any(p.is_null or p.ref_cnt!=1 for p in pages[46:102]):continue
            keep=pages[46:102]
            ack=Ack(req,seq,self.group,46,tuple(p.block_id for p in keep),seq)
            manager.block_pool.touch(keep)
            self.pins[req,seq]=keep
            self.pending[req]=ack
            actions.append(ack)
        out.s38_moves=tuple(actions)
    def receive(self,scheduler,out,result):
        count=0
        manager=scheduler.kv_cache_manager.coordinator.single_type_managers[self.group]
        for key in getattr(result,'s38_retired',()):
            if key in self.cancel and key in getattr(out,'s38_cancel',()):
                manager.block_pool.free_blocks(self.pins.pop(key))
                self.cancel.remove(key)
        for ack in getattr(result,'s38_acks',()):
            p=self.pending.get(ack.req)
            if p is None or replace(p,seq=ack.seq)!=ack or ack not in getattr(out,'s38_moves',()):continue
            if ack.req not in result.req_ids or ack.req not in scheduler.requests:continue
            if ack.seq!=scheduler.processed_step_seq+1:raise RuntimeError('ack fence drift')
            manager.block_pool.free_blocks(self.pins.pop((ack.req,ack.generation)))
            if not commit(scheduler,manager,ack,ack.generation,True):raise RuntimeError('owner drift')
            del self.pending[ack.req]
            self.retired.add(ack.req)
            count+=len(ack.old)
        return count
