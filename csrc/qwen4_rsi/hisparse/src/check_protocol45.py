"""Delayed ACK, old generations, duplicated messages and a cancelled mirror."""
import sys,types
from dataclasses import dataclass,replace
from types import SimpleNamespace as NS
@dataclass
class ModelRunnerOutput:
    req_ids:list
sys.modules['vllm.v1.outputs']=NS(ModelRunnerOutput=ModelRunnerOutput)
from protocol45 import Transfers,attach
class Pool:
    null_block=NS(is_null=True)
    def touch(self,blocks):
        for p in blocks:p.ref_cnt+=1
    def free_blocks(self,blocks):
        for p in blocks:
            p.ref_cnt-=1
            assert p.ref_cnt>=0
p=Pool()
def pages(n):return [NS(is_null=False,ref_cnt=1,block_id=n+i) for i in range(104)]
m=NS(kv_cache_group_id=0,enable_caching=False,block_pool=p,req_to_blocks={'a':pages(100),'b':pages(210)})
s=NS(defer_block_free=True,requests={'a','b'},kv_cache_manager=NS(coordinator=NS(single_type_managers=[m])),sched_step_seq=0,_free_cow_retained_blocks=lambda b,n:p.free_blocks(b))
x=Transfers(0)
def step(eligible):
    s.sched_step_seq+=1
    s.processed_step_seq=s.sched_step_seq-1
    o=NS(total_num_scheduled_tokens=8,num_scheduled_tokens={'a':4,'b':4})
    x.schedule(s,o,eligible)
    return o
def receive(o,acks=(),retired=()):
    return x.receive(s,o,attach(ModelRunnerOutput(['a','b']),acks,retired))
o=step(['a','b']);a,b=o.s38_moves
old_a=m.req_to_blocks['a'][46:102]
old_b=m.req_to_blocks['b'][46:102]
assert not receive(o)
assert all(q.ref_cnt==2 for q in old_a+old_b)
x.invalidate('b')
p.free_blocks(m.req_to_blocks.pop('b'))
assert all(q.ref_cnt==1 for q in old_b)
m.req_to_blocks['b']=pages(320)
o=step(['b'])
assert not receive(o,[a,b])
assert all(q.ref_cnt==1 for q in old_b)
o=step([])
assert receive(o,[o.s38_moves[0]],o.s38_cancel)==56
assert not receive(o,o.s38_moves[:1],o.s38_cancel)
assert all(q.ref_cnt==0 for q in old_a+old_b)
assert all(q.is_null for q in m.req_to_blocks['a'][46:102])
o=step([])
assert not receive(o,[replace(b,seq=s.sched_step_seq)])
assert receive(o,o.s38_moves)==56
assert not x.pins and not x.cancel and not x.pending
print('PASS delayed ACK, cancelled request, ID reuse, stale and duplicate proof, balanced refs')
