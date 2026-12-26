"""Decode-only ownership transfer, after imports, mirror and row writes on one worker stream."""
from dataclasses import dataclass
@dataclass(frozen=True)
class Ack:
    req:str
    generation:int
    group:int
    first:int
    old:tuple
    seq:int

def switch(tables,row,shadow,ack,mirror_done):
    import torch
    s=torch.npu.current_stream()
    for event in mirror_done:s.wait_event(event)
    g,j=ack.group,ack.first
    n=len(ack.old)
    if not mirror_done or n==0 or j<1 or j+n>=int(tables.num_blocks.np[g,row]):raise ValueError('span')
    if tuple(shadow[j:j+n])!=ack.old:raise ValueError('ids')
    # The runner must flush appends before staging a second write for the same row.
    tbl=tables.block_tables[g]
    if tbl._staged_write_indices:raise ValueError('pending append')
    tbl.stage_write(row,j,[0]*n)
    tables.apply_staged_writes()
    shadow[j:j+n]=[0]*n
    done=torch.npu.Event();done.record(s)
    return done

def commit(sched,manager,ack,current_generation,transfer_ok):
    if not transfer_ok or ack.generation!=current_generation or ack.group!=manager.kv_cache_group_id:return False
    if manager.enable_caching or not sched.defer_block_free or ack.seq<1 or ack.seq>sched.sched_step_seq:return False
    pages=manager.req_to_blocks.get(ack.req)
    j=ack.first
    stop=j+len(ack.old)
    if not pages or not ack.old or j<1 or stop>=len(pages):return False
    active=pages[j:stop]
    if tuple(x.block_id for x in active)!=ack.old or len(set(ack.old))!=len(active):return False
    if any(x.is_null or x.ref_cnt!=1 for x in active):return False
    # Never re-admit a retained interior slot via the normal tail append path.
    pages[j:stop]=[manager.block_pool.null_block]*len(active)
    sched._free_cow_retained_blocks(active,ack.seq)
    return True
