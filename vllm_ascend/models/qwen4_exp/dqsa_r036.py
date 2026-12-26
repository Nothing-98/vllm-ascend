"""Isolated Wave-5 Decode adapter. Layout is a producer contract, never inferred from size."""
import os
import ctypes as c
from pathlib import Path
import torch
from vllm_ascend import w9_step as w9

_DRAFT = os.environ.get("VLLM_ASCEND_DQSA_DRAFT", "0") == "1"
_BT_PAD_FC_REF = None
_BT_PAD_CACHE = {}

_fn = c.CDLL(str(Path(__file__).with_name('libdqsa_r036.so'))).run_decode
_fn.restype = c.c_int
_fn.argtypes = [c.c_void_p, c.POINTER(c.c_void_p)] + [c.c_int]*4 + [c.c_float] + [c.c_int]*7

def alloc(device):
    def buf(shape, dt):
        return torch.empty(shape, dtype=dt, device=device)
    return {
        "dq_piece": buf((64,3072), torch.int64),
        "dq_range": buf((64,80,2), torch.int32),
        "dq_mask": buf((64,2560), torch.uint16),
        "dq_id": buf((64,2560), torch.int32),
    }

def run(q, ids, bt, req, pos, lens, groups, k, v, ks, vs, out, gate, fused, ws, *, layout=0):
    # W4 always passes HND. NZ callers must explicitly supply paired, already written pages.
    b, g = groups.shape
    if g == 1 and not _DRAFT:
        return False
    t = b*g
    if (g not in (1,4) or not 1 <= b <= 64 or layout not in (0,1,2)
        or q.shape != (t,16,256) or q.dtype != torch.bfloat16 or q.device.type != 'npu'
        or out.dtype != q.dtype or not out.is_contiguous() or out.numel() < q.numel()
        or ids.shape != (t,515) or bt.ndim != 2 or bt.size(0) != lens.numel()
        or not 0 < bt.size(1) <= 1088 or min(req.numel(),pos.numel()) < t
        or k.shape != v.shape or k.shape[1:] != (2,128,256) or k.stride() != v.stride()
        or k.stride()[2:] != (256,1) or k.stride(1) < 32768 or k.stride(0) < k.stride(1)+32768
        or ks.shape != (k.size(0),2,128) or ks.stride(2) != 1
        or ks.stride(1) < 128 or ks.stride(0) < ks.stride(1)+128
        or k.dtype != torch.int8 or v.dtype != torch.int8
        or vs.numel() != 512 or vs.dtype != torch.float32 or ks.dtype != torch.float32
        or (fused and (gate.dtype != q.dtype or gate.numel() != q.numel()))
        or any(x.dtype != torch.int32 for x in (ids,bt,req,pos,lens,groups))
        or any(x.device != q.device for x in (ids,bt,req,pos,lens,groups,k,v,ks,vs,out,gate))):
        return False
    sk = (6 if b==1 else 3 if b<=4 else 1) if g==4 else 1
    m = 16 if g==1 else 32
    sizes = {'q_int8':b*2*m*256, 'q_scale':b*2*m, 'union_meta':b*32,
             'dq_piece':b*3072, 'dq_range':b*160, 'dq_mask':b*2560, 'dq_id':b*2560,
             'partial_o':b*2*sk*m*256, 'partial_lse':b*2*sk*m*2,
             'ws_s':24*2*32*128, 'ws_p':24*2*32*128, 'ws_o':24*2*32*256}
    if any(n not in ws or ws[n].numel()<size or not ws[n].is_contiguous()
           or ws[n].device != q.device for n,size in sizes.items()):
        return False
    if w9.ENABLED and bt.size(1)%8 and not (os.getenv("S42") == "1" and hs42.live is not None):
        bt = w9.meta(bt, pad=True)
    elif bt.size(1)%8 and not (os.getenv("S42") == "1" and hs42.live is not None):
        try:
            from vllm.forward_context import get_forward_context
            fc_obj = get_forward_context()
        except Exception:
            fc_obj = None
        global _BT_PAD_FC_REF, _BT_PAD_CACHE
        if fc_obj is None or fc_obj is not _BT_PAD_FC_REF:
            _BT_PAD_FC_REF = fc_obj
            _BT_PAD_CACHE = {}
        bt_key = (bt.data_ptr(), bt.shape)
        bt_pad = _BT_PAD_CACHE.get(bt_key) if fc_obj is not None else None
        if bt_pad is None:
            bt_pad = torch.nn.functional.pad(bt,(0,(-bt.size(1))%8),value=-1)
            if fc_obj is not None:
                _BT_PAD_CACHE[bt_key] = bt_pad
        bt = bt_pad
    tensors = [q.contiguous(),ids.contiguous(),bt.contiguous(),req.contiguous(),
               pos.contiguous(),lens.contiguous(),ws['q_int8'],ws['q_scale'],k,v,ks,
               vs.contiguous(),groups.contiguous(),ws['union_meta'],ws['dq_piece'],
               ws['dq_range'],ws['dq_mask'],ws['dq_id'],out,ws['ws_s'],ws['ws_p'],
               ws['ws_o'],gate.contiguous(),ws['partial_o'],ws['partial_lse']]
    if os.getenv("S42") == "1" and hs42.live is not None:
        return hs42.attn(tensors, b, g, fused, ws)
    ptr = (c.c_void_p*len(tensors))(*(x.data_ptr() for x in tensors))
    rc = _fn(torch.npu.current_stream(q.device).npu_stream,ptr,b,g,bt.size(1),int(fused),
             .0625,515,sk,layout,k.stride(0),k.stride(1),ks.stride(0),ks.stride(1))
    if rc:
        raise RuntimeError(f'D-QSA run_decode rejected launch rc={rc}')
    return True

import os as _os42
if _os42.getenv("S42") == "1":
    import s42_live as hs42
