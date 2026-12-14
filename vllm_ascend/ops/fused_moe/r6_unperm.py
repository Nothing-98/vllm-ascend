import ctypes as c
from functools import lru_cache
import torch

@lru_cache(maxsize=1)
def load(path):
    lib=c.CDLL(path)
    lib.invoke.argtypes=[c.c_void_p]*5+[c.c_uint32]*2
    lib.invoke.restype=None
    return lib

def run(lib,x,idx,p):
    t=p.shape[0]
    assert x.shape==(t*8,2048) and idx.numel()==t*8 and p.shape==(t,8)
    assert x.is_contiguous() and p.is_contiguous() and idx.is_contiguous()
    assert x.dtype==torch.bfloat16 and p.dtype in (torch.bfloat16,torch.float32) and idx.dtype==torch.int32
    assert idx.device==p.device==x.device and x.device.index==torch.npu.current_device()
    assert t%4==0
    y=x.new_empty((t,2048))
    lib.invoke(torch.npu.current_stream().npu_stream,x.data_ptr(),idx.data_ptr(),p.data_ptr(),y.data_ptr(),t,int(p.dtype==torch.float32))
    return y
