"""S29 Y. Importing the package does not touch the device."""
import ctypes as c
from functools import lru_cache
from pathlib import Path
import torch
import torch_npu

@lru_cache(None)
def native(name, symbol, ptrs, words):
    fn = getattr(c.CDLL(str(Path(__file__).parent / "lib" / (name + ".so"))), symbol)
    fn.argtypes = [c.c_void_p] * (ptrs + 1) + [c.c_uint32] * words
    fn.restype = None
    return fn

def launch(fn, tensors, *sizes):
    fn(torch.npu.current_stream().npu_stream, *(x.data_ptr() for x in tensors), *sizes)
