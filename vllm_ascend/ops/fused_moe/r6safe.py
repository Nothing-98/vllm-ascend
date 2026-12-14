import torch, torch_npu, ctypes, os
def _check_mounts():
    # The high 32 bits of the first count in _r6_tagged are PRIVATE. Never
    # hand that view to stock kernels. The default count view remains clean.
    for key in ('UP','DOWN'):
        dest=os.environ['R6_'+key+'_MOUNT']
        src=os.environ['R6_'+key+'_SRC']
        for ext in ('.o','.json'):
            if not os.path.samefile(src+ext,dest+ext):
                raise RuntimeError('Private MoE kernel was not mounted: '+dest)
_check_mounts()
lib=ctypes.CDLL(os.path.join(os.environ['QWEN4_R6_TILE_DESC_DIR'],'r6safe.so'))
lib.invoke.argtypes=[ctypes.c_void_p]*8+[ctypes.c_uint32]
lib.invoke.restype=None

def dispatch(x,ids,**kwargs):
    t=x.shape[0]
    assert 0<t<=8192 and x.shape==(t,2048) and x.is_contiguous() and x.dtype==torch.bfloat16
    assert ids.shape==(t,8) and ids.is_contiguous() and ids.dtype==torch.int32
    assert x.device==ids.device and x.device.type=='npu' and x.device.index==torch.npu.current_device()
    hist=ids.new_empty((48,256))
    idx=ids.new_empty(8*t)
    cnt=ids.new_empty(1792,dtype=torch.int64)
    y=x.new_empty((8*t,2048),dtype=torch.int8)
    s=x.new_empty(8*t,dtype=torch.float32)
    assert idx.dtype==torch.int32 and idx.is_contiguous() and idx.numel()==8*t
    lib.invoke(torch.npu.current_stream().npu_stream,ids.data_ptr(),hist.data_ptr(),cnt.data_ptr(),x.data_ptr(),idx.data_ptr(),y.data_ptr(),s.data_ptr(),t)
    plain=cnt[1536:]
    plain._r6_tagged=cnt[:256]
    return y,idx,plain,s
