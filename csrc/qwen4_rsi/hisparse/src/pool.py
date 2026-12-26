import ctypes as C, os, torch, torch_npu
N=torch.npu
def setup():
    assert os.environ['ASCEND_RT_VISIBLE_DEVICES']=='0,1'
    N.set_device(int(os.environ.get('DIE','0')))
    assert N.device_count()==2
    torch.empty(1,device='npu')
class Pool:
    def __init__(self,n):
        self.owner=torch.empty(n+4095,dtype=torch.uint8)
        self.data=self.owner.narrow(0,(-self.owner.data_ptr())%4096,n)
        self.data.zero_()
        self.dev=N.current_device()
        acl=self.acl=C.CDLL("libascendcl.so")
        cap=C.c_int()
        rc=acl.aclrtHostMemMapCapabilities(self.dev,3,C.byref(cap))
        print('AIV capability',self.dev,rc,cap.value,flush=True)
        assert not rc and cap.value
        p=C.c_void_p()
        rc=acl.aclrtHostRegister(C.c_void_p(self.data.data_ptr()),C.c_uint64(n),0,C.byref(p))
        print('registered',n,rc,bool(p.value),flush=True)
        if rc or not p.value: raise RuntimeError(rc)
        self.ptr=p.value
    def close(self):
        assert self.dev==N.current_device()
        N.synchronize()
        rc=self.acl.aclrtHostUnregister(C.c_void_p(self.data.data_ptr()))
        if rc: raise RuntimeError(rc)
        self.ptr=None
if __name__=='__main__':
    setup()
    Pool(4096*256).close()
    print('closed')
