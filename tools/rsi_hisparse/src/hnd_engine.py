from pool import *
from pathlib import Path
import os as _os_hnd
D,H,T=16384,int(_os_hnd.getenv('S42_HOT','4096')),2048
L=H+16
lib=C.CDLL(str(Path(__file__).resolve().parents[1]/'lib/hnd.so'))
for f,n in [(lib.resolve,4),(lib.gather,5)]:
    f.restype=None
    f.argtypes=[C.c_void_p,C.POINTER(C.c_void_p)]+[C.c_int]*n
def empty(b):
    a=torch.zeros(b,D+3*L,dtype=torch.int16)
    a[:,D:D+L]=-1
    z=torch.arange(H+1)
    a[:,D+L:D+L+H+1]=(z-1)%(H+1)
    a[:,D+2*L:D+2*L+H+1]=(z+1)%(H+1)
    return a
class Engine:
    # One immutable host mirror + one private mutable request bank per layer.
    def __init__(self,b,g=4,r=16384,d=D,stride=4224,banks=2,parts=1,nz=True):
        assert 1<=b<=64 and g in (1,4) and 0<d<=D and r%32==0 and 0<=r and r+d<=32768
        assert banks in (1,2,4,6,8) and 1<=parts<=48 and stride in (4128,4224)
        assert not nz or stride==4224
        self.b,self.g,self.r,self.d=b,g,r,d
        self.stride,self.banks,self.parts,self.nz=stride,banks,parts,nz
        self.pool=Pool((b*d*stride+4095)//4096*4096)
        self.host=self.pool.data[:b*d*stride].view(-1,stride)
        self.keys=torch.full((b,g,512),-1,dtype=torch.int32,device='npu')
        self.state=empty(b).npu()
        self.ids=torch.empty_like(self.keys)
        self.plan=torch.empty((b,T,2),dtype=torch.int32,device='npu')
        self.count=torch.zeros((b,8),dtype=torch.int32,device='npu')
        self.hot=torch.empty(b*H*4128,dtype=torch.uint8,device='npu')
        self.args=(C.c_void_p*7)(self.keys.data_ptr(),self.state.data_ptr(),self.ids.data_ptr(),
            self.plan.data_ptr(),self.count.data_ptr(),self.pool.ptr,self.hot.data_ptr())
    def resolve(self):
        lib.resolve(N.current_stream().npu_stream,self.args,self.b,self.g,self.r,self.d)
    def gather(self):
        lib.gather(N.current_stream().npu_stream,self.args,self.b,self.stride,self.banks,self.parts,int(self.nz))
    def views(self):
        assert self.nz
        k,v,s=self.hot.split([self.b*H*2048,self.b*H*2048,self.b*H*32])
        return k.view(-1,2,128,256),v.view(-1,2,128,256),s.view(torch.float32).view(-1,2,128)
    def capture(self):
        graph=N.NPUGraph()
        with N.graph(graph,stream=N.current_stream()):
            self.resolve()
            self.gather()
        return graph
