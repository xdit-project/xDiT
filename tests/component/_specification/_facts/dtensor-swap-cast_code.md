# CPU probe, run with `python -B`

```python
import torch as t, torch.distributed as d, torch.multiprocessing as mp, weakref, os
from torch.distributed.tensor.parallel import parallelize_module, ColwiseParallel, RowwiseParallel
from torch.utils._python_dispatch import is_traceable_wrapper_subclass as wrap
def cast(x, dt):
    with t.inference_mode(x.is_inference()):
        c = x.to(dt)
        if isinstance(x, t.nn.Parameter): c = t.nn.Parameter(c, requires_grad=x.requires_grad)
        for k, v in vars(x).items():
            if k not in vars(c): setattr(c, k, v)
        t.utils.swap_tensors(x, c)
class M(t.nn.Module):
    def __init__(s):
        super().__init__(); s.a=t.nn.Linear(4,8,bias=False,dtype=t.bfloat16); s.b=t.nn.Linear(8,4,bias=False,dtype=t.bfloat16)
    def forward(s,x): return s.b(s.a(x))
def run(r,n):
    os.environ.update(MASTER_ADDR='127.0.0.1',MASTER_PORT='29533')
    d.init_process_group('gloo',rank=r,world_size=n)
    with t.inference_mode():
        mesh=d.init_device_mesh('cpu',(n,)); t.manual_seed(0); m=M(); ref=M(); ref.load_state_dict(m.state_dict()); ref=ref.to(t.float32)
        parallelize_module(m,mesh,{'a':ColwiseParallel(),'b':RowwiseParallel()})
        ws=[m.a.weight,m.b.weight]; ids=[id(w) for w in ws]; ws[0].mark=[1]
        before=[w.to_local().clone() for w in ws]; pl=[w.placements for w in ws]
        for w in ws: cast(w,t.float32)
        x=t.arange(12.).reshape(3,4)
        out=m(x)
        if r==0:
            print('n',n,'wrap',[wrap(w) for w in ws],'plain',wrap(t.ones(1)),wrap(ref.a.weight))
            print('same',ids==[id(m.a.weight),id(m.b.weight)],'mark',m.a.weight.mark,type(m.a.weight).__name__,isinstance(m.a.weight,t.nn.Parameter),m.a.weight.requires_grad)
            print('dtypes',[(w.dtype,w.to_local().dtype,w._spec.tensor_meta.dtype,w.is_inference(),w.placements==p) for w,p in zip(ws,pl)])
            print('values',all(t.equal(w.to_local(),b.float()) for w,b in zip(ws,before)),'forward maxdiff',(out-ref(x)).abs().max().item(),out.dtype)
        m2=M(); parallelize_module(m2,mesh,{'a':ColwiseParallel()}); w=m2.a.weight; q=weakref.ref(w)
        try: cast(w,t.float32); print('no raise')
        except RuntimeError as e:
            if r==0: print('weakref:',e, w.dtype, w.to_local().dtype)
    d.destroy_process_group()
if __name__=='__main__':
    for n in (1,2): mp.spawn(run,(n,),n)
```
