# Code of temporary-id-reuse-memo.md

See [temporary-id-reuse-memo.md](temporary-id-reuse-memo.md). The argument is the directory that holds the package `harness`. For item: fact 1 there, the memo entry `(value, new)` of `rebuild_inputs()` was `(None, new)`.

```python
import sys,dataclasses,torch
sys.path.insert(0,sys.argv[1]); import harness.data_files as d
class Temp:
    def __get__(s,o,c=None):
        if o is None: raise AttributeError
        return [torch.zeros(1), o.n]
    def __set__(s,o,v): o.__dict__.setdefault("got",v)
@dataclasses.dataclass
class G:
    n:int
    x:object=dataclasses.field(init=False)
G.x=Temp()
a=[G(i) for i in range(4)]
(n,),_=d.rebuild_inputs((a,),{},lambda t:t+1)
print([g.__dict__["got"][1] for g in n])
```
