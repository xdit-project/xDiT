# Code of `attr-wrapper-own-attributes.md`

Appendix of [attr-wrapper-own-attributes.md](attr-wrapper-own-attributes.md). Started with `PYTHONPATH` set to `xDiT/tests/component/`. The helper `install()` installs the wrapper of the last element first, as [component_paths_5.md](../component_paths_5.md): 5.1.1 says.

```python
import functools, types
from harness import call_tracking as ct
class Handler:
    def __init__(s): s.log=[]
    def counting_on(s): return True
    def start_call(s,e,a,k): s.log.append(e); return ct._NOT_SELECTED
def att(f):
    try: return f()
    except Exception as e: return f"{type(e).__name__}: {e}"
def install(root,path):
    r=ct.resolve_paths(root,[path]); assert not r.errors, r.errors
    h=Handler()
    for e in reversed(r.paths[path]):
        t=e.tracked
        if t is not None: ct._install_attribute_wrapper(t.owner,t.name,t.obj,e.parsed.text,h)
    return h
def make():
    def inner(x): return ("inner",x)
    @functools.wraps(inner)
    def outer(x): return ("outer",x)
    return types.SimpleNamespace(f=outer)
print("before", make().f.__wrapped__(1))
for path in ("f","f.__wrapped__"):
    root=make(); h=install(root,path); print(path, att(lambda:root.f.__wrapped__(1)), h.log)
class Vae:
    def _inner(self,x): return ("decode",x)
    @functools.wraps(_inner)
    def decode(self,x): return ("outer",x)
v=Vae(); print("method before", v.decode.__wrapped__(v,1))
root=types.SimpleNamespace(vae=v); h=install(root,"vae.decode"); print("method after", att(lambda:v.decode.__wrapped__(v,1)), h.log)
root=types.SimpleNamespace(p=functools.partial(max,3)); print("partial before", root.p.args)
h=install(root,"p"); print("partial after", att(lambda:root.p.args), root.p(1), h.log)
```
