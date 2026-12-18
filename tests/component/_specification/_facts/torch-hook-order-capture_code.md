# Code of torch-hook-order-capture.md

Run with `python -I` from any directory; `H` records the calls of the call handler.

```python
import sys, warnings
sys.path.insert(0, "/app/xDiT/tests/component/harness")
import torch
from torch.nn.modules import module as tm
import call_tracking as ct

class H:
    def __init__(self): self.ev = []
    def counting_on(self): return True
    def element_of(self, o): return None
    def start_call(self, e, a, k): self.ev.append(("start", a)); return "tok"
    def end_call(self, t, r, x): self.ev.append(("end", r, type(x).__name__ if x else None))

# 1: a global pre-hook that adds 1
m = torch.nn.Identity(); h = H(); ct._install_hooks(m, "M", h)
g = tm.register_module_forward_pre_hook(lambda mod, args: (args[0] + 1,))
print(m(3), h.ev); g.remove()
# 2: a later forward hook that adds 1
m = torch.nn.Identity(); h = H(); ct._install_hooks(m, "M", h)
m.register_forward_hook(lambda mod, a, out: out + 1)
print(m(3), h.ev)
# 3: a later forward hook that raises
m = torch.nn.Identity(); h = H(); ct._install_hooks(m, "M", h)
def bad(mod, a, out): raise ValueError("late")
m.register_forward_hook(bad)
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    try: m(7)
    except ValueError as e: print(repr(e), h.ev, [str(x.message) for x in w])
# 4: a later prepend=True pre-hook that multiplies by 10
m = torch.nn.Identity(); h = H(); ct._install_hooks(m, "M", h)
m.register_forward_pre_hook(lambda mod, args: (args[0] * 10,), prepend=True)
print(m(3), h.ev)
# 5: a later prepend=True forward hook that adds 1
m = torch.nn.Identity(); h = H(); ct._install_hooks(m, "M", h)
m.register_forward_hook(lambda mod, a, out: out + 1, prepend=True)
print(m(3), h.ev)
# 6: a later prepend=True forward hook that raises
m = torch.nn.Identity(); h = H(); ct._install_hooks(m, "M", h)
m.register_forward_hook(bad, prepend=True)
try: m(7)
except ValueError as e: print(repr(e), h.ev)
# 7: a global pre-hook, then a later prepend=True pre-hook, that raises at m(1)
def failing(mod, args): raise ValueError("pre")
for register in (tm.register_module_forward_pre_hook, None):
    m = torch.nn.Identity(); h = H(); ct._install_hooks(m, "M", h)
    g = register(failing) if register else m.register_forward_pre_hook(failing, prepend=True)
    try: m(1)
    except ValueError as e: print(repr(e), h.ev)
    g.remove(); print(m(2), h.ev)
```

Output:

```text
4 [('start', (4,)), ('end', 4, None)]
4 [('start', (3,)), ('end', 3, None)]
ValueError('late') [('start', (7,)), ('end', 7, None)] []
30 [('start', (30,)), ('end', 30, None)]
4 [('start', (3,)), ('end', 4, None)]
ValueError('late') [('start', (7,)), ('end', None, 'ValueError')]
ValueError('pre') []
2 [('start', (2,)), ('end', 2, None)]
ValueError('pre') []
2 [('start', (2,)), ('end', 2, None)]
```
