# CPU probe for dict-key-equality.md

Run with `python -B` from `xDiT/tests/component/`.

```python
from types import SimpleNamespace as NS
from harness.call_tracking import resolve_paths

def owner_with_key(base, hit):
    class Owner(base):
        runs = 0
        def __hash__(self):
            return hash("fn")
        def __eq__(self, other):
            Owner.runs += 1
            return isinstance(other, str) and Owner.runs == hit
        def method(self):
            return "method"
    return Owner()

for base, hit in [(base, hit) for base in (object, str) for hit in range(1, 6)]:
    owner = owner_with_key(base, hit)
    original = lambda: "original"
    vars(owner)[owner] = original
    type(owner).runs = 0
    try:
        errors = resolve_paths(NS(holder=NS(fn=owner.method)), ["holder.fn"]).errors
        outcome = "path error" if "holder.fn" in errors else "no error"
    except RuntimeError:
        outcome = "undo exception"
    values = list(vars(owner).values())
    print(base.__name__, hit, outcome, "unchanged" if len(values) == 1 and values[0] is original else "changed", len(values))
```
