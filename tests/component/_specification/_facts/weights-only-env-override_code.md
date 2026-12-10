# Code of the experiment of [weights-only-env-override.md](weights-only-env-override.md)

```python
import io, dataclasses, torch
def rt(obj):
    b = io.BytesIO(); torch.save(obj, b); b.seek(0)
    try: torch.load(b, weights_only=True); return "loads"
    except Exception as e: return f"FAIL {type(e).__name__}"
x = torch.zeros(4, 4)
rt({"args": (x[1:], x.t()), "kwargs": {"n": 3, "s": "a", "f": 1.5, "z": None},
    "rng": torch.get_rng_state(), "ptrs": {"args[0]": 123}})   # loads
rt({"args": (torch.Generator(),), "kwargs": {}})                # FAIL UnpicklingError
@dataclasses.dataclass
class D: a: torch.Tensor
rt({"args": (D(x),), "kwargs": {}})                             # FAIL UnpicklingError
```
