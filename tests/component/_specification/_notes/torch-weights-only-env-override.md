# `TORCH_FORCE_WEIGHTS_ONLY_LOAD` overrides `weights_only=False`

## Fact

1. In torch 2.13, `torch.load()` reads the environment variable `TORCH_FORCE_WEIGHTS_ONLY_LOAD` at each call. If
   `value.lower()` is one of `"1"`, `"y"`, `"yes"` and `"true"`, it sets `weights_only = True`, also when the caller
   passed `weights_only=False`
   ([serialization.py:1479-1494](../../../../../../venv/lib/python3.12/site-packages/torch/serialization.py#L1479-L1494)).
   So `TRUE` and `Y` count as true, and `0` or an empty value do not.
2. If both `TORCH_FORCE_WEIGHTS_ONLY_LOAD` and `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD` have such a value, `torch.load()`
   raises `RuntimeError("Only one of ... should be set, but both were set.")` for every file.
   `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD` alone does not change an explicit `weights_only=True`.
3. With `weights_only=True`, a file with only tensors (also views at a storage offset and transposed views), `int`,
   `str`, `float`, `None`, `dict` and `tuple` values, and a CPU random-number state from `torch.get_rng_state()` loads
   without an error. A file with a `torch.Generator` or with an instance of a dataclass raises
   `pickle.UnpicklingError`. The error message does not name the environment variable.

## How it was established

1. Item 1 and item 2: reading `torch/serialization.py` of torch 2.13.0+git3369fa2 in `/venv`, lines 1479-1494
   (2026-12-09).
2. Item 3: probe on 2026-12-09, torch 2.13.0+git3369fa2, Python 3.12.3, CPU only:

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

## Consequences

1. The data files of the harness (FD30) are read with `weights_only=False`. With the variable set, such reads fail
   only for files that hold types that the weights-only unpickler does not know, so the failure depends on the data
   of the call.
2. User decision 2026-12-09: the launcher fails (TD140) when torch reads the variable as true, and a failed read while
   the variable is set raises an error that names the variable ([instance_a.md](../instance_a.md), sections 7.4.4 and
   7.4.5). The rule of item 1 is copied into `harness/weights_only_env.py`, so the launcher can check it without
   importing torch.
3. A test of this behavior must use a data file with a type that the weights-only unpickler rejects, for example a
   `torch.Generator`. A file with only tensors and built-in values does not fail.
4. Recheck lines 1479-1494 of `serialization.py` after an upgrade of torch.
