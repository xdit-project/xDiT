# Code of wrapper-object-deepcopy.md

Run with `python` from any directory.

```python
import copy, functools, inspect

calls = []

class Wrapper:
    """An attribute wrapper as an object: future_work/attribute_wrapper_copies.md, solution 4.1."""
    def __init__(self, original):
        functools.update_wrapper(self, original)
        self.original = original
    def __call__(self, *args, **kwargs):
        calls.append(args)
        return self.original(*args, **kwargs)
    def __deepcopy__(self, memo):
        return copy.deepcopy(self.original, memo)

class Owner:
    def __init__(self):
        self.step_index = 0
    def step(self, x, y=2):
        self.step_index += 1
        return x

owner = Owner()
vars(owner)["step"] = Wrapper(owner.step)
deep = copy.deepcopy(owner)
deep.step(1)
print("deep:", owner.step_index, deep.step_index, len(calls), deep.step.__self__ is deep)
shallow = copy.copy(owner)
shallow.step(1)
print("shallow:", owner.step_index, shallow.step_index, len(calls), vars(shallow)["step"] is vars(owner)["step"])
print("signature:", inspect.signature(vars(owner)["step"]), "isfunction:", inspect.isfunction(vars(owner)["step"]))
```

Output:

```text
deep: 0 1 0 True
shallow: 1 0 1 True
signature: (x, y=2) isfunction: False
```
