# A wrapper object with `__deepcopy__` keeps deep copies of the owner free of the wrapper

## Facts

1. Let the attribute wrapper be an instance of a callable class, made with `functools.update_wrapper(wrapper,
   original)`, whose `__deepcopy__(self, memo)` returns `copy.deepcopy(self.original, memo)`, and let it be stored in
   `vars(owner)` with a bound method of `owner` as the original value. Then the attribute of `copy.deepcopy(owner)` is
   a bound method of the copy: a call runs on the copy and does not run the wrapper. The reason: `copy.deepcopy()`
   records the copy of the owner in `memo` before it copies the instance dictionary, and it copies a bound method as
   a new bound method of the copy of its `__self__`.
2. The attribute of `copy.copy(owner)` is the same wrapper object, so a call runs the wrapper and runs on the original
   owner.
3. `inspect.signature(wrapper)` gives the signature of the original value, through the `__wrapped__` attribute that
   `functools.update_wrapper()` sets, and `inspect.isfunction(wrapper)` is false.

Limits: the probe used a plain class with a step counter as the owner and a bound method as the original value; a
plain function as the original value and diffusers schedulers were not run. If the function of the bound method has an
explicit `__signature__`, `functools.update_wrapper()` copies it into the instance dictionary of the wrapper, and
`inspect.signature(wrapper)` then gives the signature with `self`, for example `(self, x)` instead of `(x)`; without
that copied `__signature__`, it gives `(x)` ([wraps-metadata-pitfalls.md](wraps-metadata-pitfalls.md): facts 2-3;
probe of the same day).

## Consequences

1. Solution 4.1 of [attribute_wrapper_copies.md](../future_work/attribute_wrapper_copies.md) removes the effect of deep
   copies of the owner and keeps `inspect.signature()` of the attribute, if the wrapper leaves out a `__signature__`
   that `functools.update_wrapper()` copies from the function of a bound method.
2. Code that tests the attribute with `inspect.isfunction()` takes another branch with such a wrapper.
3. Shallow copies of the owner still run the wrapper on the original owner.

## How the facts were established

Experiment on 2026-12-18, Python 3.12.3. The script stores the wrapper object of item: fact 1 as `step` in `vars(owner)`,
where `step` increments `owner.step_index`, calls `step` of `copy.deepcopy(owner)` and then of `copy.copy(owner)`, and
prints the step indexes of the original and the copy, the number of wrapper calls, and the results of
`inspect.signature()` and `inspect.isfunction()`. Output: deep copy `0 1 0 True` (original index, copy index, wrapper
calls, `deep.step.__self__ is deep`); shallow copy `1 0 1 True` (the last value: the copy holds the same wrapper);
signature `(x, y=2)`, `isfunction` false. The code is in
[wrapper-object-deepcopy_code.md](wrapper-object-deepcopy_code.md).
