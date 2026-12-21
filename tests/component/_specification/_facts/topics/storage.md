# Save, load and compute metrics

## weights-only-env-override.md

A true `TORCH_FORCE_WEIGHTS_ONLY_LOAD` makes `torch.load(weights_only=False)` fail for files with types unknown to the weights-only unpickler, without naming the variable.

1. Code reading its own pickled files checks the variable early or names it on failure.
2. A test of this behavior needs a file with a rejected type.

## save-nondivisible-storage.md

For legacy-storage dtypes, a tensor whose storage size is not a multiple of its element size saves, but its file fails to load.

1. A save of such tensors needs its own storage-size check, limited to legacy dtypes.
2. Outputs that need only values get a storage of exact size before the save.

## save-compare-type-pitfalls.md

`torch.save()` keeps the Python attributes and `requires_grad` of a tensor, `float4` and `bits*` tensors cannot be cast to `float64`, and `numpy.float64` is a `float`.

1. A type check of saved data misses objects in tensor attributes.
2. `float64` metrics reject or separately handle `float4_e2m1fn_x2` and `bits*` tensors.
3. A bitwise float comparison tests `isinstance(a, float)`, so `numpy.float64` compares bitwise.
