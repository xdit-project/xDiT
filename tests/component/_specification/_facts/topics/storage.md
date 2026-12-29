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

## leaf-types-save-round-trip.md

`torch.save()`/`torch.load()` keep the class, value and identity of images, generators, NumPy values, enums and dataclasses, but reject `torch.memory_format` and lambdas.

1. The permitted types of a data file are a decision of scope, not of serialization.
2. The load does not run `__post_init__()`; a rebuild with `cls(**fields)` does.
3. A generator of a CUDA device loads on its saved device index.

## save-payload-boundaries.md

Mixed unsigned views can save together. Scalar identity and dataclass state can be lost, while image and mapping state can hide tensors.

1. Mixed-dtype errors depend on storage pointers and serialized dtypes, not tensor pointers or tensor dtypes alone.
2. Repeated numbers and the empty tuple need explicit identity rules.
3. Casts can miss tensors in PIL metadata and `OrderedDict` attributes.
4. Frozen slotted dataclasses can lose inherited dictionary entries.
5. A loaded default generator can split one random stream into two.
6. A big-endian PIL image can fail conversion to a tensor.

## dataclass-copy-attributes.md

`torch.save()` keeps dataclass attributes that are not fields; a copy with `cls(**fields)` raises for some classes and silently loses attributes for others.

1. A walk over the fields only misses tensors that the file holds.
2. `object.__new__()` with a copy of each attribute works without the constructor.
3. The copy converts values that `__post_init__()` computed and does not compute them again.

## dataclass-shallow-copy.md

`copy.copy()` of a dataclass keeps an attribute of a hand-written `__slots__` where `torch.save()` keeps it; `object.__new__()` with the attribute list loses it.

1. A copy that starts with `copy.copy()` fails or loses an attribute only where the file does too.
2. A tensor in such an attribute stays the original object, not cast or cloned.

## load-misses-changed-bytes.md

`torch.load()` returns wrong values without an error when bytes of a storage changed in the file; cut files raise various exception types.

1. A successful read does not prove that the values are the saved ones.
2. A reader that must survive each broken file catches `Exception`.
3. A test of a corrupt file cuts the file.

## cuda-save-load-cross-process.md

Inputs on CUDA, also a `torch.Generator`, saved by one process, load in another with layout, sharing and identity, and tested replays are bitwise equal.

1. Generators and PIL images need no save or load code of their own.
2. The reading rank needs the same device index as the writing rank.
3. A cast that converts whole storages keeps strides, offsets and sharing.
4. Random-number states of a wrong size raise when torch sets them.

## save-implicit-state.md

A saved dataclass can refer to live data. Rebuilding it can change values. Empty views can lose storage sharing, and equal boolean tensors can differ in bytes.

1. A readable field need not be saved with its instance or retain its tensor aliases.
2. `object.__setattr__()` can run a field setter again.
3. Zero-pointer storages can bypass the mixed-dtype error and lose sharing even for equal dtypes.
4. PIL mode `1` can give true bytes of 255 instead of 1 in a tensor.

## save-error-hides-oserror.md

On a full disk, `torch.save()` to a file object can raise `RuntimeError` "unexpected pos", with the `OSError` only as its context.

1. `except OSError` can miss a failed write, depending on the archive size and the free space.
2. A useful report of a failed save has the traceback, not only the message.
3. The process survives, and the partial file can be removed.
4. The close of the file can raise again and replace the first exception.

## input-lifetime.md

A copy by a recursive nested function retained both tensors, and a failed mixed-dtype save retained storage after the tensor died, until cyclic garbage collection.

1. A recursive closure can retain the copy memo after a cast. A module-level function does not.
2. Storage lifetime after a pickling error needs a separate weak reference.

## failed-save-storage-cycle.md

If pickle raises inside `torch.save()`, storages that it already reached stay alive until garbage collection. After the tested write error, they do not.

1. A mixed-dtype check before the save does not remove every cause.
2. An unpicklable object after a tensor retains the storage of the tensor.
3. For GPU tensors, the retained storage is probably device memory, which no probe measured.

## numpy-scalar-weights-only.md

A forced weights-only load rejects a valid outputs file that holds a `numpy.float64`.

1. A test of the forced mode needs no injected error for the outputs reader.
2. Round-trip tests with NumPy scalars fail if the caller of pytest sets the variable.
