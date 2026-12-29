# Tensor and storage lifetimes after an input copy or failed save

## Facts

1. A copy of the inputs by a nested function that calls itself, with the memo `id(original) -> (original, copy)` in its closure, replaced one float32 tensor with a float64 tensor. It kept both alive after the caller dropped the result. Both weak references cleared on cyclic garbage collection. `rebuild_inputs()`, which gives the memo as an argument to a recursive function of the module, kept neither alive.
2. A call of `save_inputs()` with float32 and int32 views of one storage raised a mixed-dtype error. The tensor died on return from the probe function, but its storage survived until cyclic collection. In the successful single-tensor control both died on return.

## Consequences

1. A recursive local function can keep the entire copy memo alive after a cast. Preserve originals during traversal to prevent [identifier reuse](temporary-id-reuse-memo.md), and give the memo to a function that is not in a closure. A clear of the memo alone leaves the cycle, which then still holds the other objects of the closure, for example a callback.
2. A dead tensor weak reference alone cannot establish storage release after a pickling error. This can happen even when the handler discards the exception.

## How the facts were established

[CPU probe](input-lifetime_code.md) on 2026-12-29 in `tests/component/` with CPython 3.12.3 and torch `2.13.0+git3369fa2`, in inference mode, with the current `rebuild_inputs()` and `save_inputs()`. The pairs before explicit collection were `[True, True]` (nested function), `[False, False]` (`rebuild_inputs()`), `[False, False]` (save), `[False, True]` (failed save) in test order. Each pair was `[False, False]` after collection. The probe measured object lifetime on CPU only. It did not measure allocator behavior, GPU memory or the frequency of collection in a rank.

1. The nested function of the probe refers to itself through its closure. The same closure holds the memo with both original and replacement objects. [`_copy_input()`](../../harness/data_files.py#L361-L387) has no closure.
2. [The torch serializer](/venv/lib/python3.12/site-packages/torch/serialization.py#L1215-L1256) stores the first storage in `serialized_storages`. The local pickler class refers to the function that uses that dictionary. The mixed-dtype error during `pickler.dump(obj)` skips `del persistent_id`.
