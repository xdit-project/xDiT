# Tensor and storage lifetimes after an input copy or failed save

## Facts

1. A call of `rebuild_inputs()` that replaced one float32 tensor with a float64 tensor kept both alive after the caller dropped the result. Both weak references cleared on cyclic garbage collection.
2. A call of `save_inputs()` with float32 and int32 views of one storage raised a mixed-dtype error. The tensor died on return from the probe function, but its storage survived until cyclic collection. In the successful single-tensor control both died on return.

## Consequences

1. A recursive local function can keep the entire copy memo alive after a cast. Preserve originals during traversal to prevent [identifier reuse](temporary-id-reuse-memo.md), then break the cycle on every exit.
2. A dead tensor weak reference alone cannot establish storage release after a pickling error. This can happen even when the handler discards the exception.

## How the facts were established

[CPU probe](input-lifetime_code.md) on 2026-12-29 in `tests/component/` with CPython 3.12.3 and torch `2.13.0+git3369fa2`, in inference mode, at xDiT `02a62fc7ab9174f61c4740cad16f64128e702485`. The pairs before explicit collection were `[True, True]`, `[False, False]`, `[False, True]` in test order. Each pair was `[False, False]` after collection. The probe measured object lifetime on CPU only. It did not measure allocator behavior, GPU memory or the frequency of collection in a rank.

1. In [data_files.py](../../harness/data_files.py#L354-L371), the nested function refers to itself through its closure. The same closure holds the memo with both original and replacement objects.
2. [The torch serializer](/venv/lib/python3.12/site-packages/torch/serialization.py#L1215-L1256) stores the first storage in `serialized_storages`. The local pickler class refers to the function that uses that dictionary. The mixed-dtype error during `pickler.dump(obj)` skips `del persistent_id`.
