# `torch.save()` silently writes unloadable files for non-divisible `TypedStorage`

## Facts

In torch `2.13.0+git3369fa2` (Python `3.12.3`):

1. `torch.save()` writes the storage of a tensor through a legacy `TypedStorage` for the 17 dtypes of
   `_dtype_to_storage_type_map()`
   ([storage.py:561-586](/venv/lib/python3.12/site-packages/torch/storage.py#L561-L586),
   [_tensor.py:505-517](/venv/lib/python3.12/site-packages/torch/_tensor.py#L505-L517)): `float64`, `float32`,
   `float16`, `bfloat16`, `int64`, `int32`, `int16`, `int8`, `uint8`, `bool`, `complex128`, `complex64`, `qint8`,
   `qint32`, `quint8`, `quint4x2` and `quint2x4`. It writes the 15 dtypes of `_new_dtypes()`
   ([storage.py:539-558](/venv/lib/python3.12/site-packages/torch/storage.py#L539-L558)) as an `UntypedStorage`.
2. `TypedStorage._size()` computes `self._untyped_storage.nbytes() // self._element_size()`
   ([storage.py:1231-1234](/venv/lib/python3.12/site-packages/torch/storage.py#L1231-L1234)), whereas
   `_save()` writes `storage.nbytes()` bytes to the zip record
   ([serialization.py:1206-1214](/venv/lib/python3.12/site-packages/torch/serialization.py#L1206-L1214),
   [serialization.py:1286-1305](/venv/lib/python3.12/site-packages/torch/serialization.py#L1286-L1305)).
3. For a legacy dtype, when `storage.nbytes() % tensor.element_size() != 0`, `torch.save()` succeeds without error,
   and `torch.load()` later raises `RuntimeError: record size (...) does not match expected size (...)`. All 9
   non-quantized legacy dtypes with an element size above 1 (`float64`, `float32`, `float16`, `bfloat16`, `int64`,
   `int32`, `int16`, `complex128`, `complex64`) behave so.
4. For the dtypes of `_new_dtypes()` with an element size above 1 (`bits16`, `complex32`, `uint16`, `uint32`,
   `uint64`), the same case saves and loads correctly: the loaded tensor has the same dtype, shape and bytes, and the
   loaded storage keeps all bytes.
5. Boundaries: a dtype with the element size 1 cannot have the problem, because `nbytes % 1` is always 0. The quantized
   legacy dtypes (for example `qint32` with the element size 4) were not probed. Probed on the CPU only.

## Consequences

1. `save_inputs()` cannot rely on `torch.save()` to reject tensors of the legacy dtypes of fact 3 whose storage size
   is not divisible by `element_size()`; it must check `t.untyped_storage().nbytes() % t.element_size() != 0`
   explicitly (raising `UnsupportedData`) so the call gets `UNSUPPORTED` in `phase=run` rather than
   `FIDELITY_READ_FAILED` or `REPLAY_READ_FAILED` in `phase=replay`. A check that also covers the dtypes of
   `_new_dtypes()` rejects tensors that save and load correctly.
2. `save_outputs()` (which only needs dtype, sizes, and values under FD30.2) must clone/compact such tensors onto an
   exact-sized storage before `torch.save()`.

## How the facts were established

1. Facts 1 and 2: source inspection of the files of torch in `/venv` on 2026-12-09; `_dtype_to_storage_type_map()`
   was read on 2026-12-10.
2. Fact 3 for `float32`: CPU probe on 2026-12-09 with `/venv/bin/python` (Python `3.12.3`, torch
   `2.13.0+git3369fa2`) on a `float32` view of the first 8 bytes of a 10-byte `uint8` storage
   ([save-nondivisible-storage_code.md](save-nondivisible-storage_code.md), section 1). `torch.save()` succeeded, and
   `torch.load(buf, weights_only=False)` raised
   `RuntimeError: record size (10 bytes) does not match expected size (8 bytes = 8 elements * 1 bytes/element) for dtype Byte`.
3. Facts 3 and 4 for all dtypes: CPU probe on 2026-12-10 with the same Python and torch
   ([save-nondivisible-storage_code.md](save-nondivisible-storage_code.md), section 2). For each non-quantized dtype
   of both sets with the element size `e > 1`, it made a 2-element tensor on a `uint8` storage of `2·e+1` bytes, and
   then called `torch.save()` and `torch.load()` and compared the dtype, the shape and the bytes.
