# A copy memo keyed by `id()` must keep the original objects alive

## Facts

1. A field with a getter returned a new list `[tensor, n]` for each read, with a different `n` for each of four dataclass instances in one list. A recursive copy with a memo `id(original) -> copy` gave the second list to later instances: the values of `n` in the copies were `0, 1, 0, 1`, without an error.
2. The same copy with a memo `id(original) -> (original, copy)` gave `0, 1, 2, 3`.

## Consequences

1. CPython frees a temporary object after its container was copied, and gives its `id()` to a later object. The memo then returns the copy of another object.
2. A memo or a set of `id()` values needs a reference to each original. Objects that the inputs themselves hold need none.
3. A test can show the defect with a few instances of such a class.

## How the facts were established

CPU probe on 2026-12-23, CPython 3.12.3, torch 2.13.0+git3369fa2, with `rebuild_inputs()` of [data_files.py](../../harness/data_files.py) and with a copy of it without the reference ([temporary-id-reuse-memo_code.md](temporary-id-reuse-memo_code.md)). The reuse depends on the allocator of CPython, so its pattern can differ in other programs.
