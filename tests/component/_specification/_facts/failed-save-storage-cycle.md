# Which failures of `torch.save()` keep storages alive

## Facts

1. If pickle raises inside `torch.save()`, the storages that the serializer reached before the error stay alive until cyclic garbage collection, although the tensor objects die. An input `(tensor, x)`, where `x` is an instance of a local dataclass that pickle rejects, kept the storage of `tensor`. The mixed-dtype error in [input-lifetime.md](input-lifetime.md) is another case of the same mechanism.
2. In the order `(x, tensor)`, the error came before the serializer reached the tensor, and the storage died with the tensor.
3. If a write of the archive raises `OSError`, the storage also dies with the tensor.

## Consequences

1. A check for mixed dtypes before the save does not remove every cause of the retention. An object that pickle rejects gives it too.
2. A failed write, for example on a full disk, does not give it.
3. The serializer collects the original storages, before it copies one to the CPU. For a tensor on a GPU, the retained storage is thus in device memory. This comes from reading the source only.

## How the facts were established

[CPU probe](failed-save-storage-cycle_code.md) on 2026-12-29 with CPython 3.12.3 and torch `2.13.0+git3369fa2`, in inference mode, with garbage collection disabled. The write error came from a file object whose `write()` always raises, so a failure late in the archive was not tested. No GPU memory was measured.

[The serializer](/venv/lib/python3.12/site-packages/torch/serialization.py#L1205-L1256) puts each storage into `serialized_storages`, which the local function `persistent_id` uses. `del persistent_id` breaks the cycle directly after `pickler.dump(obj)`. An exception of `dump()` skips it. The writes of the archive come after it.
