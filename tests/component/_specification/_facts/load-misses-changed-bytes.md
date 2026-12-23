# `torch.load()` does not detect changed bytes in a storage

## Facts

In torch `2.13.0+git3369fa2`, for a file of `torch.save()` in the zip format, loaded with `weights_only=False`:

1. If one byte in the data of a storage changes, `torch.load()` returns the tensor with the changed value and raises
   nothing.
2. A file that was cut to half of its size raises `ValueError` (a negative seek value), an empty file raises `EOFError`,
   and a text file raises `pickle.UnpicklingError`.
3. Each case was one observation with one file from a `BytesIO`. Other cut positions can raise other types.

## Consequences

1. A successful read does not show that the values in the file are those that were saved.
2. Code that must handle each broken file catches `Exception`, because the type depends on the damage.
3. A test of a "corrupt file" uses a cut or an empty file, not a changed byte in a tensor.

## How the facts were established

CPU probe on 2026-12-23, Python 3.12.3, torch 2.13.0+git3369fa2
([load-misses-changed-bytes_code.md](load-misses-changed-bytes_code.md)).
