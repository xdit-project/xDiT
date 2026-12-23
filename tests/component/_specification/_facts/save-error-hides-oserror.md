# A `torch.save()` that cannot write can raise "unexpected pos", not the `OSError`

## Facts

With torch `2.13.0+git3369fa2`, for `torch.save(obj, file)` with a file object whose `write()` raises `OSError` (the file cannot grow):

1. If a write inside the archive fails after the first bytes, `torch.save()` raises `RuntimeError: [enforce fail at inline_container.cc:672] . unexpected pos <n> vs <m>`. The text names neither the disk nor the `errno`. The `OSError` is the `__context__` of this exception, so `traceback.format_exception()` shows it.
2. If the very first write fails, or if the file object buffers the whole archive and only the final `flush()` fails (a small archive), `torch.save()` raises the `OSError` itself.
3. The process continues: the writer does not end it when the failure repeats during the cleanup.
4. After the failure, the file can be closed and unlinked, and no file is left.
5. An object that pickle rejects gives the `PicklingError` itself, without another exception over it.
6. If the file object of `open()` still buffers data after the failure, its close writes again and raises too. A `with file:` around `torch.save()` then raises the `OSError` of the close, with the exceptions of item: facts 1-2 as its context. Without buffered data, the exception of `torch.save()` leaves the `with`.

## Consequences

1. `except OSError` can miss a full disk, directly around `torch.save()` and also around the `with file:`. Which exception arrives depends on the size of the archive and on the free space.
2. A log of a failed save that has only the type and the message hides the cause. It needs the formatted traceback, or the `__context__`.
3. A handler that removes the partial file catches each exception, not only `OSError`.

## How the facts were established

CPU probes on 2026-12-23, Python 3.12.3 ([save-error-hides-oserror_code.md](save-error-hides-oserror_code.md)): a file object that raises `ENOSPC` above a limit, and a real file with `RLIMIT_FSIZE` (item: facts 1-4, 6). A full disk was not tested.

[`_open_zipfile_writer_buffer.__exit__()`](/venv/lib/python3.12/site-packages/torch/serialization.py#L853-L855) finishes the archive also after an error. This write is at another position than the writer expects, so [`ostream_write_func()`](/app/_my_src/pytorch/caffe2/serialize/inline_container.cc#L665-L672) raises over the first exception. [`writeEndOfFile()`](/app/_my_src/pytorch/caffe2/serialize/inline_container.cc#L828-L843) marks the writer as finalized also after an error, so its destructor does not raise again.
