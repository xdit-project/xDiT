# A failed `flush()` can leave a part of a line, and `close()` writes the rest again

## Facts

With Python `3.12.3`, for a file of `open(path, "x", encoding="utf-8")` whose `write()` of a line works and whose `flush()` fails because the file cannot grow (the probe uses `RLIMIT_FSIZE`):

1. The file can hold a part of the line, without its `\n`.
2. The file object stays open after the failed `flush()`, and it keeps the rest of the line.
3. `close()` tries to write the rest again. If the file can grow again, the line is complete in the file, although `flush()` raised for it.
4. If `close()` raises, the file object is closed nevertheless (`closed` is `True`).
5. A second `close()` of a closed file object does nothing and raises nothing.

## Consequences

1. A log whose last line has no `\n` can come from a failed write, for example on a full disk, and not only from a killed process.
2. A record whose write raised can be complete in the file after the writer closes it.
3. Code that ends a process after a failed write ignores the errors of `close()`.

## How the facts were established

[CPU probe](failed-flush-partial-line_code.md) on 2026-12-22 with `/venv/bin/python -I` (Python 3.12.3). A full disk was not tested; a `flush()` to `/dev/full` also raises `OSError` (`ENOSPC`) and leaves the file object open.
