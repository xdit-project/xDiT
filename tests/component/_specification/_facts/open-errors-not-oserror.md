# `open()` can raise errors that are not `OSError`

## Facts

With Python `3.12.3` on Linux with the file-system encoding `utf-8`:

1. `open()` raises `ValueError` for a path with a NUL character.
2. `open()` raises `UnicodeEncodeError`, a subclass of `ValueError`, for a path with a lone surrogate outside U+DC80-U+DCFF, for example `"\ud800"`.
3. A lone surrogate of `surrogateescape`, for example `"caf\udce9"`, opens without an error.
4. `os.path.isabs()` returns `True` for the absolute paths of facts 1-3, so it does not find these characters.
5. JSON text can hold both characters as the escapes `\u0000` and `\ud800`.

## Consequences

1. Code that turns each error of `open()` into a message catches `OSError` and `ValueError`.
2. A check with `os.path.isabs()` does not guarantee that `open()` accepts the path.

## How the facts were established

[CPU probe](open-errors-not-oserror_code.md) on 2026-12-22 with `/venv/bin/python -I` (Python 3.12.3). Fact 5 follows from the JSON string escapes that `json.loads()` decodes.
