# Lone surrogates and line separators in JSON text

## Facts

With Python `3.12.3`:

1. A command-line argument or an environment variable with bytes that are not valid UTF-8 reaches Python as a `str` with lone surrogates (`surrogateescape`), for example `'caf\udce9'`. Such a text can also get into the message of an exception that names a path.
2. `json.dumps(text, ensure_ascii=False)` keeps a lone surrogate without an error. The write of the result to a file with `encoding="utf-8"` then raises `UnicodeEncodeError`.
3. `json.dumps(text)` (`ensure_ascii=True`) writes the surrogate as an escape, for example `\udce9`. The write works, and `json.loads()` gives the same `str`.
4. `json.dumps(text, ensure_ascii=False)` keeps U+2028 and U+0085 unescaped. `str.splitlines()` splits a JSON line at these characters; a split at `\n` does not. With `ensure_ascii=True`, `str.splitlines()` gives one line.

## Consequences

1. With `ensure_ascii=False`, a log writer can fail exactly for the record that describes an error, because the text of the error has a lone surrogate.
2. A reader of JSON Lines that uses `str.splitlines()` is wrong for text written with `ensure_ascii=False`.
3. With `ensure_ascii=True`, a `grep` for text with characters other than ASCII finds nothing.

## How the facts were established

[CPU probe](json-surrogate-writes_code.md) on 2026-12-22 with `python3 -I` (Python 3.12.3).
