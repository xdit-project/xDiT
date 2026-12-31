# `datetime.strptime()` accepts text that does not have the exact format

## Facts

With Python `3.12.3` and the format `%Y-%m-%dT%H:%M:%SZ`:

1. `strptime()` accepts numbers without leading zeros, for example `2026-1-1T0:0:0Z`.
2. It accepts decimal digits that are not ASCII, for example U+FF12 or U+0665 in place of an ASCII digit.
3. It ignores the letter case of the literal characters: `t` and `z` match `T` and `Z`.
4. It rejects a text with a final `\n` and the second `60` with `ValueError`. A value that is not a `str` raises `TypeError`.
5. `strptime(text, format).strftime(format) == text` is false for each text of facts 1-3 and true for `2026-12-31T23:59:00Z`.
6. On Linux, `strftime("%Y")` writes a year below 1000 without leading zeros. Thus the comparison of fact 5 also rejects `0999-01-01T00:00:00Z`.

## Consequences

1. `strptime()` alone does not validate that a timestamp has a fixed format. The comparison of fact 5 does, for years from 1000.
2. A validator that raises only `ValueError` checks the type `str` first.

## How the facts were established

CPU probe on 2026-12-31 with `/venv/bin/python -I` (Python 3.12.3), which ran `strptime()` and the comparison of fact 5 for one text of each kind.
