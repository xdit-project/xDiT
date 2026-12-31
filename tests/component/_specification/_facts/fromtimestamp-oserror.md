# `datetime.fromtimestamp()` raises three exception types for a time that is out of range

## Facts

With Python `3.12.3` on Linux x86-64, `datetime.fromtimestamp(s, timezone.utc)` for an integer `s`:

1. `ValueError` (`year ... is out of range`) for `s` from 253402300800 to 67768036191676799.
2. `OSError` (`[Errno 75] Value too large for defined data type`) for `s` from 67768036191676800 (about 6.8e16) to 2^63 - 1, and for `-10**17`.
3. `OverflowError` (`timestamp out of range for platform time_t`) for `s` from 2^63.

For nanoseconds that are divided by 1e9, fact 2 applies to values from about 6.8e25. Thus a parser that adds the integer of a fraction with too many digits to the nanoseconds of a timestamp gets `OSError` only for some fractions with 26 to 28 digits. A fraction with 100 digits gives `OverflowError`.

## Consequences

1. Code that promises only `ValueError` for a damaged time value also converts `OSError` and `OverflowError`, or checks the number of digits before the conversion.
2. An `OSError` that escapes from a parser looks like an I/O error of the file to a caller that separates I/O errors from damaged content.
3. A test with one very large value covers only `OverflowError`.

## How the facts were established

CPU probe on 2026-12-31 with `/venv/bin/python` (Python 3.12.3), which called `fromtimestamp()` with the limits above, and which read rank logs whose `timestamp` had fractions of 10 to 100 digits. For the other time functions: [nanosecond-time-values.md](nanosecond-time-values.md).
