# Nanosecond clock values as floats, text and `datetime`

## Facts

With Python `3.12.3`:

1. A `float` in seconds made from a nanosecond clock value loses 1 ns steps when the value is large. For clock values about 60 days above zero, `(n + 1) / 1e9 - n / 1e9` is up to 1.9e-9 and never 0. For values about 120 days above zero, it is 0 for half of the values and 3.7e-9 at most. `((n + 1) - n) / 1e9` is always `1e-09`.
2. For an integer difference `d` below 2^51 ns (26 days), `round(json.loads(json.dumps(d / 1e9)) * 1e9) == d` holds for 300000 random values in each of the ranges 1 hour, 1 day and 26 days. Below 2^52 ns, 1.6 % of the random values do not make this round trip.
3. `datetime + timedelta(seconds=s)` raises `OverflowError`, which is not a `ValueError`, if the result is outside the range of `datetime`, for example for the finite values `1e300`, `1e15` and `3e11`. `datetime.fromtimestamp(s, timezone.utc)` raises `OverflowError` for `1e300` and `ValueError` for `1e15` and `3e11`.
4. `strptime()` with `%f` rejects a fraction with 9 digits. `datetime.fromisoformat()` accepts `2026-12-31T10:00:00.123456789Z` and drops the last three digits. It also accepts other forms, for example `20261231T100000.123456789Z`, a space for `T`, a comma for the point, `+00:00` for `Z`, and fractions with 2 or 13 digits.

## Consequences

1. Code that needs the native resolution of the clock subtracts integers and converts only the difference.
2. A test of the resolution compares the exact value, for example `1e-09`, and not only that the difference is above 0: a conversion before the subtraction also gives values above 0.
3. A function that promises `ValueError` for a damaged time value also converts `OverflowError`. A finite check of the value is not sufficient.
4. A validator of a text with nanoseconds cannot use `strptime()` with `%f`, and `fromisoformat()` alone does not validate the format and loses the nanoseconds.

## How the facts were established

CPU probe on 2026-12-31 with `/venv/bin/python -I` (Python 3.12.3): [nanosecond-time-values_code.md](nanosecond-time-values_code.md). For `strptime()` with a format without a fraction: [strptime-accepts-other-forms.md](strptime-accepts-other-forms.md).
