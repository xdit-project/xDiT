# YAML values that strict JSON rejects or changes

## Facts

With Python `3.12.3` and PyYAML `6.0.3`, `yaml.safe_load()` of a document of the form `v: <value>` gives these values,
and `json.dumps(value, allow_nan=False)` with a `json.loads()` of its result gives these results:

1. Unquoted, untagged ISO dates and timestamps (`2024-01-01`, `2024-01-01 10:00:00`) give `datetime.date` and
   `datetime.datetime`. `json.dumps()` raises `TypeError` ("Object of type date is not JSON serializable").
2. Untagged `.inf` and `.nan` give `float` values; `json.dumps(..., allow_nan=False)` raises `ValueError`.
3. The tags `!!binary` and `!!set` give `bytes` and `set`; `json.dumps()` raises `TypeError`.
4. The tags `!!omap` and `!!pairs` give a `list` of `tuple` pairs. `json.dumps()` accepts them, and the decoded value
   is a list of lists, which is not equal to the original.
5. Mapping keys that YAML resolves to `int`, `None` or `bool` (`{1: a}`, `{null: a}`, `{yes: a}`) give non-`str` keys.
   `json.dumps()` silently converts them to the strings `"1"`, `"null"` and `"true"`, so the decoded mapping is not
   equal to the original.
6. YAML 1.1 forms such as `1:30` (sexagesimal, `90`) and `0x1F` (`31`) give `int` values that survive the round trip.
7. The probe covers only `SafeLoader` and these values.

## Consequences

1. A field of a YAML file that code passes to strict JSON without a type check can fail at encode time (dates,
   tagged `bytes`/`set`), long after the read.
2. A check that YAML data survives a strict-JSON round trip unchanged must reject dates, `bytes`, `set`, tuples,
   non-finite floats and non-`str` mapping keys, not only rely on `json.dumps()` errors.

## How the facts were established

[CPU probe](yaml-values-strict-json_code.md) on 2026-12-17 with `python -I` (Python 3.12.3, PyYAML 6.0.3), using
strings only.
