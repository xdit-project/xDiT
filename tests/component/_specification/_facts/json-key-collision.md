# Two distinct string keys with one JSON encoding

## Facts

`json.dumps("\U0001f600")` and `json.dumps("\ud83d\ude00")` both returned `"\ud83d\ude00"`. The first input is one Unicode character. The second has two code points, an explicit high and low surrogate. This example is not a lone surrogate from `surrogateescape`.

## Consequences

1. Distinct dictionary keys can produce a JSON object with duplicate keys. A decoder that rejects duplicates cannot read that object.
2. With `json.dumps(key)` inside a path, both keys give the same path. A dictionary from paths to leaves cannot hold both leaves under that path.

## How the facts were established

Ran `print(json.dumps('\U0001f600'),json.dumps('\ud83d\ude00'))` with CPython 3.12.3 on 2026-12-23. The [Python encoder](/usr/lib/python3.12/json/encoder.py#L49-L69) illustrates the two escapes used for a character above U+FFFF. The probe used the default encoder, not a forced Python implementation. No occurrence in model keys is established.
