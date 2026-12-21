# A per-character form of `str.isidentifier()`

## Facts

In Python `3.12.3`:

1. For every code point `c` (`0` to `0x10FFFF`), `(c + "a").isidentifier() == c.isidentifier()` and
   `("a" + c).isidentifier() == ("_" + c).isidentifier()`.
2. For one million random strings of 1 to 6 characters, `s.isidentifier()` is equal to
   `s[0].isidentifier() and all(("_" + c).isidentifier() for c in s[1:])`. Thus a string is an identifier exactly when
   its first character is an identifier alone and each other character passes `("_" + c).isidentifier()`.
3. No character for which `c.isspace()` is true passes `("_" + c).isidentifier()`, is an ASCII digit, or is one of
   `.`, `[`, `]`, `:` and `-`.

Limits: item: fact 1 is exhaustive over pairs; item: fact 2 is a random sample, not a proof for all strings. Neither check
normalizes the strings, as `str.isidentifier()` does not.

## Consequences

1. A checker that keeps `isidentifier()` as the deciding test can find the first character that breaks it with a
   per-character scan; when `isidentifier()` is false, the scan always finds a character.
2. Character rules that accept only characters for which `("_" + c).isidentifier()` is true, ASCII digits, and `.`,
   `[`, `]`, `:` and `-` reject every whitespace character without a separate whitespace check; such a check only
   changes the message, and which error is reported first.

## How the facts were established

CPU probe on 2026-12-17 with `python3` (3.12.3): a loop over all code points checked item: facts 1, 3. A second script
drew 20000 random code points from all planes plus `_a1-. ²ﬁé`, U+0301, U+200B, U+00B7, U+0387, U+1369, U+19DA,
U+2118, U+212E, U+309B, U+309C, U+00A0 and tab, built one million random strings of 1 to 6 of them, and compared
both sides of item: fact 2: no mismatch. A differential fuzz of `parse_component_path()` of
[component_paths.py](../../harness/component_paths.py) against an independent reference of
[component_paths_2.md](../component_paths_2.md): 2, on 300000 random paths gave no mismatch.
