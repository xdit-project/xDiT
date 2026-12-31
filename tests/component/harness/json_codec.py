"""Strict JSON of the harness: the encoder, the decoder and the float strings.

files_new_1.md: 1 and requirements_HL.md: HL160 define them.

The rank program imports this module before `process_setup()`, and the pytest part and the launcher can use it too, so
it imports no torch, no xfuser and no pytest and does not depend on the rank log (instance_a_2_3.md: 2.3).
"""

import json
import math
from typing import Any


def encode_json(value: object) -> str:
    """Return the strict JSON text of `value`, which has only ASCII characters (files_new_1.md: 1.3-1.4).

    Permitted, at each level: `None` and the exact types `str`, `int`, `bool`, finite `float`, `list`, `tuple`, and
    `dict` with exact `str` keys. A `tuple` becomes a JSON array, so `decode_json()` gives a `list` for it. A value or
    a key of another type, also of a subclass, raises `TypeError`. A non-finite `float` and a container that contains
    itself raise `ValueError`. The message names the location of the wrong value. The limits of Python also apply: a
    nesting that is too deep raises `RecursionError`, and an `int` with too many digits raises `ValueError`
    (_facts/json-depth-limits.md). Their messages do not name the location.
    """
    _check_value(value, "", set())
    return json.dumps(value, allow_nan=False)


def decode_json(text: str) -> object:
    """Return the value of the strict JSON `text` (files_new_1.md: 1.5).

    Raises `ValueError` for a text that is not valid JSON, the literals `NaN`, `Infinity` and `-Infinity`, a number
    with a fraction or an exponent that is too large for a `float`, an object with a duplicate key, and a nesting that
    is too deep for the decoder of Python. The caller checks the type of the result.
    """
    try:
        # json.loads() accepts all that the hooks reject (_facts/json-loads-not-strict.md). parse_constant does not
        # get an overflow such as 1e999, so parse_float is needed too.
        return json.loads(
            text, parse_constant=_reject_constant, parse_float=_finite_float, object_pairs_hook=_unique_dict
        )
    except RecursionError as e:
        raise ValueError("the JSON text is nested too deeply") from e


def encode_float(x: float) -> float | str:
    """Return `x`, or its string if it is not finite (HL160).

    Only for the float-typed metric value fields of the metrics file (files_new_1.md: 1.6).
    """
    if not math.isfinite(x):
        return "NaN" if math.isnan(x) else ("Infinity" if x > 0 else "-Infinity")
    return x


def decode_float(x: Any) -> Any:
    """Return the `float` of a string that `encode_float()` makes, and each other value unchanged (HL160).

    Only for the fields of `encode_float()`: in each other field, such a string is a normal string value.
    """
    if isinstance(x, str):
        if x == "NaN":
            return float("nan")
        if x == "Infinity":
            return float("inf")
        if x == "-Infinity":
            return float("-inf")
    return x


def _check_value(value: object, where: str, enclosing: set[int]) -> None:
    """Raise the errors of `encode_json()` for `value` at the location `where`, for example `['cases'][0]`.

    `json.dumps()` cannot do this check: it accepts instances of subclasses, writes an `int` key as a string, and
    raises `ValueError` and not `TypeError` for a NaN key. `enclosing` holds the `id()` of the containers around
    `value`. Only these count for a cycle, so a container that appears several times without a cycle is valid.
    """
    # `is` and not `==` or `in`: a metaclass can make its class equal to a built-in type (_facts/dict-type-equality.md).
    kind = type(value)
    if value is None or kind is str or kind is int or kind is bool:
        return
    if kind is float:
        if not math.isfinite(value):
            raise ValueError(f"{_place(where)} is {value!r}; strict JSON permits only finite floats")
        return
    if not (kind is dict or kind is list or kind is tuple):
        raise TypeError(
            f"{_place(where)} has the type {kind.__name__}; permitted are None and the exact types str, int, float, "
            f"bool, list, tuple and dict"
        )

    if id(value) in enclosing:
        raise ValueError(f"{_place(where)} contains itself; JSON permits no cycle")
    enclosing.add(id(value))
    if kind is dict:
        for key, item in value.items():
            if type(key) is not str:
                raise TypeError(
                    f"{_place(where)} has a key of the type {type(key).__name__}; each dict key must be an exact str"
                )
            _check_value(item, f"{where}[{key!r}]", enclosing)
    else:
        for index, item in enumerate(value):
            _check_value(item, f"{where}[{index}]", enclosing)
    enclosing.remove(id(value))


def _place(where: str) -> str:
    return f"the value at {where}" if where else "the value"


def _reject_constant(literal: str) -> None:
    raise ValueError(f"the JSON text has the literal {literal}, which strict JSON does not permit")


def _finite_float(literal: str) -> float:
    number = float(literal)
    if not math.isfinite(number):
        raise ValueError(f"the JSON text has the number {literal}, which is too large for a float")
    return number


def _unique_dict(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"the JSON text has an object with the duplicate key {key!r}")
        result[key] = value
    return result
