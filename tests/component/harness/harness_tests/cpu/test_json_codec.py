import enum
import json
import math
import os

import pytest

from harness.json_codec import decode_float, decode_json, encode_float, encode_json
from harness.testing.import_probe import probe_imports


JSON_CODEC_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "../..", "json_codec.py"))


class StrSubclass(str):
    pass


class DictSubclass(dict):
    pass


class ListSubclass(list):
    pass


class FloatSubclass(float):
    pass


class Number(enum.IntEnum):
    ONE = 1


class EqualToEachType(type):
    def __eq__(cls, other):
        return True

    __hash__ = type.__hash__


# json.dumps() accepts a subclass of str, so only the check of the exact type can reject this value.
class PretendsToBePermitted(str, metaclass=EqualToEachType):
    pass


# Puts a value at the top level and into each kind of container.
WRAPS = [
    pytest.param(lambda v: v, id="top"),
    pytest.param(lambda v: ["x", v], id="list"),
    pytest.param(lambda v: ("x", v), id="tuple"),
    pytest.param(lambda v: {"k": [{"j": v}]}, id="dict"),
]


# encode_json()


@pytest.mark.parametrize("wrap", WRAPS)
@pytest.mark.parametrize(
    "value",
    ["text", "", 3, -(10**400), 1.5, -0.0, True, False, None, [], {}, [1, "a", None], {"a": 1, "b": {"c": [2.5]}}],
)
def test_encode_permitted_value_keeps_value_and_type(value, wrap):
    decoded = json.loads(encode_json(wrap(value)))

    # repr() also distinguishes 1 from True and 0.0 from -0.0. A tuple around the value becomes a list.
    wrapped = wrap(value)
    assert repr(decoded) == repr(list(wrapped) if isinstance(wrapped, tuple) else wrapped)


def test_encode_tuple_as_array():
    assert encode_json({"k": (1, ("a",), ())}) == '{"k": [1, ["a"], []]}'


def test_encode_keeps_key_order_and_uses_default_separators():
    assert encode_json({"b": 1, "a": [1, 2]}) == '{"b": 1, "a": [1, 2]}'


@pytest.mark.parametrize("text", ["中文", "caf\udce9", "a\u2028b\x85c", "NaN", "Infinity", "-Infinity"])
def test_encode_text_is_ascii_and_keeps_string(text):
    encoded = encode_json({text: text})

    assert encoded.isascii()
    assert decode_json(encoded) == {text: text}


@pytest.mark.parametrize("wrap", WRAPS)
@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_encode_non_finite_float_is_value_error(value, wrap):
    with pytest.raises(ValueError, match="finite"):
        encode_json(wrap(value))


@pytest.mark.parametrize("wrap", WRAPS)
@pytest.mark.parametrize(
    "value",
    [
        StrSubclass("a"),
        Number.ONE,
        FloatSubclass(1.5),
        ListSubclass([1]),
        DictSubclass(a=1),
        {1, 2},
        b"x",
        object(),
        PretendsToBePermitted(),
    ],
)
def test_encode_value_of_other_type_is_type_error(value, wrap):
    with pytest.raises(TypeError, match=type(value).__name__):
        encode_json(wrap(value))


@pytest.mark.parametrize("wrap", WRAPS)
@pytest.mark.parametrize("key", [1, None, True, 1.5, math.nan, ("a",), StrSubclass("a"), PretendsToBePermitted("a")])
def test_encode_dict_key_that_is_not_exact_str_is_type_error(key, wrap):
    with pytest.raises(TypeError, match="key"):
        encode_json(wrap({"first": 0, key: 1}))


def cyclic_list():
    value = []
    value.append(value)
    return value


def cyclic_dict_through_list_and_tuple():
    value = {}
    value["k"] = [(value,)]
    return value


@pytest.mark.parametrize("make", [cyclic_list, cyclic_dict_through_list_and_tuple])
def test_encode_container_that_contains_itself_is_value_error(make):
    with pytest.raises(ValueError, match="contains itself"):
        encode_json(make())


@pytest.mark.parametrize("shared", [[1], {"a": 1}, (1,)])
def test_encode_container_that_appears_several_times_without_cycle(shared):
    item = json.dumps(shared)

    assert encode_json([shared, {"k": shared}, shared]) == f'[{item}, {{"k": {item}}}, {item}]'


def test_encode_error_names_location():
    with pytest.raises(TypeError, match=r"\['cases'\]\[1\]"):
        encode_json({"flags": ["a"], "cases": ["a", b"b"]})


# decode_json()


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('{"a": [1, 2.5, true, false, null, "x"]}', {"a": [1, 2.5, True, False, None, "x"]}),
        ('[{"a": 1}, {"a": 2}]', [{"a": 1}, {"a": 2}]),
        ('{"a": {"a": 1}}', {"a": {"a": 1}}),
        ('"NaN"', "NaN"),
        ("1e308", 1e308),
        ("3", 3),
        # Integers that a float cannot hold exactly, or at all.
        ("9007199254740993", 9007199254740993),
        ("1" + "0" * 400, 10**400),
        ("null", None),
    ],
)
def test_decode_valid_text(text, expected):
    assert repr(decode_json(text)) == repr(expected)


@pytest.mark.parametrize("wrap", ["{}", "[1, {}]", '{{"k": [{}]}}'])
@pytest.mark.parametrize(
    "text",
    [
        "NaN",
        "Infinity",
        "-Infinity",
        "1e999",
        "-1e999",
        "1" + "0" * 400 + ".0",
        '{"a": 1, "a": 2}',
        '{"a": 1, "a": 1}',
        "{",
        "'a'",
        "1 2",
    ],
)
def test_decode_rejects_text_that_is_not_strict_json(text, wrap):
    with pytest.raises(ValueError):
        decode_json(wrap.format(text))


def test_decode_rejects_empty_text():
    with pytest.raises(ValueError):
        decode_json("")


@pytest.mark.parametrize("text", ["[" * 100_000, "[" * 100_000 + "]" * 100_000, '{"a":' * 100_000])
def test_decode_rejects_too_deep_nesting(text):
    with pytest.raises(ValueError):
        decode_json(text)


# encode_float() and decode_float()


@pytest.mark.parametrize(
    ("value", "encoded"), [(math.nan, "NaN"), (math.inf, "Infinity"), (-math.inf, "-Infinity"), (1.5, 1.5), (0.0, 0.0)]
)
def test_float_round_trip_through_strict_json(value, encoded):
    assert encode_float(value) == encoded

    decoded = decode_float(decode_json(encode_json(encode_float(value))))

    assert type(decoded) is float
    assert repr(decoded) == repr(value)


@pytest.mark.parametrize("value", ["nan", "text", "", None, 1, True])
def test_decode_float_leaves_other_values_unchanged(value):
    assert decode_float(value) is value


# Import isolation.


def test_import_json_codec_loads_no_torch_xfuser_or_pytest():
    probe = probe_imports("harness.json_codec")

    assert probe.files["harness.json_codec"] == JSON_CODEC_PATH
    assert probe.loaded("torch", "xfuser", "pytest") == []
