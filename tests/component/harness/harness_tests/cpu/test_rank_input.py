import json
import math
import os

import pytest

from harness.rank_input import RankInput
from harness.testing.import_probe import probe_imports


RANK_INPUT_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "../..", "rank_input.py"))
REFERENCE = {"dtype": "float32", "nested": {"list": [1, None]}}


def fields_of(instance, /, **changes):
    fields = {
        "instance": instance,
        "config_dir": "/data/config",
        "flags": ["--model", "m", "--height", "720"],
        "expected_flags": ["--model", "m"],
        "expected_fields": ["use_torch_compile"],
        "cases": ["vae", "transformer/中文"],
    }
    if instance == "B":
        fields["reference"] = REFERENCE
    return {**fields, **changes}


def without(instance, key):
    fields = fields_of(instance)
    del fields[key]
    return fields


# Transport.


@pytest.mark.parametrize("instance", ["A", "B"])
def test_round_trip(instance):
    rank_input = RankInput(**fields_of(instance))

    assert RankInput.from_json(rank_input.to_json()) == rank_input


@pytest.mark.parametrize("instance", ["A", "B"])
def test_json_object_has_the_fields_in_order(instance):
    text = RankInput(**fields_of(instance)).to_json()

    # The expected fields have no "reference" in A.
    assert list(json.loads(text).items()) == list(fields_of(instance).items())
    assert text == json.dumps(fields_of(instance))


def test_reference_is_none_in_a_and_kept_in_b():
    assert RankInput.from_json(json.dumps(fields_of("A"))).reference is None
    assert RankInput.from_json(json.dumps(fields_of("B"))).reference == REFERENCE


def test_from_json_does_not_depend_on_key_order():
    text = json.dumps(dict(reversed(fields_of("B").items())))

    assert RankInput.from_json(text) == RankInput(**fields_of("B"))


@pytest.mark.parametrize("text", ["$", "$$", "$local_rank", "${local_rank}"])
def test_dollar_is_not_escaped(text):
    rank_input = RankInput(**fields_of("A", flags=["--prompt", text]))

    assert json.loads(rank_input.to_json())["flags"] == ["--prompt", text]
    assert RankInput.from_json(rank_input.to_json()) == rank_input


def test_lists_other_than_cases_can_be_empty():
    rank_input = RankInput(**fields_of("A", flags=[], expected_flags=[], expected_fields=[]))

    assert RankInput.from_json(rank_input.to_json()) == rank_input


def test_to_json_raises_the_errors_of_the_encoder():
    # json.dumps() alone would write the int key as a string.
    with pytest.raises(TypeError):
        RankInput(**fields_of("B", reference={1: "x"})).to_json()
    with pytest.raises(ValueError):
        RankInput(**fields_of("B", reference={"x": math.nan})).to_json()


# The construction.


def test_positional_field_is_type_error():
    # One positional field is enough: with all of them, one keyword-only field would hide that the others are not.
    with pytest.raises(TypeError):
        RankInput("B", **without("B", "instance"))


# The rule of `reference` in the construction and in to_json().


@pytest.mark.parametrize(
    ("instance", "reference"), [("A", REFERENCE), ("A", {}), ("B", None), ("B", [["dtype", "float32"]])]
)
def test_wrong_reference_is_value_error(instance, reference):
    with pytest.raises(ValueError, match="reference"):
        RankInput(**fields_of(instance, reference=reference))

    rank_input = RankInput(**fields_of(instance))
    rank_input.reference = reference
    with pytest.raises(ValueError, match="reference"):
        rank_input.to_json()


def test_omitted_reference_in_b_is_value_error():
    with pytest.raises(ValueError, match="reference"):
        RankInput(**without("B", "reference"))


# The checks of from_json().


@pytest.mark.parametrize("text", ["", "{", "[1", '{"instance": NaN}', "[" * 100_000])
def test_from_json_rejects_text_that_is_not_strict_json(text):
    with pytest.raises(ValueError):
        RankInput.from_json(text)


def test_from_json_rejects_duplicate_key():
    text = json.dumps(fields_of("A"))[:-1] + ', "cases": ["vae"]}'

    with pytest.raises(ValueError, match="cases"):
        RankInput.from_json(text)


@pytest.mark.parametrize("text", ["[]", "null", '"A"', "1"])
def test_from_json_rejects_root_that_is_not_an_object(text):
    with pytest.raises(ValueError, match="object"):
        RankInput.from_json(text)


@pytest.mark.parametrize(("instance", "key"), [(i, key) for i in "AB" for key in fields_of(i)])
def test_from_json_rejects_missing_key(instance, key):
    with pytest.raises(ValueError, match=key):
        RankInput.from_json(json.dumps(without(instance, key)))


@pytest.mark.parametrize("instance", ["A", "B"])
def test_from_json_rejects_unknown_key(instance):
    with pytest.raises(ValueError, match="surprise"):
        RankInput.from_json(json.dumps(fields_of(instance, surprise=1)))


@pytest.mark.parametrize("reference", [None, REFERENCE])
def test_from_json_rejects_reference_key_in_a(reference):
    with pytest.raises(ValueError, match="reference"):
        RankInput.from_json(json.dumps(fields_of("A", reference=reference)))


STR_LIST_FIELDS = ["flags", "expected_flags", "expected_fields", "cases"]


@pytest.mark.parametrize(
    ("instance", "field", "value"),
    [
        *[("A", "instance", value) for value in ("C", "a", "", "AB", None, 1, ["A"], {"A": 1})],
        *[("A", "config_dir", value) for value in ("", "relative/dir", "./dir", None, 1, ["/data"])],
        *[("A", field, value) for field in STR_LIST_FIELDS for value in ("text", None, {"a": 1}, ["a", 1], [None])],
        *[("A", "cases", value) for value in ([], [""], ["vae", ""], ["vae", "x", "vae"])],
        *[("B", "reference", value) for value in (None, [], "float32", 1)],
    ],
)
def test_from_json_rejects_wrong_value_and_names_field(instance, field, value):
    with pytest.raises(ValueError, match=f"`{field}`"):
        RankInput.from_json(json.dumps(fields_of(instance, **{field: value})))


# Import isolation.


def test_import_rank_input_loads_no_torch_xfuser_or_pytest():
    probe = probe_imports("harness.rank_input")

    assert probe.files["harness.rank_input"] == RANK_INPUT_PATH
    assert probe.loaded("torch", "xfuser", "pytest") == []
