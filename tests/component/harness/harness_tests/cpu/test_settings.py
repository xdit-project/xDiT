from collections import OrderedDict
import datetime
import math
import os
import types

import pytest

from harness.settings import InstanceSettings, instance_settings_a, merge_settings, read_entry
from harness.testing.import_probe import probe_imports

SETTINGS_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "../..", "settings.py"))

YAML = """
- 1
- name: other
  model: other-model
- name: wanted
  runner: xdit
  model: wanted-model
  num_gpus: 8
  args:
    height: 720
    width: 1280
    config: {a: 1, b: 2}
    use_torch_compile: true
"""

ENTRY = {
    "name": "wanted",
    "runner": "xdit",
    "model": "wanted-model",
    "num_gpus": 8,
    "args": {"height": 720, "width": 1280, "config": {"a": 1, "b": 2}, "use_torch_compile": True},
}


@pytest.fixture
def yaml_file(tmp_path):
    path = tmp_path / "benchmarks.yaml"
    path.write_text(YAML)
    return path


def merge(overrides=None, entry=None):
    return merge_settings(ENTRY if entry is None else entry, overrides)


def minimal(**fields):
    return {"name": "config", "model": "model", **fields}


# The entry helper.


def test_read_entry_without_path_and_entry_is_empty():
    assert read_entry(None, None) == {}


@pytest.mark.parametrize(("yaml_path", "entry"), [("benchmarks.yaml", None), (None, "wanted")])
def test_read_entry_with_only_one_argument_is_value_error(yaml_path, entry):
    with pytest.raises(ValueError, match="both"):
        read_entry(yaml_path, entry)


def test_read_entry_selects_entry_by_name(yaml_file):
    assert read_entry(yaml_file, "wanted") == ENTRY


def test_read_entry_without_matching_mapping_is_value_error(yaml_file):
    with pytest.raises(ValueError, match="'missing'"):
        read_entry(yaml_file, "missing")


def test_read_entry_with_several_matches_returns_one_of_them(tmp_path):
    path = tmp_path / "duplicates.yaml"
    path.write_text("- {name: same, model: first}\n- {name: same, model: second}\n")

    assert read_entry(path, "same") in ({"name": "same", "model": "first"}, {"name": "same", "model": "second"})


def test_read_entry_resolves_relative_path_from_cwd_at_call(yaml_file, monkeypatch):
    monkeypatch.chdir(yaml_file.parent)

    assert read_entry(yaml_file.name, "wanted") == ENTRY


# The merge.


def test_merge_of_entry_with_overrides(yaml_file):
    overrides = {"num_gpus": 4, "args": {"height": 480, "steps": 2}}

    merged = merge_settings(read_entry(yaml_file, "wanted"), overrides)

    assert merged == {
        **ENTRY,
        "num_gpus": 4,
        "args": {**ENTRY["args"], "height": 480, "steps": 2},
    }


def test_merge_of_overrides_alone():
    overrides = {"name": "alone", "model": "m", "args": {"x": 1}}

    assert merge_settings({}, overrides) == overrides


def test_none_overrides_give_entry():
    assert merge_settings(ENTRY, None) == ENTRY


def test_none_removes_field_and_args_key():
    merged = merge({"num_gpus": None, "runner": None, "tags": None, "args": {"width": None, "absent": None}})

    assert "num_gpus" not in merged
    assert "runner" not in merged
    assert "tags" not in merged
    assert merged["args"] == {"height": 720, "config": {"a": 1, "b": 2}, "use_torch_compile": True}


def test_none_args_override_removes_args():
    assert "args" not in merge({"args": None})


def test_args_override_into_entry_without_args():
    assert merge_settings(minimal(), {"args": {"x": 1}})["args"] == {"x": 1}


def test_nested_dict_is_replaced_as_a_whole():
    assert merge({"args": {"config": {"c": 3}}})["args"]["config"] == {"c": 3}


def test_merge_keeps_dict_update_key_order():
    merged = merge({"tags": ["t"], "model": "new", "args": {"z": 0, "width": 1, "height": None}})

    assert list(merged) == ["name", "runner", "model", "num_gpus", "args", "tags"]
    assert list(merged["args"]) == ["width", "config", "use_torch_compile", "z"]


def test_merge_appends_new_fields_in_override_order():
    merged = merge_settings(minimal(), {"tags": ["t"], "args": {"x": 1}, "revision": "r"})

    assert list(merged) == ["name", "model", "tags", "args", "revision"]


def test_entry_args_none_with_args_mapping_override_is_type_error():
    with pytest.raises(TypeError, match="args"):
        merge_settings(minimal(args=None), {"args": {"x": 1}})


@pytest.mark.parametrize("value", [[], "x", 1, ("a", 1)])
def test_args_override_that_is_not_mapping_or_none_is_type_error(value):
    with pytest.raises(TypeError, match='overrides\\["args"\\]'):
        merge({"args": value})


@pytest.mark.parametrize("value", [[], "x", 1])
def test_overrides_that_is_not_mapping_is_type_error(value):
    with pytest.raises(TypeError, match="overrides"):
        merge(value)


@pytest.mark.parametrize("field", ["unknown_field", 1])
@pytest.mark.parametrize("value", ["x", None])
def test_unknown_field_in_entry_is_value_error(field, value):
    with pytest.raises(ValueError, match="not permitted"):
        merge_settings({**minimal(), field: value}, None)


@pytest.mark.parametrize("field", ["unknown_field", 1])
@pytest.mark.parametrize("value", ["x", None])
def test_unknown_field_in_overrides_is_value_error(field, value):
    with pytest.raises(ValueError, match="not permitted"):
        merge({field: value})


def test_merge_shares_no_mutable_value_with_caller():
    entry = minimal(tags=["entry"], args={"nested": {"a": [1]}})
    overrides = {"tags": ["override"], "args": {"list": [1, 2], "dict": {"b": 1}}}

    merged = merge_settings(entry, overrides)
    overrides["tags"].append("later")
    overrides["args"]["list"].append(3)
    overrides["args"]["dict"]["c"] = 2
    overrides["args"]["new"] = 1
    entry["args"]["nested"]["a"].append(2)

    assert merged["tags"] == ["override"]
    assert merged["args"] == {"nested": {"a": [1]}, "list": [1, 2], "dict": {"b": 1}}


def test_merge_does_not_change_arguments():
    entry = minimal(args={"x": 1, "y": 2})
    overrides = {"tags": None, "args": {"x": None, "z": 3}}

    merge_settings(entry, overrides)

    assert entry == minimal(args={"x": 1, "y": 2})
    assert overrides == {"tags": None, "args": {"x": None, "z": 3}}


def test_mapping_proxy_overrides():
    overrides = types.MappingProxyType({"args": types.MappingProxyType({"x": 1}), "tags": ["t"]})

    merged = merge_settings(minimal(), overrides)

    assert merged == minimal(args={"x": 1}, tags=["t"])
    assert type(merged["args"]) is dict


# The checks of the merged xDiT settings.


@pytest.mark.parametrize("field", ["name", "model"])
def test_missing_required_field_is_value_error(field):
    entry = minimal()
    del entry[field]

    with pytest.raises(ValueError, match=field):
        merge_settings(entry, None)


@pytest.mark.parametrize("field", ["name", "model"])
def test_required_field_removed_by_override_is_value_error(field):
    with pytest.raises(ValueError, match=field):
        merge({field: None})


@pytest.mark.parametrize("field", ["name", "model"])
@pytest.mark.parametrize("value", [1, ["x"], b"x"])
def test_required_field_that_is_not_str_is_type_error(field, value):
    with pytest.raises(TypeError, match=field):
        merge({field: value})


@pytest.mark.parametrize("field", ["name", "model"])
def test_required_field_none_in_entry_is_type_error(field):
    with pytest.raises(TypeError, match=field):
        merge_settings(minimal(**{field: None}), None)


def test_empty_model_is_value_error():
    with pytest.raises(ValueError, match="model"):
        merge({"model": ""})


def test_wrong_runner_string_is_value_error():
    with pytest.raises(ValueError, match="runner"):
        merge({"runner": "diffusers"})


def test_runner_that_is_not_str_is_type_error():
    with pytest.raises(TypeError, match="runner"):
        merge_settings(minimal(runner=None), None)


@pytest.mark.parametrize(
    ("value", "error"),
    [(True, TypeError), (False, TypeError), ("2", TypeError), (2.0, TypeError), (0, ValueError), (-1, ValueError)],
)
def test_invalid_num_gpus(value, error):
    with pytest.raises(error, match="num_gpus"):
        merge({"num_gpus": value})


@pytest.mark.parametrize("value", [None, 1, 8])
def test_valid_num_gpus(value):
    assert merge_settings(minimal(num_gpus=value), None)["num_gpus"] == value


@pytest.mark.parametrize("value", [None, [], "x", 1])
def test_args_that_is_not_mapping_after_merge_is_type_error(value):
    with pytest.raises(TypeError, match="args"):
        merge_settings(minimal(args=value), None)


def test_args_key_that_is_not_str_is_type_error():
    with pytest.raises(TypeError, match="args"):
        merge({"args": {1: "x"}})


def test_empty_args_key_is_value_error():
    with pytest.raises(ValueError, match="args"):
        merge({"args": {"": "x"}})


def test_permitted_args_values():
    args = {"n": None, "b": False, "i": -1, "f": 0.5, "s": "", "l": [1, ["x"], {"k": None}], "d": {"": {"y": [2.5]}}}

    assert merge_settings(minimal(args=args), None)["args"] == args


@pytest.mark.parametrize("value", [(1, 2), {1, 2}, object(), b"x", 1j])
@pytest.mark.parametrize("wrap", [lambda v: v, lambda v: [1, v], lambda v: {"k": v}, lambda v: {"k": [{"j": v}]}])
def test_args_value_of_wrong_type_is_type_error(value, wrap):
    with pytest.raises(TypeError, match="args"):
        merge_settings(minimal(args={"key": wrap(value)}), None)


class CopyRuns(AssertionError):
    pass


class OwnCode:
    """A mixin for a permitted type: its own methods for a copy and for the text raise."""

    def fail(self, *args):
        raise CopyRuns

    __copy__ = __deepcopy__ = __reduce_ex__ = __str__ = __repr__ = __format__ = fail


class Text(OwnCode, str):
    pass


class Whole(OwnCode, int):
    pass


class Number(OwnCode, float):
    pass


class Items(OwnCode, list):
    pass


class Table(OwnCode, dict):
    pass


def types_in(value):
    """The set of the types of ``value`` and of all keys and values in it."""
    items = [*value, *value.values()] if type(value) is dict else value if type(value) is list else ()
    return {type(value)}.union(*map(types_in, items))


def test_objects_of_subclasses_become_plain_values():
    # test_definition_3_1.md: 3.1.4.7. Strict JSON gives the plain values too.
    items = Items([Table({Text("k"): Number(1.5)}), True, None])
    overrides = {
        Text("model"): Text("m"),
        "runner": Text("xdit"),
        "num_gpus": Whole(8),
        "args": Table({Text("x"): items}),
        Text("tags"): items,
    }

    merged = merge_settings(minimal(), overrides)

    plain = [{"k": 1.5}, True, None]
    assert merged == {
        "name": "config",
        "model": "m",
        "runner": "xdit",
        "num_gpus": 8,
        "args": {"x": plain},
        "tags": plain,
    }
    assert types_in(merged) == {dict, list, str, int, float, bool, type(None)}
    # Two fields share no container, and the caller has none of them.
    merged["args"]["x"][0]["k"] = 2
    assert merged["tags"] == plain
    assert items[0]["k"] == 1.5


def test_wrong_value_in_a_field_of_a_str_subclass_names_the_field():
    with pytest.raises(TypeError) as caught:
        merge({Text("tags"): [object()]})
    assert "`tags[0]`" in str(caught.value)


class Unequal(str):
    """A key that is equal only to itself."""

    __hash__ = str.__hash__

    def __eq__(self, other):
        return self is other


def test_override_finds_keys_by_their_text():
    entry = {Unequal("name"): "n", Unequal("model"): "m", "args": {Unequal("x"): 1, "y": 2}}

    merged = merge_settings(entry, {Unequal("model"): "other", "args": {Unequal("x"): 3, Unequal("y"): None}})

    assert merged == {"name": "n", "model": "other", "args": {"x": 3}}


@pytest.mark.parametrize("source", ["entry", "overrides"])
@pytest.mark.parametrize(
    ("fields", "location", "rule"),
    [
        ({Unequal("tags"): 1, Unequal("tags"): 2}, "", "TD30"),
        ({"args": {Unequal("k"): 1, Unequal("k"): 2}}, "`args`", "HL160"),
        ({"tags": [{Unequal("k"): 1, Unequal("k"): 2}]}, "`tags[0]`", "HL160"),
    ],
)
def test_two_keys_with_one_text_are_value_error(source, fields, location, rule):
    entry, overrides = ({**minimal(), **fields}, None) if source == "entry" else (minimal(), fields)

    with pytest.raises(ValueError) as caught:
        merge_settings(entry, overrides)
    message = str(caught.value)
    assert location in message
    assert repr("tags" if not location else "k") in message
    assert f"({rule})" in message


def test_field_that_only_equals_a_permitted_field_is_value_error():
    class Tags(Unequal):
        __hash__ = lambda self: hash("tags")
        __eq__ = lambda self, other: other == "tags"

    with pytest.raises(ValueError) as caught:
        merge_settings(minimal(tags=1), {Tags("other"): [1]})
    assert "other" in str(caught.value)


def test_merge_does_not_change_a_value_whose_iteration_empties_it():
    class Emptying(list):
        def __iter__(self):
            while self:
                yield self.pop()

    value = Emptying([1, 2])

    assert merge({"tags": value})["tags"] == [1, 2]
    assert len(value) == 2


def test_order_of_an_ordered_dict_is_kept():
    args = OrderedDict(x=1, y=2)
    args.move_to_end("x")

    assert list(merge_settings(minimal(), {"args": args, "tags": args})["tags"]) == ["y", "x"]
    assert list(merge_settings(minimal(), {"args": args})["args"]) == ["y", "x"]


def test_aliases_in_one_field_are_not_expanded():
    # Each level holds the level before it two times, so a copy for each place would need 2**20 lists.
    value = []
    for _ in range(20):
        value = [value, value]

    copied = merge({"tags": value})["tags"]

    for _ in range(20):
        assert copied[0] is copied[1]
        copied = copied[0]
    assert copied == []


class RaisingCopy:
    def __deepcopy__(self, memo):
        raise RuntimeError("copied")


class DisguisedText(RaisingCopy):
    __class__ = str


UNCOPYABLE_VALUES = [RaisingCopy(), DisguisedText(), (item for item in ())]
UNCOPYABLE_IDS = ["raising copy", "disguised str", "generator"]


@pytest.mark.parametrize("source", ["entry", "overrides"])
@pytest.mark.parametrize("value", UNCOPYABLE_VALUES, ids=UNCOPYABLE_IDS)
@pytest.mark.parametrize(
    ("field", "wrap", "location", "rule"),
    [
        ("name", lambda v: v, "name", "TD30"),
        ("model", lambda v: v, "model", "TD30"),
        ("args", lambda v: {"x": [v]}, "args['x'][0]", "HL160"),
        ("runner", lambda v: v, "runner", "HL20"),
        ("num_gpus", lambda v: v, "num_gpus", "HL120"),
        ("tags", lambda v: [v], "tags[0]", "HL160"),
        ("entrypoint", lambda v: {"k": v}, "entrypoint['k']", "HL160"),
        ("revision", lambda v: v, "revision", "HL160"),
    ],
)
def test_wrong_type_that_cannot_be_copied_names_field_and_rule(source, value, field, wrap, location, rule):
    fields = {field: wrap(value)}
    entry, overrides = (minimal(**fields), None) if source == "entry" else (minimal(), fields)

    with pytest.raises(TypeError) as caught:
        merge_settings(entry, overrides)
    # test_definition_3_1.md: 3.1.4.8, defines the form of both.
    assert f"`{location}`" in str(caught.value)
    assert f"({rule})" in str(caught.value)


@pytest.mark.parametrize("value", UNCOPYABLE_VALUES, ids=UNCOPYABLE_IDS)
def test_override_replaces_or_removes_an_entry_value_that_cannot_be_copied(value):
    entry = minimal(revision=value, tags=value, args={"x": value, "y": value, "z": 1})

    merged = merge_settings(entry, {"revision": "main", "tags": None, "args": {"x": [2], "y": None}})

    assert merged == minimal(revision="main", args={"x": [2], "z": 1})


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
@pytest.mark.parametrize("wrap", [lambda v: v, lambda v: [1, v], lambda v: {"k": v}, lambda v: {"k": [{"j": v}]}])
def test_non_finite_args_float_is_value_error(value, wrap):
    with pytest.raises(ValueError, match="finite"):
        merge({"args": {"key": wrap(value)}})


@pytest.mark.parametrize("value", [{1: "x"}, [{None: "x"}]])
def test_nested_dict_key_that_is_not_str_is_type_error(value):
    with pytest.raises(TypeError, match="str keys"):
        merge({"args": {"key": value}})


JSON_ONLY_FIELDS = ["tags", "entrypoint", "revision"]


@pytest.mark.parametrize("field", JSON_ONLY_FIELDS)
@pytest.mark.parametrize("value", [None, "x", ["a", "b"], 3, 1.5, True, {"k": [None, {"j": "v"}]}])
def test_json_only_fields_accept_json_values(field, value):
    assert merge_settings(minimal(**{field: value}), None)[field] == value


@pytest.mark.parametrize("field", JSON_ONLY_FIELDS)
@pytest.mark.parametrize("value", [(1, 2), {1, 2}, object(), b"x", datetime.date(2024, 1, 1)])
@pytest.mark.parametrize("wrap", [lambda v: v, lambda v: [1, v], lambda v: {"k": [{"j": v}]}])
def test_json_only_field_value_of_wrong_type_is_type_error(field, value, wrap):
    with pytest.raises(TypeError, match=field):
        merge({field: wrap(value)})


@pytest.mark.parametrize("field", JSON_ONLY_FIELDS)
def test_unquoted_yaml_date_in_json_only_field_is_type_error(tmp_path, field):
    path = tmp_path / "date.yaml"
    path.write_text(f"- {{name: dated, model: m, {field}: 2024-01-01}}\n")

    with pytest.raises(TypeError, match=field):
        merge_settings(read_entry(path, "dated"), None)


@pytest.mark.parametrize("field", JSON_ONLY_FIELDS)
@pytest.mark.parametrize("value", [math.nan, [math.inf], {"k": -math.inf}])
def test_json_only_field_non_finite_float_is_value_error(field, value):
    with pytest.raises(ValueError, match="finite"):
        merge({field: value})


@pytest.mark.parametrize("field", JSON_ONLY_FIELDS)
def test_json_only_field_dict_key_that_is_not_str_is_type_error(field):
    with pytest.raises(TypeError, match="str keys"):
        merge({field: {1: "x"}})


@pytest.mark.parametrize("field", ["args", *JSON_ONLY_FIELDS])
def test_value_that_contains_itself_is_value_error(tmp_path, field):
    value = "{k: &c [x, *c]}" if field == "args" else "&c [x, {k: *c}]"
    path = tmp_path / "cycle.yaml"
    path.write_text(f"- {{name: cyclic, model: m, {field}: {value}}}\n")

    with pytest.raises(ValueError, match="contains itself"):
        merge_settings(read_entry(path, "cyclic"), None)


@pytest.mark.parametrize("field", ["args", *JSON_ONLY_FIELDS])
def test_shared_value_without_cycle_is_valid(tmp_path, field):
    value = "{k: [&s [1], *s]}" if field == "args" else "[&s [1], *s]"
    path = tmp_path / "shared.yaml"
    path.write_text(f"- {{name: shared, model: m, {field}: {value}}}\n")

    merged = merge_settings(read_entry(path, "shared"), None)

    assert merged[field] == ({"k": [[1], [1]]} if field == "args" else [[1], [1]])


# Layer 2.


def test_layer_2_replaces_existing_values_and_keeps_order():
    merged = merge_settings(
        minimal(args={"num_iterations": 5, "height": 720, "use_torch_compile": True, "warmup_calls": 2}), None
    )

    result = instance_settings_a(merged)

    assert list(result.settings["args"].items()) == [
        ("num_iterations", 1),
        ("height", 720),
        ("use_torch_compile", False),
        ("warmup_calls", 0),
    ]


def test_layer_2_appends_new_keys_after_existing_keys():
    result = instance_settings_a(merge_settings(minimal(args={"height": 720, "num_iterations": 3}), None))

    assert list(result.settings["args"]) == ["height", "num_iterations", "warmup_calls", "use_torch_compile"]


def test_layer_2_adds_args_when_absent():
    result = instance_settings_a(merge_settings(minimal(tags=["t"]), None))

    assert list(result.settings) == ["name", "model", "tags", "args"]
    assert result.settings["args"] == {"warmup_calls": 0, "num_iterations": 1, "use_torch_compile": False}


def test_layer_2_expected_flags_and_fields():
    result = instance_settings_a(merge())

    assert isinstance(result, InstanceSettings)
    assert result.expected_flags == ["--model", "wanted-model", "--warmup_calls", "0", "--num_iterations", "1"]
    assert sorted(result.expected_fields) == ["num_iterations", "use_torch_compile", "warmup_calls"]


def test_layer_2_leaves_merged_settings_unchanged_and_unshared():
    merged = merge()
    expected = merge()

    result = instance_settings_a(merged)
    result.settings["args"]["config"]["a"] = 100

    assert merged == expected
    assert list(merged["args"]) == list(expected["args"])


@pytest.mark.parametrize("overrides", [None, {"args": {}}])
def test_layer_2_changes_only_args_when_an_alias_shares_them(tmp_path, overrides):
    path = tmp_path / "alias.yaml"
    path.write_text("- {name: aliased, model: m, args: &a {height: 1, num_iterations: 5}, tags: *a}\n")
    merged = merge_settings(read_entry(path, "aliased"), overrides)
    values = {"height": 1, "num_iterations": 5}
    expected = {"name": "aliased", "model": "m", "args": values, "tags": values}
    assert merged == expected

    result = instance_settings_a(merged)

    layered = {"height": 1, "num_iterations": 1, "warmup_calls": 0, "use_torch_compile": False}
    assert result.settings == {**expected, "args": layered}
    assert merged == expected


# Import isolation.


def test_import_settings_does_not_load_torch_or_xfuser():
    probe = probe_imports("harness.settings")

    assert probe.files["harness.settings"] == SETTINGS_PATH
    assert probe.loaded("torch", "xfuser") == []
