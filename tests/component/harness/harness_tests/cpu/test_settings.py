from collections import OrderedDict
import datetime
import enum
import math
import os
import subprocess
import sys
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


def assert_message_has(caught, *parts):
    """Check the parts that test_definition_3_1.md: 3.1.4.8, requires in the message, in any order."""
    message = str(caught.value)
    assert [part for part in parts if part not in message] == []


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
    with pytest.raises(ValueError) as caught:
        merge({"args": {"": "x"}})
    assert_message_has(caught, "`args`", "''", "(TD30)")


def test_permitted_args_values():
    args = {"n": None, "b": False, "i": -1, "f": 0.5, "s": "", "l": [1, ["x"], {"k": None}], "d": {"": {"y": [2.5]}}}

    assert merge_settings(minimal(args=args), None)["args"] == args


@pytest.mark.parametrize("value", [(1, 2), {1, 2}, object(), b"x", 1j])
@pytest.mark.parametrize("wrap", [lambda v: v, lambda v: [1, v], lambda v: {"k": v}, lambda v: {"k": [{"j": v}]}])
def test_args_value_of_wrong_type_is_type_error(value, wrap):
    with pytest.raises(TypeError, match="args"):
        merge_settings(minimal(args={"key": wrap(value)}), None)


class Text(str):
    pass


class Whole(int):
    pass


class Number(float):
    pass


class EmptiedByIteration(list):
    def __iter__(self):
        while self:
            yield self.pop()


class Name(str, enum.Enum):
    HEIGHT = "height"
    TAGS = "tags"


@pytest.mark.parametrize(
    ("fields", "parts"),
    [
        ({"name": Text("n")}, ["`name`", "(TD30)"]),
        ({"model": Text("m")}, ["`model`", "(TD30)"]),
        ({"runner": Text("xdit")}, ["`runner`", "(HL20)"]),
        ({"num_gpus": Whole(8)}, ["`num_gpus`", "(HL120)"]),
        ({"args": {"x": Whole(8)}}, ["`args['x']`", "(HL160)"]),
        ({"args": {"x": Number(0.5)}}, ["`args['x']`", "(HL160)"]),
        ({"args": {"x": Text("v")}}, ["`args['x']`", "(HL160)"]),
        ({"args": {Name.HEIGHT: 1}}, ["`args`", repr(Name.HEIGHT), "(TD30)"]),
        ({"tags": [1, OrderedDict(k=1)]}, ["`tags[1]`", "(HL160)"]),
        ({"tags": {"k": [{Name.TAGS: 1}]}}, ["`tags['k'][0]`", repr(Name.TAGS), "(HL160)"]),
    ],
)
@pytest.mark.parametrize("source", ["entry", "overrides"])
def test_object_of_a_subclass_is_an_error(source, fields, parts):
    # test_definition_3_1.md: 3.1.4.7.
    entry, overrides = ({**minimal(), **fields}, None) if source == "entry" else (minimal(), fields)

    with pytest.raises(TypeError) as caught:
        merge_settings(entry, overrides)
    assert_message_has(caught, *parts)


def test_rejected_list_of_a_subclass_stays_unchanged():
    value = EmptiedByIteration([1, 2])

    with pytest.raises(TypeError) as caught:
        merge({"tags": value})
    assert_message_has(caught, "`tags`", "(HL160)")
    # The comparison of two lists does not call __iter__().
    assert value == [1, 2]


@pytest.mark.parametrize("value", [1, None])
@pytest.mark.parametrize("source", ["entry", "overrides"])
def test_field_name_of_a_subclass_is_value_error(source, value):
    fields = {Name.TAGS: value}
    entry, overrides = ({**minimal(), **fields}, None) if source == "entry" else (minimal(), fields)

    with pytest.raises(ValueError) as caught:
        merge_settings(entry, overrides)
    assert_message_has(caught, source, repr(Name.TAGS), "(TD30)")


class RaisingText(str):
    """A key whose equality must not run."""

    __hash__ = str.__hash__

    def __eq__(self, other):
        raise AssertionError("compared")


@pytest.mark.parametrize("value", [1, None])
@pytest.mark.parametrize("key", [Text("height"), Text("other"), RaisingText("height"), Name.HEIGHT, 1])
def test_args_key_of_another_type_in_overrides_is_type_error_before_its_use(key, value):
    # ENTRY has the key "height".
    with pytest.raises(TypeError) as caught:
        merge({"args": {key: value}})
    assert_message_has(caught, "`args`", repr(key), "(TD30)")


@pytest.mark.parametrize("key", [Name.HEIGHT, RaisingText("height")])
@pytest.mark.parametrize("override", [{}, {"height": 1}, {"height": None}])
def test_args_key_of_another_type_in_the_entry_is_type_error_before_its_use(key, override):
    with pytest.raises(TypeError) as caught:
        merge_settings(minimal(args={key: 720}), {"args": override})
    assert_message_has(caught, "`args`", repr(key), "(TD30)")


class UnreadableDict(dict):
    """A mapping whose contents must not be read."""

    def _raise(self, *args):
        raise AssertionError("read")

    __iter__ = __getitem__ = keys = values = items = get = _raise


@pytest.mark.parametrize("args", [OrderedDict(height=720), UnreadableDict(height=720)], ids=["ordered", "unreadable"])
@pytest.mark.parametrize("overrides", [None, {"args": {}}, {"args": {"height": None}}])
def test_args_of_the_entry_that_is_a_subclass_of_dict_is_type_error_before_a_read(args, overrides):
    with pytest.raises(TypeError) as caught:
        merge_settings(minimal(args=args), overrides)
    assert_message_has(caught, "`args`", "(TD30)")


class ClearedByIteration(dict):
    """A mapping whose iteration gives no keys and removes them, while dict() reads them through keys()."""

    def __iter__(self):
        self.clear()
        return iter(())


@pytest.mark.parametrize("value", [1, None])
@pytest.mark.parametrize(
    ("in_args", "key", "error"), [(False, "unknown_field", ValueError), (True, Text("height"), TypeError)]
)
def test_checked_keys_are_the_merged_keys(in_args, key, error, value):
    mapping = ClearedByIteration({key: value})

    with pytest.raises(error) as caught:
        merge({"args": mapping} if in_args else mapping)
    assert_message_has(caught, repr(key), "(TD30)")
    assert len(mapping) == 1


def test_merge_does_not_iterate_over_the_mappings_of_the_caller():
    args = ClearedByIteration(x=1)
    overrides = ClearedByIteration(args=args, tags=["t"])

    assert merge_settings(minimal(), overrides) == minimal(args={"x": 1}, tags=["t"])
    assert (len(args), len(overrides)) == (1, 2)


def test_two_fields_and_the_caller_share_no_container():
    shared = [{"k": 1}]

    merged = merge({"args": {"x": shared}, "tags": shared})

    lists = [shared, merged["args"]["x"], merged["tags"]]
    assert lists == [[{"k": 1}]] * 3
    assert len({id(item) for item in lists}) == len({id(item[0]) for item in lists}) == 3


def test_args_overrides_keep_the_order_of_their_mapping():
    # The insertion order of the dict below an OrderedDict stays "x", "y".
    args = OrderedDict(x=1, y=2)
    args.move_to_end("x")

    assert list(merge_settings(minimal(), {"args": args})["args"]) == ["y", "x"]


def test_aliases_in_one_field_are_not_expanded():
    # Each level holds the level before it two times, so a visit or a copy of each place needs 2**60 steps. The limits of
    # the child process stop such an implementation. A lower inherited limit stays. The child uses no `assert`, because
    # PYTHONOPTIMIZE removes it.
    code = """
import resource, sys
soft, hard = resource.getrlimit(resource.RLIMIT_AS)
if soft == resource.RLIM_INFINITY or soft > 2**30:
    resource.setrlimit(resource.RLIMIT_AS, (2**30, hard))
from harness.settings import merge_settings
value = []
for _ in range(60):
    value = [value, value]
copied = merge_settings({"name": "n", "model": "m"}, {"tags": value})["tags"]
for level in range(60):
    if len(copied) != 2 or copied[0] is not copied[1]:
        sys.exit(f"level {level} does not hold one list two times")
    copied = copied[0]
if copied != []:
    sys.exit(f"the innermost list is {copied!r}")
"""
    root = os.path.dirname(os.path.dirname(SETTINGS_PATH))
    subprocess.run([sys.executable, "-B", "-c", code], cwd=root, timeout=10, check=True)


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
    assert_message_has(caught, f"`{location}`", f"({rule})")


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
