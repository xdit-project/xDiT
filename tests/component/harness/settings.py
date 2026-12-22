"""The merged xDiT settings of a configuration and the xDiT settings of an instance.

The entry helper, the merge and its checks follow test_definition_3_1.md: 3.1. The layers of the xDiT settings of
an instance follow test_definition_3_2.md: 3.2. The rules of the entry helper that have no counterpart in CI are
here, and the code shared with CI is in `harness.ci_shared` (future_work/ci_refactoring.md: 1.4).

The configuration decorator uses this module during collection, so it imports no torch and no xfuser
(test_definition_1.md: 1.8). Errors follow test_definition_1.md: 1.9.3: a value of a wrong type raises
`TypeError`, every other error raises `ValueError`, and the message names the rule. The decorator adds the module and
the class.
"""

from collections.abc import Mapping
import copy
from dataclasses import dataclass
import math
import os
import types
from typing import Any

from harness.ci_shared import EXPERIMENT_FIELDS, build_flags, read_entries, select_entries_by_name

# Layer 2 (TD90; test_definition_3_2.md: 3.2.2). The keys are also the parser `dest` names, because every key has
# the spelling with `_` of its option. Read-only, so that no caller can change the forced values of all callers.
_FORCED_ARGS = types.MappingProxyType({"warmup_calls": 0, "num_iterations": 1, "use_torch_compile": False})


def read_entry(yaml_path: str | os.PathLike[str] | None, entry: str | None) -> Mapping[Any, Any]:
    """Return the entry of `yaml_path` whose `name` is `entry` (TD20; test_definition_3_1.md: 3.1.1).

    Both `None` give an empty mapping. A relative `yaml_path` resolves from `os.getcwd()` at the time of the call. If
    several mappings have the name, the first one is returned; the user is responsible for unique names. The types of
    the arguments are not checked here (Step 63). Errors: only one argument set, or no mapping with the name:
    `ValueError`; a top level that is not a list: `TypeError`; the errors of the read pass unchanged.
    """
    if yaml_path is None and entry is None:
        return {}
    if yaml_path is None or entry is None:
        raise ValueError("set both `yaml_path` and `entry`, or neither of them (TD20)")

    selected = select_entries_by_name(read_entries(yaml_path), entry)
    if not selected:
        raise ValueError(f"{os.fspath(yaml_path)!r} has no mapping with the name {entry!r} (TD20)")
    return selected[0]


def merge_settings(entry: Mapping[Any, Any], overrides: Mapping[Any, Any] | None) -> dict[str, Any]:
    """Return the checked merged xDiT settings: a copy of `entry` changed by a copy of `overrides`.

    Implements test_definition_3_1.md: 3.1.2-3.1.4 and the copies of test_definition_2_2.md: 2.2.8. The result keeps the key
    order of a `dict` update. It holds only objects of the exact built-in types and shares no `list` or `dict` with the
    arguments, which stay unchanged, or between two of its fields. A value that the merge replaces or removes is not
    checked. `entry` is the result of `read_entry()`, so its `args`, if it is a mapping, is a `dict`.
    """
    if overrides is None:
        overrides = {}
    if not issubclass(type(overrides), Mapping):
        raise TypeError(f"`overrides` must be a mapping or None, not {type(overrides).__name__} (TD30)")
    merged = _plain_keys(entry, "the entry", "TD30")
    overrides = _plain_keys(overrides, "overrides", "TD30")
    _check_fields(merged, "the entry")
    _check_fields(overrides, "`overrides`")

    for field, value in overrides.items():
        if field == "args" and value is not None:
            merged["args"] = _merge_args(merged, value)
        elif value is None:
            merged.pop(field, None)
        else:
            merged[field] = value
    return _checked_copy(merged)


@dataclass(frozen=True)
class InstanceSettings:
    """The xDiT settings of one instance with the fields of the rank input that check them.

    `settings`: the merged xDiT settings changed by the layers of the instance (test_definition_3_2.md: 3.2).
    `expected_flags`: the flags of only the settings that the layers set, so the first two items are `--model` and the
    model. `expected_fields`: the parser `dest` names of the settings that the layers set or remove
    (instance_a_2_2.md: 2.2.3, instance_a_3_4.md: 3.4.3).

    Only the attribute bindings are frozen; the values are plain mutable containers that the receiver owns.
    """

    settings: dict[str, Any]
    expected_flags: list[str]
    expected_fields: list[str]


def instance_settings_a(merged: Mapping[str, Any]) -> InstanceSettings:
    """Return the xDiT settings of A: `merged`, the result of `merge_settings()`, with layer 2 (TD90)."""
    return _apply_layers(merged, _FORCED_ARGS, ())


def _apply_layers(
    merged: Mapping[str, Any], set_args: Mapping[str, Any], removed_args: tuple[str, ...]
) -> InstanceSettings:
    """Set `set_args` and remove `removed_args` in the `args` of a copy of `merged`.

    The layers of every instance go through this one call, so the settings, `expected_flags` and `expected_fields`
    come from the same keys (instance_a_3_4.md: 3.4.3.1.4). The key order is the order of a `dict` update (Q08.1).
    Preconditions: `merged` is the result of `merge_settings()` (layer 1), not the settings of another instance;
    `set_args` holds the set settings of all layers of the instance in layer order, for example
    `{**_FORCED_ARGS, **<layer-3 settings>}` for B; `set_args` and `removed_args` are disjoint, because a key that is
    both set and removed would give a flag that the settings do not have. The values of `set_args` are immutable,
    because the result does not copy them.
    """
    # No other field shares the `args` of `merged`, so a change of `args` changes no other field of the copy.
    settings = copy.deepcopy(dict(merged))
    args = settings.setdefault("args", {})
    args.update(set_args)
    for key in removed_args:
        args.pop(key, None)
    return InstanceSettings(
        settings=settings,
        expected_flags=build_flags(settings["model"], set_args),
        expected_fields=[*set_args, *removed_args],
    )


def _check_fields(mapping: Mapping[Any, Any], source: str) -> None:
    unknown = [field for field in mapping if type(field) is not str or field not in EXPERIMENT_FIELDS]
    if unknown:
        raise ValueError(
            f"{source} has fields that are not permitted: {unknown!r}; "
            f"the permitted fields are {sorted(EXPERIMENT_FIELDS)!r} (TD30)"
        )


def _plain_keys(mapping: Mapping[Any, Any], where: str, rule: str) -> dict[Any, Any]:
    """Return a new `dict` with the items of `mapping`, in which each key of a subclass of `str` is an exact `str`.

    The merge and the checks find keys by their text, and a subclass can have its own equality. Two keys with one text
    raise `ValueError`, because one of them would disappear. Other keys stay, and the caller checks them.
    """
    plain = {}
    # dict() keeps the order of the mapping, also for an OrderedDict, whose dict.items() can give another order.
    for key, value in dict(mapping).items():
        if issubclass(type(key), str):
            key = str.__str__(key)
        if key in plain:
            raise ValueError(f"`{where}` has more than one key with the text {key!r} ({rule})")
        plain[key] = value
    return plain


def _merge_args(merged: Mapping[str, Any], override: Any) -> dict[str, Any]:
    """Return a new `dict`: the `args` of `merged` with the mapping `override` merged key by key
    (test_definition_3_1.md: 3.1.3.3). The values are not copied."""
    if not issubclass(type(override), Mapping):
        raise TypeError(f'`overrides["args"]` must be a mapping or None, not {type(override).__name__} (TD30)')
    if "args" not in merged:
        args = {}
    elif issubclass(type(merged["args"]), Mapping):
        args = _plain_keys(merged["args"], "args", "HL160")
    else:
        raise TypeError(
            f'the `args` of the entry must be absent or a mapping when `overrides["args"]` is a mapping, '
            f"not {type(merged['args']).__name__} (TD30)"
        )

    for key, value in _plain_keys(override, "args", "HL160").items():
        if value is None:
            args.pop(key, None)
        else:
            args[key] = value
    return args


def _checked_copy(settings: Mapping[str, Any]) -> dict[str, Any]:
    """Check the merged xDiT settings and return a copy of them (test_definition_3_1.md: 3.1.4).

    The checks of the types come first, because the copy converts each value to its exact built-in type. The other checks
    use the copy, so they describe the values that the caller gets.
    """
    for field in ("name", "model"):
        if field not in settings:
            raise ValueError(f"the merged xDiT settings have no `{field}` (TD30)")
        if not issubclass(type(settings[field]), str):
            raise TypeError(f"`{field}` must be a str, not {type(settings[field]).__name__} (TD30)")
    if "args" in settings:
        args = settings["args"]
        if not issubclass(type(args), dict):
            raise TypeError(f"`args` must be a mapping, not {type(args).__name__} (TD30)")
        for key in args:
            if not issubclass(type(key), str):
                raise TypeError(f"the `args` key {key!r} must be a str, not {type(key).__name__} (TD30)")
    if "runner" in settings and not issubclass(type(settings["runner"]), str):
        raise TypeError(f'`runner` must be absent or "xdit", not {type(settings["runner"]).__name__} (HL20)')
    num_gpus = settings.get("num_gpus")
    if num_gpus is not None and (issubclass(type(num_gpus), bool) or not issubclass(type(num_gpus), int)):
        raise TypeError(f"`num_gpus` must be None or a positive int, not {type(num_gpus).__name__} (HL120)")

    # For `tags`, `entrypoint` and `revision`, this is the only check: their meaning is not checked, only their transport
    # as strict JSON (test_definition_3_1.md: 3.1.4.6).
    copied = {field: _checked_json_copy(value, field, {}) for field, value in settings.items()}

    if not copied["model"]:
        raise ValueError("`model` must not be empty (TD30)")
    if "" in copied.get("args", {}):
        raise ValueError("an `args` key must not be empty (TD30)")
    if copied.get("runner", "xdit") != "xdit":
        raise ValueError(f'`runner` must be absent or "xdit", not {copied["runner"]!r} (HL20)')
    if copied.get("num_gpus") is not None and copied["num_gpus"] < 1:
        raise ValueError(f"`num_gpus` must be None or a positive int, not {copied['num_gpus']} (HL120)")
    return copied


def _checked_json_copy(value: Any, where: str, copies: dict[int, Any]) -> Any:
    """Return a copy of `value` that is a strict-JSON value (HL160; test_definition_3_1.md: 3.1.4.3, 3.1.4.6).

    Permitted: `None`, `bool`, `int`, finite `float`, `str`, and `list` and `dict` with `str` keys whose items are
    permitted, and objects of their subclasses. The copy holds only the exact types. Another type raises `TypeError`; a
    non-finite `float`, a container that contains itself and a `dict` in which two keys have the same text raise
    `ValueError`. `where` is the location of `value` in the settings, for example `args['k'][0]`, and the messages
    name it. `copies` maps the `id()` of each container of the field that the copy reached to its copy, or to `None` while
    the copy is inside it, which shows a cycle. Thus a container that a YAML alias puts in several places of one field is
    copied once: a copy for each place can need exponential memory. Each field has its own `copies`, so two fields share
    nothing, and a change of `args` changes no other field (_facts/layer-args-alias.md). Reason for the rules: the settings travel as strict JSON to the
    launcher, and strict JSON keeps only these types and finite floats, and no cycles.

    `copy.deepcopy` is not used: it runs the copy method of a subclass, which can raise, give another value or return the
    object itself (_facts/deepcopy-other-value.md).
    """
    kind = type(value)
    if value is None or kind is bool:
        return value
    # The methods of the built-in types convert an object of a subclass without its own code.
    if issubclass(kind, int):
        return int.__int__(value)
    if issubclass(kind, str):
        return str.__str__(value)
    if issubclass(kind, float):
        number = float.__float__(value)
        if not math.isfinite(number):
            raise ValueError(f"`{where}` is {number!r}; a float in the xDiT settings must be finite (HL160)")
        return number
    if not issubclass(kind, (list, dict)):
        raise TypeError(
            f"`{where}` has the type {kind.__name__}; a value in the xDiT settings must be None, a bool, an "
            f"int, a finite float, a str, a list or a dict with str keys (HL160)"
        )
    if id(value) in copies:
        if copies[id(value)] is None:
            raise ValueError(f"`{where}` contains itself; a value in the xDiT settings must have no cycle (HL160)")
        return copies[id(value)]
    copies[id(value)] = None
    if issubclass(kind, list):
        copied = [_checked_json_copy(item, f"{where}[{i}]", copies) for i, item in enumerate(list.__iter__(value))]
    else:
        copied = {}
        for key, item in _plain_keys(value, where, "HL160").items():
            if type(key) is not str:
                raise TypeError(f"`{where}` has the key {key!r}; a dict in the xDiT settings must have str keys (HL160)")
            copied[key] = _checked_json_copy(item, f"{where}[{key!r}]", copies)
    copies[id(value)] = copied
    return copied
