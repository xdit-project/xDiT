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
    order of a `dict` update and shares no mutable value with the arguments, which stay unchanged. Copying uses
    `copy.deepcopy` as test_definition_2_2.md: 2.2.8 requires, so a value that it cannot copy raises the error of `copy.deepcopy`.
    `entry` is the result of `read_entry()`, so it is a `dict`, and its `args`, if it is a mapping, is a `dict`;
    the result is then a `dict` whose `args`, if present, is a `dict`.
    """
    if overrides is None:
        overrides = {}
    if not isinstance(overrides, Mapping):
        raise TypeError(f"`overrides` must be a mapping or None, not {type(overrides).__name__} (TD30)")
    overrides = dict(overrides)
    _check_fields(entry, "the entry")
    _check_fields(overrides, "`overrides`")

    merged = copy.deepcopy(dict(entry))
    for field, value in overrides.items():
        if field == "args" and value is not None:
            merged["args"] = _merge_args(merged, value)
        elif value is None:
            merged.pop(field, None)
        else:
            merged[field] = copy.deepcopy(value)

    _check_settings(merged)
    return merged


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
    unknown = [field for field in mapping if field not in EXPERIMENT_FIELDS]
    if unknown:
        raise ValueError(
            f"{source} has fields that are not permitted: {unknown!r}; "
            f"the permitted fields are {sorted(EXPERIMENT_FIELDS)!r} (TD30)"
        )


def _merge_args(merged: Mapping[str, Any], override: Any) -> dict[str, Any]:
    """Return the `args` of `merged` with the mapping `override` merged key by key (test_definition_3_1.md: 3.1.3.3)."""
    if not isinstance(override, Mapping):
        raise TypeError(f'`overrides["args"]` must be a mapping or None, not {type(override).__name__} (TD30)')
    if "args" not in merged:
        args = {}
    elif isinstance(merged["args"], Mapping):
        args = dict(merged["args"])
    else:
        raise TypeError(
            f'the `args` of the entry must be absent or a mapping when `overrides["args"]` is a mapping, '
            f"not {type(merged['args']).__name__} (TD30)"
        )

    for key, value in dict(override).items():
        if value is None:
            args.pop(key, None)
        else:
            args[key] = copy.deepcopy(value)
    return args


def _check_settings(settings: Mapping[str, Any]) -> None:
    """Check the merged xDiT settings (test_definition_3_1.md: 3.1.4); the type of each value comes first."""
    for field in ("name", "model"):
        if field not in settings:
            raise ValueError(f"the merged xDiT settings have no `{field}` (TD30)")
        if not isinstance(settings[field], str):
            raise TypeError(f"`{field}` must be a str, not {type(settings[field]).__name__} (TD30)")
    if not settings["model"]:
        raise ValueError("`model` must not be empty (TD30)")

    if "args" in settings:
        args = settings["args"]
        if not isinstance(args, Mapping):
            raise TypeError(f"`args` must be a mapping, not {type(args).__name__} (TD30)")
        for key, value in args.items():
            if not isinstance(key, str):
                raise TypeError(f"the `args` key {key!r} must be a str, not {type(key).__name__} (TD30)")
            if not key:
                raise ValueError("an `args` key must not be empty (TD30)")
            _check_json_value(value, f"args[{key!r}]")

    if "runner" in settings:
        runner = settings["runner"]
        if not isinstance(runner, str):
            raise TypeError(f'`runner` must be absent or "xdit", not {type(runner).__name__} (HL20)')
        if runner != "xdit":
            raise ValueError(f'`runner` must be absent or "xdit", not {runner!r} (HL20)')

    num_gpus = settings.get("num_gpus")
    if num_gpus is not None:
        if isinstance(num_gpus, bool) or not isinstance(num_gpus, int):
            raise TypeError(f"`num_gpus` must be None or a positive int, not {type(num_gpus).__name__} (HL120)")
        if num_gpus < 1:
            raise ValueError(f"`num_gpus` must be None or a positive int, not {num_gpus} (HL120)")

    # The meaning of these fields is not checked, only their transport as strict JSON (test_definition_3_1.md: 3.1.4.6).
    for field in ("tags", "entrypoint", "revision"):
        if field in settings:
            _check_json_value(settings[field], field)


def _check_json_value(value: Any, where: str, path: tuple[int, ...] = ()) -> None:
    """Check that `value` is a strict-JSON value (HL160; test_definition_3_1.md: 3.1.4.3, 3.1.4.6).

    Permitted: `None`, `bool`, `int`, finite `float`, `str`, and `list` and `dict` with `str` keys whose items are
    permitted. Another type raises `TypeError`; a non-finite `float` and a container that contains itself raise
    `ValueError`. `where` is the location of `value` in the settings, for example `args['k'][0]`, and the messages
    name it. `path` holds the `id()` of the containers that enclose `value`; only these count for a cycle, so one
    container that appears twice without a cycle stays valid. Reason: the settings travel as strict JSON to the
    launcher, and strict JSON keeps only these types and finite floats, and no cycles.
    """
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"`{where}` is {value!r}; a float in the xDiT settings must be finite (HL160)")
        return
    if not isinstance(value, (list, dict)):
        raise TypeError(
            f"`{where}` has the type {type(value).__name__}; a value in the xDiT settings must be None, a bool, an "
            f"int, a finite float, a str, a list or a dict with str keys (HL160)"
        )
    if id(value) in path:
        raise ValueError(f"`{where}` contains itself; a value in the xDiT settings must have no cycle (HL160)")
    path = (*path, id(value))
    if isinstance(value, list):
        for index, item in enumerate(value):
            _check_json_value(item, f"{where}[{index}]", path)
        return
    for key, item in value.items():
        if not isinstance(key, str):
            raise TypeError(f"`{where}` has the key {key!r}; a dict in the xDiT settings must have str keys (HL160)")
        _check_json_value(item, f"{where}[{key!r}]", path)
