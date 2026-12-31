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

# The `args` keys that layer 3 removes in B, so that each of them gets the default of the xDiT parser. The groups and
# their order are those of instance_b_new.md: 1.3, which gives the reason for each group. The keys are also the parser
# `dest` names (instance_b_new.md: 1.5).
_REMOVED_ARGS_B = (
    # No quantization.
    "gemm_config",
    "use_fp8_text_encoder",
    "fp8_precision_override_prefix_patterns",
    "fp8_precision_override_suffix_patterns",
    "use_fp8_gemms",
    "use_fp4_gemms",
    "use_int8_gemms",
    # No step cache.
    "cache_method",
    "cache_config",
    "use_teacache",
    "use_fbcache",
    # No FP8 communication.
    "use_fp8_comms",
    "fp8_comms_scale",
    "fp8_comms_safety_factor",
    # No hybrid schedules.
    "use_hybrid_attn_schedule",
    "hybrid_attn_schedule",
    "hybrid_attn_low_precision_backend",
    "hybrid_attn_high_precision_backend",
    "num_hybrid_attn_high_precision_steps",
    "use_hybrid_gemm_schedule",
    "num_hybrid_gemm_high_precision_steps",
    # No custom all-to-all transport.
    "attention_a2a",
    "attention_a2a_hadamard",
    "attention_a2a_output",
    "ulysses_a2a",
    "ulysses_sdma_head_groups",
    "ulysses_sdma_group_streams",
    "ulysses_sdma_overlap_qkv",
    # No backend-specific attention options.
    "solattn_beta",
    "solattn_beta_schedule",
    "solattn_tilt_rank",
    "sparseattn_block_size",
    "mha_v4_kv_splits",
    "use_sparseattn_head_balance",
    "use_spargeattn_head_balance",
    # No options of the sparse backends.
    "spargeattn_simthreshold",
    "spargeattn_cdfthreshold",
    "spargeattn_reorder_sequence",
    "use_spargeattn_static_block_mask",
    "sol_attn_tau",
    "sol_attn_thresh_type",
    "sol_attn_kv_splits",
    "sol_attn_sink_tokens",
    "sol_attn_sink_start",
    "vsa_block_size",
    "vsa_top_k",
    "vsa_top_k_ratio",
    "vsa_drop_rates",
    "vsa_prob_threshold",
    "vsa_reorder_sequence",
    "use_vsa_static_block_mask",
    "use_vsa_first_frame_mask",
    "vsa_collect_density",
    "bsa_sparsity",
    "bsa_cdf_threshold",
    "use_ssta_sparse_text_to_image",
    # No separate window backend.
    "vdn_window_backend",
)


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
    order of a `dict` update. It shares no `list` or `dict` with the arguments, which stay unchanged, or between two of
    its fields. A value that the merge replaces or removes is not checked. `entry` is the result of `read_entry()`, so
    its `args`, if it is a mapping, is a `dict`.
    """
    if overrides is None:
        overrides = {}
    if not issubclass(type(overrides), Mapping):
        raise TypeError(f"`overrides` must be a mapping or None, not {type(overrides).__name__} (TD30)")
    # The check reads the converted `dict`, because the iteration of another mapping can give other keys than dict() takes.
    overrides = dict(overrides)
    _check_fields(entry, "the entry")
    _check_fields(overrides, "`overrides`")

    merged = dict(entry)
    for field, value in overrides.items():
        if field == "args" and value is not None:
            merged["args"] = _merge_args(merged, value)
        elif value is None:
            merged.pop(field, None)
        else:
            merged[field] = value

    # The check comes before the copy: it permits only exact built-in types, which `copy.deepcopy` copies without code of
    # the caller. Each field gets its own copy, because one copy of all fields keeps an object that a YAML alias puts in
    # two fields, and a later change of `args` would then change the other field (_facts/layer-args-alias.md).
    _check_settings(merged)
    return {field: copy.deepcopy(value) for field, value in merged.items()}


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


def instance_settings_b(
    merged: Mapping[str, Any], *, self_attention_backend: str, cross_attention_backend: str | None
) -> InstanceSettings:
    """Return the xDiT settings of B: `merged`, the result of `merge_settings()`, with layers 2 and 3.

    Layer 3 follows instance_b_new.md: 1. With `None` for `cross_attention_backend`, xDiT uses the self-attention
    backend of B also for cross-attention, also if `merged` sets the key `cross_attention_backend` (IB80). The names of
    the backends are not checked. An `args` key with another spelling of an option, for example with `-`, stays, and
    its value can replace a value of the layers in the parse. The rank must find this (test_definition_3_2.md: 3.2.4).
    No check exists yet, so a direct run gives no error for such a key.
    """
    set_args = {**_FORCED_ARGS, "attention_backend": self_attention_backend}
    removed_args = _REMOVED_ARGS_B
    if cross_attention_backend is None:
        removed_args += ("cross_attention_backend",)
    else:
        set_args["cross_attention_backend"] = cross_attention_backend
    # Set and not removed, for the reason in instance_b_new.md: 1.2.
    set_args["gemm_quantization"] = "none"
    return _apply_layers(merged, set_args, removed_args)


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
            f"the permitted fields are {sorted(EXPERIMENT_FIELDS)!r}, each as an exact str (TD30)"
        )


def _merge_args(merged: Mapping[str, Any], override: Any) -> dict[str, Any]:
    """Return a new `dict`: the `args` of `merged` with the mapping `override` merged key by key
    (test_definition_3_1.md: 3.1.3.3). The values are not copied."""
    if not issubclass(type(override), Mapping):
        raise TypeError(f'`overrides["args"]` must be a mapping or None, not {type(override).__name__} (TD30)')
    args = merged.get("args", {})
    if type(args) is not dict:
        raise TypeError(
            f'the `args` of the entry must be absent or an exact dict when `overrides["args"]` is a mapping, '
            f"not {type(args).__name__} (TD30)"
        )
    args = dict(args)
    override = dict(override)
    # Before the merge uses a key: a key of a subclass of `str` can equal another key and then replace or remove its value.
    _check_args_key_types(args)
    _check_args_key_types(override)

    for key, value in override.items():
        if value is None:
            args.pop(key, None)
        else:
            args[key] = value
    return args


def _check_args_key_types(args: Mapping[Any, Any]) -> None:
    for key in args:
        if type(key) is not str:
            raise TypeError(f"the `args` key {key!r} must be an exact str, not {type(key).__name__} (TD30)")


def _check_settings(settings: Mapping[str, Any]) -> None:
    """Check the merged xDiT settings (test_definition_3_1.md: 3.1.4); the type of each value comes first.

    The checks compare exact types. An object of a subclass, for example of a `str` enum, is not permitted: the encoder
    of `harness.json_codec` rejects it, and its own methods could change it or its copy (_facts/deepcopy-other-value.md).
    """
    for field in ("name", "model"):
        if field not in settings:
            raise ValueError(f"the merged xDiT settings have no `{field}` (TD30)")
        if type(settings[field]) is not str:
            raise TypeError(f"`{field}` must be an exact str, not {type(settings[field]).__name__} (TD30)")
    if not settings["model"]:
        raise ValueError("`model` must not be empty (TD30)")

    if "args" in settings:
        args = settings["args"]
        if type(args) is not dict:
            raise TypeError(f"`args` must be an exact dict, not {type(args).__name__} (TD30)")
        _check_args_key_types(args)
        if "" in args:
            raise ValueError("the `args` key '' must not be empty (TD30)")
        _check_json_value(args, "args", {})

    if "runner" in settings:
        runner = settings["runner"]
        if type(runner) is not str:
            raise TypeError(f'`runner` must be absent or "xdit" as an exact str, not {type(runner).__name__} (HL20)')
        if runner != "xdit":
            raise ValueError(f'`runner` must be absent or "xdit", not {runner!r} (HL20)')

    num_gpus = settings.get("num_gpus")
    if num_gpus is not None:
        if type(num_gpus) is not int:
            raise TypeError(f"`num_gpus` must be None or a positive exact int, not {type(num_gpus).__name__} (HL120)")
        if num_gpus < 1:
            raise ValueError(f"`num_gpus` must be None or a positive int, not {num_gpus} (HL120)")

    # The meaning of these fields is not checked, only their transport as strict JSON (test_definition_3_1.md: 3.1.4.6).
    for field in ("tags", "entrypoint", "revision"):
        if field in settings:
            _check_json_value(settings[field], field, {})


def _check_json_value(value: Any, where: str, containers: dict[int, bool]) -> None:
    """Check that `value` is a strict-JSON value (HL160; test_definition_3_1.md: 3.1.4.3, 3.1.4.6).

    Permitted: `None`, `bool`, `int`, finite `float`, `str`, and `list` and `dict` with `str` keys whose items are
    permitted. Another type, also a subclass of these, raises `TypeError`; a non-finite `float` and a container that
    contains itself raise `ValueError`. `where` is the location of `value` in the settings, for example `args['k'][0]`,
    and the messages name it. Reason: the settings travel as strict JSON to the launcher, and strict JSON keeps only these
    types and finite floats, and no cycles.

    `containers` maps the `id()` of each container that the check reached to whether the check is still inside it, which
    shows a cycle. A checked container is not checked again: nested YAML aliases can put one container in exponentially
    many places.
    """
    if value is None or any(type(value) is permitted for permitted in (bool, int, str)):
        return
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError(f"`{where}` is {value!r}; a float in the xDiT settings must be finite (HL160)")
        return
    if type(value) is not list and type(value) is not dict:
        raise TypeError(
            f"`{where}` has the type {type(value).__name__}; a value in the xDiT settings must be None or have "
            f"one of the exact types bool, int, float, str, list and dict (HL160)"
        )
    if id(value) in containers:
        if containers[id(value)]:
            raise ValueError(f"`{where}` contains itself; a value in the xDiT settings must have no cycle (HL160)")
        return
    containers[id(value)] = True
    for key, item in enumerate(value) if type(value) is list else value.items():
        if type(value) is dict and type(key) is not str:
            raise TypeError(
                f"`{where}` has the key {key!r} of the type {type(key).__name__}; a dict in the xDiT settings must have "
                f"exact str keys (HL160)"
            )
        _check_json_value(item, f"{where}[{key!r}]", containers)
    containers[id(value)] = False
