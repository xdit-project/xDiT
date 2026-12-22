# Step 08: Merged xDiT settings and layer-2 forced settings

Plan rules: [plan.md](../plan.md). Stage overview: [stage_0_foundation_and_discovery.md](stage_0_foundation_and_discovery.md).

1. **Type and goal.** `code`. Implement the merge of a YAML entry with `overrides`, the checks of the merged
   xDiT settings ([requirements_TD.md](../requirements_TD.md): TD20, TD30, [requirements_HL.md](../requirements_HL.md): HL120, HL160), and the forced settings of layer 2 (TD90) with `expected_flags` and
   `expected_fields` for A.
2. **Prerequisites.** Step 01: E01.1, E01.2, E01.3, E01.6 and E01.7 are defined, and Q05.2, Q08.1 and Q08.2 are
   answered. Step 02 (the package `harness`). Step 05.
3. **Target files.**
   1. `xDiT/tests/component/harness/settings.py` (suggested; [future_work/ci_refactoring.md](../future_work/ci_refactoring.md): 1.4, names this module, so keep the name unless the user decides otherwise).
   2. `xDiT/tests/component/harness/harness_tests/cpu/test_settings.py` (suggested).
4. **Authoritative references.**
   1. Requirements: TD20, TD30, TD40, TD60, TD80, TD90, HL120, HL160.
   2. Up-to-date specification: [test_definition_1.md](../test_definition_1.md): 1.9.3, [test_definition_2_2.md](../test_definition_2_2.md): 2.2.1-2.2.3, 2.2.8, [test_definition_3_1.md](../test_definition_3_1.md): 3.1, [test_definition_3_2.md](../test_definition_3_2.md): 3.2.1-3.2.2 and [test_definition_7.md](../test_definition_7.md): 7.1; [instance_a_2_2.md](../instance_a_2_2.md): 2.2.3, [instance_a_3_4.md](../instance_a_3_4.md): 3.4.3.
   3. Handover notes: [su_pytest_integration.md](../../su_pytest_integration.md): 8, 11;
      [su_processes.md](../../su_processes.md): 9.1.
   4. [step_01.md](step_01.md): 6: the definitions of E01.6 and E01.7. Notes: future_work/ci_refactoring.md: 1.4 (the rules of the entry helper).
   5. Design basis: none.
5. **Answers to single-step questions.**
   1. Q08.1: layer 2 changes `args` with the key order of a `dict` update: a key that `args` already has keeps its
      position, and a new key goes to the end. Layer 3 does the same (test_definition_3_2.md: 3.2).
   2. Q08.2: a `bool` for `num_gpus` is a `TypeError`. The general rule: a `bool` where a rule says "not a `bool`"
      is a `TypeError`, and a value of the right type outside its range is a `ValueError`
      (test_definition_1.md: 1.9.3.4). This also answers Q63.2 (Step 62).
   3. Q05.2 ([step_05.md](step_05.md): 5.2): no mapping with the name `entry` is a `ValueError` of the entry helper
      (test_definition_3_1.md: 3.1.1.3).
6. **Scope and key invariants.**
   1. **Entry** (TD20; test_definition_3_1.md: 3.1.1). The helper gives the entry
      from `yaml_path` and `entry` with the reader of Step 05. If both are `None`, the entry is an empty mapping.
      If only one of them is set, the helper raises an error. A relative `yaml_path` resolves from `os.getcwd()`
      at the time of the call (test_definition_2_2.md: 2.2.1). The helper is in `harness/settings.py`
      (future_work/ci_refactoring.md: 1.4). It calls `read_entries()` and the
      selector of Step 05. Only one of `yaml_path` and `entry` set, and an empty list from the selector, are a
      `ValueError`. If the selector returns several items, the helper may return any of them (test_definition_3_1.md: 3.1.1).
   2. **Fields** (TD30; test_definition_3_1.md: 3.1.2). A field of the entry or of `overrides` that is not in the set of field
      names of Step 05 is an error, also with the value `None`.
   3. **Merge** (TD30; test_definition_3_1.md: 3.1.3). The merged xDiT settings are a `dict` with the fields of the
      entry, changed by `overrides`, then checked and copied. A value that the merge replaces or removes is not checked or copied.
      1. `overrides` is a mapping; `None` has the effect of an empty mapping (test_definition_2_2.md: 2.2.3 and test_definition_3_1.md: 3.1.3.1).
      2. This step makes the copies of `overrides` that test_definition_2_2.md: 2.2.8 defines: `dict()` for `overrides` and for
         `overrides["args"]` if it is a mapping, before the checks of their keys, and `copy.deepcopy` for their values after the checks.
      3. Each field of `overrides` other than `args` replaces the field of the entry. The value `None` removes
         the field (test_definition_3_1.md: 3.1.3.2).
      4. `overrides["args"]` with the value `None` removes `args`. A mapping is merged key by key into the `args`
         of the entry, or into an empty mapping if the entry has no `args`; the `args` of the entry must then be
         absent or an exact `dict`, and another value, also `None`, is a `TypeError`. A key with the value `None` is
         removed. Any other value replaces the value of the key as a whole, also a nested mapping. Another type
         of `overrides["args"]` is an error (test_definition_3_1.md: 3.1.3.3).
      5. The merge keeps the key order of a `dict` update: a replaced key keeps its position, and a key that the
         entry does not have goes to the end (test_definition_3_1.md: 3.1.3.4).
   4. **Checks** (test_definition_3_1.md: 3.1.4).
      1. `name` is present, otherwise `ValueError`, and it is a `str`, otherwise `TypeError` (test_definition_1.md: 1.9.1.3 and
         test_definition_3_1.md: 3.1.4.1). This step does not call `check_config_name()`: the decorator checks TD80 (test_definition_1.md: 1.9.1.5; Step
         64).
      2. `model` is required and is a non-empty `str`.
      3. `args` is optional. If it is present, it is a mapping whose keys are non-empty strings. Each value, also
         each value in a list or in a `dict`, is `None`, a `bool`, an `int`, a finite `float`, a `str`, a `list`
         or a `dict` with `str` keys. Another type is a `TypeError`, and a non-finite `float` is a `ValueError`.
         A value that contains itself is a `ValueError`.
      4. `runner` is absent or `"xdit"`.
      5. `num_gpus` is absent, `None`, or a positive `int` that is not a `bool` (HL120). The answer to Q08.2
         answers that a `bool` is a `TypeError`.
      6. `tags`, `entrypoint` and `revision`: no check of their meaning. A present value follows the rules of item:
         6.4.3 for a value of `args` (test_definition_3_1.md: 3.1.4.6).
      7. The checks compare exact types, and the merge then copies each field, so that no two fields share a `list` or a `dict`
         (test_definition_3_1.md: 3.1.4.7).
   5. **Error classes.** A value of a wrong type raises `TypeError`, and every other error raises `ValueError`.
      The code checks the type of a value before it uses the value
      (test_definition_1.md: 1.9.3, 1.9.3.1). The message names the location and the rule (test_definition_3_1.md: 3.1.4.8). The
      decorator adds the module and the class (test_definition_1.md: 1.9.3.2; Step 64).
   6. **Layer 2** (TD90; test_definition_3_2.md: 3.2.2). In `args`, `warmup_calls` is `0`, `num_iterations` is `1` and
      `use_torch_compile` is `False`. These values replace the values of the merged xDiT settings. If the
      settings have no `args`, this layer adds it. The key order is the order of a `dict` update (Q08.1). The
      function does not change the merged xDiT settings that it gets.
   7. **`expected_flags` and `expected_fields`** (instance_a_2_2.md: 2.2.3). The code
      that makes a layer also makes these two values (instance_a_3_4.md: 3.4.3.1.4;
      su_pytest_integration.md: 8). `expected_flags` holds the flags of
      only the settings that the layers set, built with the flag function of Step 05 from the model and these
      settings, so its first two items are `--model` and the model. `expected_fields` holds the names of the
      settings that the layers set or remove, as the parser of the xDiT runner names them: for layer 2,
      `warmup_calls`, `num_iterations` and `use_torch_compile`.
   8. **Layer 3 is not in this step.** Step 33 adds the settings of B to this module. E32.1 (Step 32) holds the settings
      of layer 3 and, in E32.1.2.8, the form in which the builder of layer 3 gets the parameters of
      B. The interface of the code of item: 6.6-6.7 lets Step 33 add layer 3 without a change for the callers
      that use A (plan.md: 3.4.1).
   9. The module imports no torch and no xfuser at module level, because the decorator uses it during collection
      (su_pytest_integration.md: 11).
   10. This step does not implement the type checks of the other parameters of the configuration call and the
       copies of the other mapping parameters (Step 63), the order of the checks of test_definition_1.md: 1.9.1 (Step 64), and
       the JSON transport of the settings to the launcher (E52.1 of Step 52 defines it).
7. **Estimated production code lines.** About 120-130.
8. **Required tests.**
   1. The entry and the merge: a YAML entry with overrides; overrides alone (an empty entry); the
      removal of a top-level field and of an `args` key with `None`; `overrides["args"]` with the value `None`; a
      nested `dict` that an override replaces as a whole; the key order; an entry whose `args` is `None`, with a
      mapping in `overrides["args"]` (`TypeError`); an `overrides["args"]` that is neither `None` nor a mapping
      (`TypeError`); a field that is not permitted, in the entry and in `overrides`, also with the value `None`;
      a relative `yaml_path`; a change of the caller's `overrides` after the merge does not change the result,
      and the merge does not change the caller's `overrides`; a `types.MappingProxyType` as `overrides`.
   2. The checks: a missing `name` (`ValueError`) and a `name` that is not a `str` (`TypeError`); a missing
      `model`, an empty `model`, and a `model` that is not a `str`; a wrong `runner`; `num_gpus` with `True`
      (`TypeError`, Q08.2), `0`, `-1`, `"2"`, `None` and `8`;
      `args` that is not a mapping after the merge (`TypeError`); an `args` key that is not a `str`
      (`TypeError`) and an empty `args` key (`ValueError`); values of a type that is not permitted (`tuple`,
      `set`, another object; `TypeError`), also inside a `list` and a `dict`; a `NaN` and an infinite `float`,
      also nested (`ValueError`); a nested `dict` with a key that is not a `str` (`TypeError`); permitted values
      of `tags`, `entrypoint` and `revision`, and for each of them a value of a type that is not permitted, also
      nested and also a `datetime.date` from an unquoted YAML date (`TypeError`), and a non-finite `float`
      (`ValueError`); a value that contains itself through a YAML alias, in `args` and in each of these three
      fields (`ValueError`), and a list that appears twice without a cycle (valid);
      an object of a subclass of a permitted type as a value and as a key (`TypeError`), and as a field name
      (`ValueError`); such a key in `overrides["args"]` or in the `args` of the entry that equals a key of the other, also with the value `None`; an `OrderedDict` and a `dict` subclass that must not be read as the `args` of the entry, with and without an override; a mapping whose iteration changes it and gives other keys than `dict()`; the
      order of an `OrderedDict` as `overrides["args"]`; nested aliases in one field, which need no visit or copy for each place; a value of a wrong type that cannot be copied gives the `TypeError` with its
      location and rule, and no error if the merge replaces or removes it.
   3. Layer 2: it replaces existing values of the three settings; it adds `args` when the settings have none; the
      key order of Q08.1; `expected_flags` (it starts with `--model` and the model, and `use_torch_compile` gives
      no flag) and `expected_fields`; the merged xDiT settings stay unchanged; only
      `args` changes, also if a YAML alias puts `args` into another field.
   4. In a fresh interpreter: the import of the module loads no `torch` and no `xfuser` module. The test uses `probe_imports()` of `harness/testing/import_probe.py` ([harness_tests.md](../harness_tests.md): 2.5).
   5. The entry helper: `yaml_path=None` with `entry=None` gives an empty mapping; only one of `yaml_path` and
      `entry` set is a `ValueError`; a file without a mapping with the name is a `ValueError`; several items with
      the name give one of them (test_definition_3_1.md: 3.1.1.1-3.1.1.3). step_05.md: 8.5 holds the test of an item that is not a mapping.
9. **Verification command and reviewer checklist.**
   1. Command, started in `xDiT/tests/component/harness/harness_tests/`:
      `python -m pytest cpu/test_settings.py` (harness_tests.md: 3.3).
   2. Checklist:
      1. the merge, the key order and the split between `TypeError` and `ValueError` agree with
         test_definition_1.md: 1.9.3 and test_definition_3_1.md: 3.1;
      2. the `name` checks agree with test_definition_1.md: 1.9.1.3 and test_definition_3_1.md: 3.1.4.1,
         and the entry rules agree with future_work/ci_refactoring.md: 1.4;
      3. layer 2, `expected_flags` and `expected_fields` agree with
         test_definition_3_2.md: 3.2.2, and instance_a_2_2.md: 2.2.3;
      4. the code keeps no reference to a mutable value of the caller;
      5. no import of torch or xfuser.
