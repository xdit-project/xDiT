# Step 08: Merged xDiT settings and layer-2 forced settings

Plan rules: [plan.md](../plan.md). Stage overview: [stage_0_foundation_and_discovery.md](stage_0_foundation_and_discovery.md).

1. **Type and goal.** `code`. Implement the merge of a YAML entry with `overrides`, the checks of the merged
   xDiT settings (TD20, TD30, HL120, HL160), and the forced settings of layer 2 (TD90) with `expected_flags` and
   `expected_fields` for A.
2. **Prerequisites.** Step 01: E01.1, E01.2, E01.3, E01.6 and E01.7 are defined, and Q08.1 and Q08.2 are
   answered. Step 02 (the package `harness`; also `check_config_name()`, if E01.7 puts the TD80 check into this
   step). Step 05.
3. **Target files.**
   1. `xDiT/tests/component/harness/settings.py` (suggested).
   2. `<harness tests>/test_settings.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (TD20, TD30, TD40, TD60, TD80, TD90, HL120, HL160).
   2. Up-to-date specification: [test_definition.md](../test_definition.md), sections 1.9.3, 2.2.1-2.2.3, 2.2.8,
      3.1, 3.2.1, 3.2.2 and 7.1; [instance_a.md](../instance_a.md), sections 2.2.3 and 3.4.3.
   3. Handover notes: [spec_update.md](../../spec_update.md) (`pytest_integration.md`: 8, 11;
      `processes.md`: 9.1).
   4. Step 01.6: the definitions of E01.6 and E01.7.
   5. Design basis: none.
5. **Answers to single-step questions.**
   1. Q08.1: not answered (asked in Step 01).
   2. Q08.2: not answered (asked in Step 01).
6. **Scope and key invariants.**
   1. **Entry** (TD20; [test_definition.md](../test_definition.md), section 3.1.1). The helper gives the entry
      from `yaml_path` and `entry` with the reader of Step 05. If both are `None`, the entry is an empty mapping.
      If only one of them is set, the helper raises an error. A relative `yaml_path` resolves from `os.getcwd()`
      at the time of the call (section 2.2.1). E01.6 defines which of these rules are in this step.
   2. **Fields** (TD30; section 3.1.2). A field of the entry or of `overrides` that is not in the set of field
      names of Step 05 is an error, also with the value `None`.
   3. **Merge** (TD30; section 3.1.3). The merged xDiT settings are `dict` objects: a deep copy of the entry,
      changed by the copy of `overrides` (section 2.2.8).
      1. `overrides` is a mapping; `None` has the effect of an empty mapping (sections 2.2.3 and 3.1.3.1).
      2. This step makes the copies of `overrides` that section 2.2.8 defines: `dict()` for `overrides` and for
         `overrides["args"]` if it is a mapping, and `copy.deepcopy` for their values.
      3. Each field of `overrides` other than `args` replaces the field of the entry. The value `None` removes
         the field (section 3.1.3.2).
      4. `overrides["args"]` with the value `None` removes `args`. A mapping is merged key by key into the `args`
         of the entry, or into an empty mapping if the entry has no `args`; the `args` of the entry must then be
         absent or a mapping, and another value, also `None`, is a `TypeError`. A key with the value `None` is
         removed. Any other value replaces the value of the key as a whole, also a nested mapping. Another type
         of `overrides["args"]` is an error (section 3.1.3.3).
      5. The merge keeps the key order of a `dict` update: a replaced key keeps its position, and a key that the
         entry does not have goes to the end (section 3.1.3.4).
   4. **Checks** (section 3.1.4).
      1. `name`: the checks that E01.7 puts into this step.
      2. `model` is required and is a non-empty `str`.
      3. `args` is optional. If it is present, it is a mapping whose keys are non-empty strings. Each value, also
         each value in a list or in a `dict`, is `None`, a `bool`, an `int`, a finite `float`, a `str`, a `list`
         or a `dict` with `str` keys. Another type is a `TypeError`, and a non-finite `float` is a `ValueError`.
      4. `runner` is absent or `"xdit"`.
      5. `num_gpus` is absent, `None`, or a positive `int` that is not a `bool` (HL120). The answer to Q08.2
         defines the exception class for a `bool`.
      6. `tags`, `entrypoint` and `revision` have no check.
   5. **Error classes.** A value of a wrong type raises `TypeError`, and every other error raises `ValueError`.
      The code checks the type of a value before it uses the value
      ([test_definition.md](../test_definition.md), sections 1.9.3 and 1.9.3.1). The message names the rule. The
      decorator adds the module and the class (section 1.9.3.2; Step 64).
   6. **Layer 2** (TD90; section 3.2.2). In `args`, `warmup_calls` is `0`, `num_iterations` is `1` and
      `use_torch_compile` is `False`. These values replace the values of the merged xDiT settings. If the
      settings have no `args`, this layer adds it. The key order follows the answer to Q08.1. The function does
      not change the merged xDiT settings that it gets.
   7. **`expected_flags` and `expected_fields`** ([instance_a.md](../instance_a.md), section 2.2.3). The code
      that makes a layer also makes these two values ([instance_a.md](../instance_a.md), section 3.4.3.1.4;
      [spec_update.md](../../spec_update.md) `pytest_integration.md`: 8). `expected_flags` holds the flags of
      only the settings that the layers set, built with the flag function of Step 05 from the model and these
      settings, so its first two items are `--model` and the model. `expected_fields` holds the names of the
      settings that the layers set or remove, as the parser of the xDiT runner names them: for layer 2,
      `warmup_calls`, `num_iterations` and `use_torch_compile`.
   8. **Layer 3 is not in this step.** Step 33 adds the settings of B to this module. E32.1 (Step 32) holds the settings
      of layer 3 and, in E32.1.2.8, the form in which the builder of layer 3 gets the parameters of
      B. The interface of the code of items 6 and 7 lets Step 33 add layer 3 without a change for the callers
      that use A ([plan.md](../plan.md), section 3.4.1).
   9. The module imports no torch and no xfuser at module level, because the decorator uses it during collection
      ([spec_update.md](../../spec_update.md) `pytest_integration.md`: 11).
   10. This step does not implement the type checks of the other parameters of the configuration call and the
       copies of the other mapping parameters (Step 63), the order of the checks of section 1.9.1 (Step 64), and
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
   2. The checks: the checks of `name` that the location of E01.7 puts into this step (a missing `name`; a `name`
      that is not a `str`, which is a `TypeError` by section 1.9.3.1; a name that breaks TD80); a missing
      `model`, an empty `model`, and a `model` that is not a `str`; a wrong `runner`; `num_gpus` with `True` (the
      exception class of the answer to Q08.2), `0`, `-1`, `"2"`, `None` and `8`;
      `args` that is not a mapping after the merge (`TypeError`); an `args` key that is not a `str`
      (`TypeError`) and an empty `args` key (`ValueError`); values of a type that is not permitted (`tuple`,
      `set`, another object; `TypeError`), also inside a `list` and a `dict`; a `NaN` and an infinite `float`,
      also nested (`ValueError`); a nested `dict` with a key that is not a `str` (`TypeError`).
   3. Layer 2: it replaces existing values of the three settings; it adds `args` when the settings have none; the
      key order of Q08.1; `expected_flags` (it starts with `--model` and the model, and `use_torch_compile` gives
      no flag) and `expected_fields`; the merged xDiT settings stay unchanged.
   4. In a fresh interpreter: the import of the module loads no `torch` and no `xfuser` module.
   5. The tests of the three entry rules whose place E01.6 defines: `yaml_path=None` with `entry=None` gives an
      empty mapping; only one of `yaml_path` and `entry` set is an error; an item of the top-level list that is
      not a mapping is skipped ([test_definition.md](../test_definition.md), sections 3.1.1.1-3.1.1.3). The test
      of a rule is in this step if the location of E01.6 puts the rule into this step. Otherwise Step 05 holds
      the test (Step 05.8.5).
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_settings.py` (suggested path; location from Step 01),
      started as E01.1 defines.
   2. Checklist:
      1. the merge, the key order and the split between `TypeError` and `ValueError` agree with
         [test_definition.md](../test_definition.md), sections 1.9.3 and 3.1;
      2. the place of the `name` checks agrees with E01.7, and the place of the entry rules agrees with E01.6;
      3. layer 2, `expected_flags` and `expected_fields` agree with
         [test_definition.md](../test_definition.md), section 3.2.2, and [instance_a.md](../instance_a.md),
         section 2.2.3;
      4. the code keeps no reference to a mutable value of the caller;
      5. no import of torch or xfuser.
