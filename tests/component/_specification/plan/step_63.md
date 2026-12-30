# Step 63: Configuration types and parameter validation

Plan rules: [plan.md](../plan.md). Stage overview: [stage_5_test_definition.md](stage_5_test_definition.md).

1. **Type and goal.** `code`. Implement the public value types `harness.Tolerance`, `harness.Deadlines` and
   `harness.Reference`, and the functions that check the parameters `yaml_path`, `entry`, `components`,
   `fidelity_check_override`, `deadlines` and `reference` of the configuration call and copy its mapping parameters
   other than `overrides`. Step 64 calls these functions in the order of
   [test_definition_1.md](../test_definition_1.md): 1.9.1.
2. **Prerequisites.** Step 02 (the package `harness`). Step 33 (`REFERENCE_DTYPES` of `harness/reference_dtype.py`). Step 62 (gate; this step needs the answers to Q63.1 and Q63.2
   and no shared entity of Step 62). Step 01 (gate; E01.1 and E01.2 for the tests, and the answer to Q08.2, which
   [step_08.md](step_08.md): 5 holds). Step 32 (gate; only E32.3.2.4, the one place of the permitted dtype names) and Step
   52 (gate; only E52.2, which says who resolves a `None` deadline to the default of A or B and which step holds the
   table of the defaults).
3. **Target files.**
   1. `xDiT/tests/component/harness/config_types.py` (suggested).
   2. `<harness tests>/test_config_types.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: [requirements_TD.md](../requirements_TD.md): TD10, TD100, [requirements_TM.md](../requirements_TM.md): TM10, TM50, [requirements_IA.md](../requirements_IA.md): IA50, [requirements_IB.md](../requirements_IB.md): IB10.1, IB70, IB80, [requirements_HL.md](../requirements_HL.md): HL150,
      [requirements_UC.md](../requirements_UC.md): UC4, UC10.
   2. Up-to-date specification: test_definition_1.md: 1.3, 1.8, 1.9.1, 1.9.3, [test_definition_2_2.md](../test_definition_2_2.md): 2.2, [test_definition_4.md](../test_definition_4.md): 4, [test_definition_5_1.md](../test_definition_5_1.md): 5.1, [test_definition_6.md](../test_definition_6.md): 6 and [test_definition_8.md](../test_definition_8.md): 8.
   3. Handover notes: [su_pytest_integration.md](../../su_pytest_integration.md): 11; [su_processes.md](../../su_processes.md): 8.
   4. Design basis: none.
5. **Answers to single-step questions.**
   1. Q63.1: not answered (asked in Step 62).
   2. Q63.2: yes. The general rule of test_definition_1.md: 1.9.3.4 applies to `abs`
      and `rel`: a `bool` is a `TypeError`, and a value of the right type outside its range is a `ValueError`
      (answered in Step 01 with Q08.2).
6. **Scope and key invariants.**
   1. `harness.Tolerance` is a `typing.NamedTuple` with the fields `abs` and `rel`. The default of each field is
      `1e-10` (test_definition_5_1.md: 5.1.3; TM10, TM50).
   2. A tolerance value is a finite `int` or `float` that is not negative and not a `bool`. The value 0 is valid: the
      harness does not reject it, and the user is responsible
      (test_definition_5_1.md: 5.1.4).
   3. `harness.Deadlines` is a frozen dataclass with the keyword-only fields `loading`, `run`, `after_run`, `cleanup`,
      `call` and `since_last_record`. Each field is a positive `datetime.timedelta`, or `None` (the default) for the
      default deadline of the instance. The checks during collection are the types and the positive values
      (test_definition_6.md: 6.1-6.2, 6.4).
   4. The default deadlines of A and of B are the values of the table of
      test_definition_6.md: 6.1 (TD100). E52.2 says which part of the harness replaces
      `None` by a default, and which step holds the table of the defaults. If the location of E52.2 gives the table
      to the pytest side, this step holds it. If it gives the table to the launcher, the step of Stage 4 that E52.2
      names holds it, and this step has no copy of the values.
   5. `harness.Reference` is a frozen dataclass with these keyword-only fields
      (test_definition_4.md: 4; IB70):
      1. `dtype`: one of `"float32"` (the default), `"bfloat16"` and `"float16"`. The set of these names exists one
         time for this step and for `InstanceB.__init__()` (Step 34), at the place that E32.3.2.4 defines;
      2. `self_attention_backend`: the default is `"sdpa_efficient"` (IB80);
      3. `cross_attention_backend`: `None` (the default) or a backend name;
      4. `fidelity_check_override`: a mapping from a component path to a `bool`, or `None` (the default);
      5. `deadlines`: a `harness.Deadlines` or `None` (the default).
   6. The checks of `harness.Reference` are the types of the fields, the value of `dtype`, and that each backend name
      is a non-empty `str` (or `None` for `cross_attention_backend`). The harness does not check the backend names
      against xDiT (test_definition_4.md: 4). The step does not change the layer-3
      builder of Step 33: E32.1.2.8 gives the form in which the builder gets the parameters of B, and Step 76
      gives the fields of `harness.Reference` to the builder in that form.
   7. `components` is a non-empty mapping with `str` keys. Each value is a mapping with `str` keys and
      `harness.Tolerance` values, and a value can be an empty mapping. The step does not check the syntax of the
      output names (test_definition_5_1.md: 5.1.7). The syntax check of the component
      paths belongs to Step 64 (test_definition_1.md: 1.9.1.6).
   8. `fidelity_check_override` and `reference.fidelity_check_override`: each key must be a key of `components`, and
      each value must be a `bool`. A path that is not a key has the flag `False` in A and the flag of A in B
      (test_definition_8.md: 8.2-8.4; IA50).
   9. Copies (test_definition_2_2.md: 2.2.8): a mapping parameter is a
      `collections.abc.Mapping`. The step converts `components` and each of its values, `fidelity_check_override` and
      `reference.fidelity_check_override` to `dict` objects with `dict()`, so that a `types.MappingProxyType` works
      and no configuration keeps a reference to a mutable value of the caller. The copy of `overrides` is a part of
      the merge ([test_definition_3_1.md](../test_definition_3_1.md): 3.1.3) and belongs to Step 08. This step does not
      copy `overrides` again.
   10. A value of a wrong type raises `TypeError`, and every other error raises `ValueError`. A check tests the type
       of a value before it uses the value (test_definition_1.md: 1.9.3, 1.9.3.1).
       The step gives one function for each group of rules (test_definition_2_2.md: 2.2, test_definition_4.md: 4, test_definition_5_1.md: 5.1, test_definition_6.md: 6 and test_definition_8.md: 8), so that Step 64 can call
       them in the order that Q64.1 gives and can add the module, the class and the rule to the message (test_definition_1.md:
       1.9.3.2).
   11. The module imports no torch and no xfuser at module level. Reasons: the decorator imports it during
       collection (test_definition_1.md: 1.8 and test_definition_4.md: 4;
       su_pytest_integration.md: 11), and the values of `dtype` are strings for
       this reason (test_definition_4.md: 4.1).
   12. The types of the two parameters that are not mappings and not harness types
       (test_definition_2_2.md: 2.2.1-2.2.2): `yaml_path` is a `str`, an
       `os.PathLike` or `None`, and `entry` is a `str` or `None`. The rule "only one of `yaml_path` and `entry` is
       set" (test_definition_3_1.md: 3.1.1.3) is in the step that the location of E01.6 names (Step 05 or Step 08), and the check
       that `overrides` is a mapping (test_definition_3_1.md: 3.1.3.1) is in Step 08.
   13. Not in this step: the decorator, the class rules, the registry and the lazy exports (Step 64); the merged xDiT
       settings (Step 08); the settings of B from `harness.Reference` (Step 33); the use of the tolerances in the
       checks (Step 69).
7. **Estimated production code lines.** About 135, and about 15 more if the location of E52.2 gives the table of
   the defaults to this step.
8. **Required tests.**
   1. `Tolerance`: the defaults; a `bool`, a negative value, NaN and an infinite value are errors; `0` and an `int`
      are valid.
   2. `Deadlines`: the defaults; a zero and a negative `timedelta` and a value of another type are errors. If the
      location of E52.2 gives the table of the defaults to this step: the twelve default values of A and of B of
      test_definition_6.md: 6.1.
   3. `Reference`: the defaults; the three valid values of `dtype` and another value; an empty backend name; `None`
      and a name for `cross_attention_backend`; wrong field types.
   4. `components`: an empty mapping and a value that is not a mapping are errors; an empty inner mapping is valid; a
      key that is not a `str` and a value that is not a `harness.Tolerance` are errors.
   5. Flags: a key that is not a key of `components` and a value that is not a `bool` are errors, for A and for B;
      B takes the flag of A for a path without a key, and its own flag for a path with a key.
   6. Copies: a change of a mapping of the caller after the call does not change the checked values, and a
      `types.MappingProxyType` is accepted.
   7. The split between `TypeError` and `ValueError` for each rule, with the answers to Q08.2 and Q63.2.
   8. `yaml_path` and `entry`: a `str`, an `os.PathLike` object and `None` are valid for `yaml_path`, a `str` and
      `None` for `entry`, and a value of another type is a `TypeError`, also `True` and `1` for `yaml_path`. Reason
      for these two cases: `open()` takes an `int`, also a `bool`, as a file descriptor, and the entry helper of Step
      08 reads from it and closes it at the end of its `with` block (for `True` and `1`, the standard output), so the
      type check must reject them before the entry helper runs.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_config_types.py`, with the working directory and the options
      that Step 01 records.
   2. Checklist:
      1. the field names, the defaults and the keyword-only frozen dataclasses agree with
         test_definition_4.md: 4, test_definition_5_1.md: 5.1 and test_definition_6.md: 6;
      2. the place of the checks agrees with the answer to Q63.1;
      3. no check goes beyond the rules of test_definition_2_2.md: 2.2, test_definition_4.md: 4, test_definition_5_1.md: 5.1, test_definition_6.md: 6 and test_definition_8.md: 8;
      4. the module imports no torch and no xfuser at module level;
      5. a value of a wrong type raises `TypeError` and every other error raises `ValueError`, with the answers to
         Q08.2 and Q63.2;
      6. no checked value keeps a reference to a mutable mapping of the caller, and the step does not copy
         `overrides`.
