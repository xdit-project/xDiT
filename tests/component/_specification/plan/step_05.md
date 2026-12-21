# Step 05: CI-shared YAML reader and flag builders

Plan rules: [plan.md](../plan.md). Stage overview: [stage_0_foundation_and_discovery.md](stage_0_foundation_and_discovery.md).

1. **Type and goal.** `code`. Implement `harness/ci_shared.py`: the duplicates of the code of
   [run.py](../../../../../.ci/run.py) that the harness needs to read an entry of a CI benchmark YAML file and to
   build the command-line flags. The module is marked as shared with CI and as a subject of the CI refactoring.
2. **Prerequisites.** Step 01: E01.1, E01.2, E01.3 and E01.6 are defined, and Q05.1 and Q05.2 are answered.
   Step 02.
3. **Target files.**
   1. `xDiT/tests/component/harness/ci_shared.py` (suggested; [ci_refactoring.md](../future_work/ci_refactoring.md),
      section 1.4, names this module, so keep the name unless the user decides otherwise).
   2. `xDiT/tests/component/harness/harness_tests/cpu/test_ci_shared.py` (suggested).
4. **Authoritative references.**
   1. Requirements: TD20 ([requirements_TD.md](../requirements_TD.md)), TD30, TD50, HL120 ([requirements_HL.md](../requirements_HL.md)), HL160.
   2. Up-to-date specification: [test_definition.md](../test_definition.md), sections 3.1.1, 3.1.2, 3.1.5.5 and
      3.1.6.
   3. Notes: [ci_refactoring.md](../future_work/ci_refactoring.md), sections 1 and 2.
   4. Handover notes: [spec_update.md](../../spec_update.md) (`processes.md`: 8, 9.2;
      `pytest_integration.md`: 11).
   5. CI code: [run.py:84-93](../../../../../.ci/run.py#L84-L93),
      [run.py:201-208](../../../../../.ci/run.py#L201-L208), [run.py:543-545](../../../../../.ci/run.py#L543-L545),
      [run.py:581-606](../../../../../.ci/run.py#L581-L606), [run.py:617-623](../../../../../.ci/run.py#L617-L623).
   6. Step 01.6: the definition of E01.6.
   7. Design basis: none.
5. **Answers to single-step questions.**
   1. Q05.1: the flag builder does not check `args`. For `None`, it raises the `AttributeError` of `.items()`.
      No test covers this case.
   2. Q05.2: `read_entries()` raises `TypeError` for a top level that is not a list. The error for a file
      without a mapping with the name is a `ValueError` of the entry helper (Step 08). The decorator (Step 64)
      raises a new chained `TypeError` for a `TypeError` of the entry helper, and a new chained `ValueError` for
      each other `Exception` of the helper or of the read ([test_definition.md](../test_definition.md), sections
      1.9.3.5 and 3.1.1.3).
6. **Scope and key invariants.**
   1. **Field names.** The module gives the set of the field names of the `Experiment` class of CI: `name`,
      `tags`, `runner`, `model`, `args`, `entrypoint`, `num_gpus` and `revision`
      ([ci_refactoring.md](../future_work/ci_refactoring.md), section 2.1;
      [test_definition.md](../test_definition.md), section 3.1.2). The harness makes no `Experiment` object.
   2. **Entries of a file and selection by name** ([ci_refactoring.md](../future_work/ci_refactoring.md),
      sections 1.4, 2.2 and 2.3; [test_definition.md](../test_definition.md), section 3.1.1.2).
      1. `read_entries(path)` reads the file with `yaml.safe_load` and returns the items of the top-level list. It
         raises `TypeError` if the top level is not a list. An exception of `open()` or of `yaml.safe_load()`
         passes to the caller; the decorator raises its own exception from it
         ([test_definition.md](../test_definition.md), sections 1.9.3.2 and 1.9.3.5; Step 64).
      2. The selector by name returns a list: each item that is a mapping and has `item.get("name") == entry`. It
         checks no other item ([ci_refactoring.md](../future_work/ci_refactoring.md), section 1.5.2).
      3. The rules of the entry helper that have no counterpart in `run.py` are in `harness/settings.py` (Step
         08).
   3. **Flags.** A pure function takes the model and `args`, returns the flags, and changes none of its arguments
      ([ci_refactoring.md](../future_work/ci_refactoring.md), section 2.4.3). Its result is the result of
      [run.py:581-606](../../../../../.ci/run.py#L581-L606) ([test_definition.md](../test_definition.md), section
      3.1.6):
      1. `--model` and the model come first;
      2. then each key of `args`, in the order of `args`, gives the flag `--<key>`, without a change of the key;
      3. a `bool`, which the function tests before the other types: `True` gives the flag alone, and `False`
         gives nothing;
      4. a `list`: the flag and `str(item)` for each item; an empty list gives nothing;
      5. a `dict`: the flag and one `json.dumps(value)` string; an empty `dict` gives nothing;
      6. any other value, also `None`: the flag and `str(value)`.
   4. **`json.dumps` with default arguments.** The call for a `dict` is `json.dumps(value)` with default
      arguments, as [run.py:602](../../../../../.ci/run.py#L602-L602). Rationale: a duplicate gives the same
      result as its counterpart for each input that the harness accepts
      ([ci_refactoring.md](../future_work/ci_refactoring.md), section 1.5). The strict JSON rule of HL160 holds
      for these inputs, because the check of [test_definition.md](../test_definition.md), section 3.1.4.3,
      rejects a non-finite `float` in `args` before a flag is built (Step 08).
   5. **Arguments of `xdit`.** A second pure function takes `num_gpus`, the model and `args`, and returns the
      arguments of `xdit`: the one argument `--nproc_per_node=<num_gpus>` if `num_gpus` is not `None`, then the
      flags of item 3 ([ci_refactoring.md](../future_work/ci_refactoring.md), section 2.5.1;
      [run.py:543-545](../../../../../.ci/run.py#L543-L545); HL120).
   6. **Marks.** The docstring or a comment of each duplicate says that the code is shared with CI and is a
      subject of the CI refactoring. It names the counterpart in `run.py` and the item of
      [ci_refactoring.md](../future_work/ci_refactoring.md), section 2 (section 1.3).
   7. The module does not import `run.py` ([ci_refactoring.md](../future_work/ci_refactoring.md), section 1.1).
      It imports no torch and no xfuser at module level, because the decorator uses it during collection
      ([spec_update.md](../../spec_update.md) `pytest_integration.md`: 11).
   8. The sources fix no function names for this module.
   9. This step does not implement the merge, the checks of the merged xDiT settings and the forced settings
      (Step 08), and it does not implement the steps of the launcher that take the torchrun options out of the
      arguments (Steps 29 and 55).
7. **Estimated production code lines.** About 80-90.
8. **Required tests.**
   1. `read_entries()`: a file that does not exist, a file that is not valid YAML, a top level that is not a list
      (`TypeError`), and a valid file. The selector: a name that no mapping has (an empty list), several items
      with the name, a wrong entry that is not selected (no error), and a valid entry.
   2. The flag functions, with expected lists written out in the tests: the order of the keys, `True` and
      `False`, empty and non-empty `list` and `dict`, a `None` value (`--<key> None`), `int`, `float` and `str`
      values, `num_gpus` set and `None`, and arguments that the functions do not change.
   3. None for Q05.1: no test covers an `args` that is `None` (item 5.1).
   4. In a fresh interpreter: `import harness.ci_shared` loads no `torch` and no `xfuser` module.
   5. An item of the top-level list that is not a mapping: the selector does not select it, and no error occurs
      ([ci_refactoring.md](../future_work/ci_refactoring.md), section 1.5.2). Step 08.8.5 holds the tests of the
      other entry rules.
9. **Verification command and reviewer checklist.**
   1. Command, started in `xDiT/tests/component/harness/harness_tests/`:
      `python -m pytest cpu/test_ci_shared.py` ([harness_tests.md](../harness_tests.md), section 3.3).
   2. Checklist:
      1. each flag rule gives the result of [run.py:581-606](../../../../../.ci/run.py#L581-L606), and
         `json.dumps` has default arguments;
      2. each duplicate has the mark of item 6.6;
      3. the module holds only code that has a counterpart in `run.py`
         ([ci_refactoring.md](../future_work/ci_refactoring.md), section 1.4);
      4. no import of `run.py`, torch or xfuser.
