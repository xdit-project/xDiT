# Step 01: Specification gate: packaging, and the single-step questions of Steps 02-12

Plan rules: [plan.md](../plan.md). Stage overview: [stage_0_foundation_and_discovery.md](stage_0_foundation_and_discovery.md).

1. **Type and goal.** `gate`. This step contains no coding. It makes the specification define how the harness is
   packaged: how pytest, the launcher and the ranks import the package `harness`, where the tests of the harness
   are, which module names pytest must not collect, where the spike scripts and the milestone driver are, and how
   the prototype and the package `harness` exist side by side. It also gets the answers to the single-step
   questions of Steps 02-12.
2. **Prerequisites.** None. This step can run before every other step.
3. **Shared entities.**
   1. **E01.1: import of the package `harness`.**
      1. Undefined:
         1. Which mechanism lets pytest import `harness` from a test file that is not directly in
            `xDiT/tests/component/`: a `conftest.py` in `xDiT/tests/component/`, a `pythonpath` setting, or an
            installed package?
         2. From which working directory, and with which options, does a pytest command of the plan start? The
            verification command of each step uses the answer.
         3. How does a rank import `harness`: from the working directory of torchrun, or from `PYTHONPATH`? Which
            code sets the directory or the variable: the milestone driver (Step 29) and the launcher (Step 58)?
         4. How does a rank import a module that is not in the package `harness`, for example the module of the fake
            runner factory that `XDITTEST_RUNNER_FACTORY` names (Steps 22 and 30)? The definition covers a rank
            that torchrun starts and a child process that a test of the harness starts. It gives the module name
            that the tests write into `XDITTEST_RUNNER_FACTORY=<module>:<qualified name>`
            ([instance_a.md](../instance_a.md), section 2.2.6) for the location of E01.2.
         5. How does the launcher process import `harness`: from its working directory, or from `PYTHONPATH`? Which
            process sets the directory or the variable? Design basis: the launcher is the program
            `python -m harness.launcher`, and the configuration fixture starts it through the supervisor of
            `run_in_pty()` ([processes.md](../processes.md), sections 1.2 and 1.3).
      2. Fixed by the sources:
         1. The package is `xDiT/tests/component/harness/` ([test_definition.md](../test_definition.md), section
            1.3), and a test module imports it with `import harness` (section 2.1).
         2. A test module is `xDiT/tests/component/test_c_<model>.py`. `tests/` and `tests/component/` have no
            `__init__.py`, so pytest imports a test module by its basename
            ([test_definition.md](../test_definition.md), section 1.2).
         3. The command of the ranks runs `-m harness.instance_rank` ([spec_update.md](../../spec_update.md)
            `processes.md`: 11), and the ranks import `harness` through the `PYTHONPATH` that they inherit
            ([test_definition.md](../test_definition.md), section 1.3.3).
         4. A rank imports the module that `XDITTEST_RUNNER_FACTORY` names
            ([instance_a.md](../instance_a.md), section 2.2.6.2).
         5. With the settings of [pytest.ini](../../../../pytest.ini) (no `pythonpath`, no `--import-mode`), a test
            file in a subdirectory of `tests/component` cannot import `harness` when `tests/component` has no
            `conftest.py`, and it can import `harness` when `tests/component` has an empty `conftest.py`. The probe
            did not test other import modes, an installed package, or `PYTHONPATH`
            ([pytest-sibling-package-import.md](../_facts/pytest-sibling-package-import.md), facts 1, 2 and 4).
         6. Design basis: `xDiT/tests/component/conftest.py` holds the shared fixtures, and
            [pytest.ini](../../../../pytest.ini) does not collect `tests/component`, so the component tests run with
            explicit paths ([pytest_integration.md](../pytest_integration.md), sections 1.3 and 1.4).
         7. Design basis: the prototype starts the supervisor of `run_in_pty()` as a script with the option `-I`
            of Python ([terminal.py:89](../../_prototypes/pytest_integration/terminal.py#L89-L89)). With this
            option, Python does not use `PYTHONPATH` and does not put the directory of the script on `sys.path`.
            Thus the supervisor process cannot import `harness` from the working directory or from `PYTHONPATH`.
      3. Candidate owning file (candidate; the user decides): [test_definition.md](../test_definition.md), section 1.3,
         for pytest; [instance_a.md](../instance_a.md), section 2.2.5, for the ranks.
      4. Used by: every `code` and `test` step (verification commands); Step 02 (the mechanism for pytest); Steps 22 and
         30 (the fake runner module in the ranks); Step 29 (the command of the ranks and the milestone driver); Step 58
         (the launcher); Step 74 (the plugin part of `conftest.py`); Steps 28, 40 and 47 (the fake runner module in the
         ranks and in the child processes of the tests); Step 53 (the import of `harness.terminal` in the tests, and the
         supervisor); Step 76 (the launcher that the configuration fixture starts). The entities E17.8 (Step 17), E46.2
         and E46.5 (Step 46), and E62.4 and E62.7 (Step 62) build on this entity: E17.8 holds the rendezvous of the
         tests that start ranks, E62.4 holds how pytest loads the plugin of the harness, and E62.7 holds the inner
         sessions of `pytester`. This entity does not ask these points. The questions of Steps 29 and 31 (Step 23) use
         the import mechanism of the ranks.
      5. User decisions: none.
   2. **E01.2: location of the tests of the harness.**
      1. Undefined:
         1. The directory of the tests of the harness. No source names it.
         2. Does this directory have an `__init__.py`? Without it, pytest imports each test file by its basename,
            and two collected test files with the same basename stop the session
            ([test_definition.md](../test_definition.md), section 1.2). Which rule keeps the basenames unique?
         3. Does `python -m pytest xDiT/tests/component` collect the tests of the harness together with the test
            modules `test_c_<model>.py`?
         4. Where are the tests of the harness that need a GPU (Steps 50 and 82)? E46.5 (Step 46) holds how a CPU
            run leaves out these tests; this entity asks only their directory.
         5. Where are the helpers of the tests that are not tests, for example the fake runner (Step 22) and the
            fake objects of the path tests (Step 10), and how do the tests import them? The file name of a helper
            must not match `test_*.py` or `*_test.py`, because pytest collects such a file as a test module
            ([pytest-sibling-package-import.md](../_facts/pytest-sibling-package-import.md), fact 3 and
            consequence 2). The module name of the fake runner in `XDITTEST_RUNNER_FACTORY` follows from this
            location (E01.1.1.4).
         6. Do the tests that start `gloo` ranks get the marker `gloo` of [pytest.ini](../../../../pytest.ini)? Such tests start in Step 22, before Step 46. [pytest.ini](../../../../pytest.ini) sets `--strict-markers` and registers the marker `gloo` ("spawns multiple ranks over Gloo on CPU; no accelerator required"). [index.md](../index.md), section 2.3.11, puts "Markers of the component tests, and CI integration." outside version 1. The answer applies to each test of the harness that starts `gloo` ranks. E46.5 (Step 46) refers to this item and asks only what goes beyond it.
      2. Fixed by the sources:
         1. The harness has a test set. Its tests run on CPU only, unless the tested behavior needs a GPU (HL140).
         2. The file [harness_tests.md](../harness_tests.md) gives the location of the tests (section 2). It lists
            the tests of the harness and the fake runner ([spec_update.md](../../spec_update.md)
            `harness_tests.md (new file)`: 1).
         3. The file names the tests that need a GPU and the reason for each
            ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 16).
      3. Candidate owning file (candidate; the user decides): `harness_tests.md`. [index.md](../index.md) links it in
         sections 2.2.9 and 6.
      4. Used by: every `code` and `test` step (target files and verification commands); Steps 22 and 47 (the fake
         runner); Steps 50 and 82 (the GPU tests); Step 10 (the fake objects of the path tests); Steps 28, 30 and
         40 (the fake runner module, and the marker of the tests that start `gloo` ranks); Step 78 (the support
         code that Steps 78 and 79 share). The entities E17.8 (Step 17), E46.2 and E46.5 (Step 46), and E62.7
         (Step 62) build on this entity.
      5. User decisions: the file [harness_tests.md](../harness_tests.md) lists the tests of the harness and the fake
         runner (user decision, 2026-12-01; [spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 1).
   3. **E01.3: names of harness modules that pytest must not collect.**
      1. Undefined:
         1. The name of the module of the decorator `harness.configuration()`. The plan writes it as
            `harness/<decorator module>.py`.
         2. The rule that keeps pytest from collecting a module of `harness/` as a test module: a naming rule (no
            module of `harness/` matches `test_*.py` or `*_test.py`), an exclusion of `harness/` from the
            collection, or both?
      2. Fixed by the sources:
         1. When a command names `harness/` or a directory below it, pytest collects a module of `harness/` whose
            name matches `test_*.py` or `*_test.py` as a test module, and a module-level function `test_c` of it
            becomes a test ([test_definition.md](../test_definition.md), section 1.3.5.2). A module of a package that
            is not a test package must not match `python_files`
            ([pytest-sibling-package-import.md](../_facts/pytest-sibling-package-import.md), fact 3 and
            consequence 2).
         2. [pytest.ini](../../../../pytest.ini) sets no `python_files`, so the patterns are `test_*.py` and
            `*_test.py` ([pytest-sibling-package-import.md](../_facts/pytest-sibling-package-import.md), facts).
         3. No source names the module of the decorator. [spec_update.md](../../spec_update.md)
            (`pytest_integration.md`: 11) calls it "The module of the decorator".
         4. The module names that the sources fix do not match the patterns: `harness/component_paths.py` and
            `harness/call_tracking.py` ([component_paths.md](../component_paths.md), section 1.4), the modules of
            the table of [instance_a.md](../instance_a.md), section 2.3, and `harness/ci_shared.py`
            ([ci_refactoring.md](../future_work/ci_refactoring.md), section 1.4).
      3. Candidate owning file (candidate; the user decides): [test_definition.md](../test_definition.md), section 1.3.
      4. Used by: Steps 64 and 77 (the module of the decorator); every step that creates a module in `harness/`. The
         entity E62.4 (Step 62) builds on this entity.
      5. User decisions: none.
   4. **E01.4: location of the spike scripts and of the milestone driver.**
      1. Undefined:
         1. The directory of the script of Steps 03 and 04, and whether the script stays in the repository after
            the spikes.
         2. The directory and the name of the milestone driver of Step 29, and whether it is a module of
            `harness/`.
         3. The directory for the data that the spikes and the milestones write (dumps, rank logs), and when this
            data is deleted. Step 04 reads the dumps of Step 03.
         4. The directory of a driver file of M3 (Step 61), if the answer to Q61.1 (Step 52) gives M3 such a
            file.
      2. Fixed by the sources: nothing. No source names a spike script or a milestone driver.
      3. Candidate owning file (candidate; the user decides): `harness_tests.md` (see E01.2).
      4. Used by: Steps 03, 04, 29, 31 and 41; Step 40 (its test uses the milestone driver of Step 29); Step 61 (only
         with a driver file from the answer to Q61.1). Q29.1 and Q31.2 (Step 23) build on this entity.
      5. User decisions: none.
   5. **E01.5: the prototype module `harness.py` and the package `harness`.**
      1. Undefined:
         1. How do the tests of the prototype run when `xDiT/tests/component/conftest.py` and the package
            `harness` exist? The directory of each loaded `conftest.py` is on `sys.path`
            ([pytest-sibling-package-import.md](../_facts/pytest-sibling-package-import.md), fact 2), so
            `import harness` in a prototype test can get the package in place of the prototype module.
         2. Is `collect_ignore = ["_prototypes"]` the only measure, or does the prototype module get another name
            or another place?
         3. How do Steps 53 and 75 run the prototype tests that they port? Evidence from a probe with Python
            3.12.3 (the result can depend on the Python version, and it is not in the facts database): when the
            prototype directory is on `sys.path` before the directory that holds the package, `import harness`
            gives the prototype module `harness.py`, and `import harness.terminal` raises
            `ModuleNotFoundError` ("'harness' is not a package"). Thus a ported test that imports
            `harness.terminal` cannot have the prototype directory on `sys.path` before the directory of the
            package.
      2. Fixed by the sources:
         1. The prototype has a top-level module `harness`
            ([harness.py](../../_prototypes/pytest_integration/harness.py)), and its test files
            `test_group_a.py`, `test_group_b.py` and `test_group_c.py` contain `import harness`.
         2. Design basis: one pytest session must not collect the prototype tests and the component tests, and
            `tests/component/conftest.py` must exclude `_prototypes` from the collection, for example with
            `collect_ignore = ["_prototypes"]` ([pytest_integration.md](../pytest_integration.md), section 1.5).
         3. The prototype is an implementation hint. The harness must have no weaker child process handling and
            no weaker visibility of the console output than the prototype (HL130).
      3. Candidate owning file (candidate; the user decides): [prototype_changes.md](../prototype_changes.md).
      4. Used by: Step 02 (`conftest.py`); Steps 53 and 75 (the ports of the prototype); Step 74 (the additions
         to `conftest.py`). The entity E62.4 (Step 62) builds on this entity.
      5. User decisions: none.
   6. **E01.6: content of `harness/ci_shared.py`.**
      1. Undefined:
         1. Does `harness/ci_shared.py` hold only code that has a counterpart in
            [run.py](../../../../../.ci/run.py)? If it does, which module holds the two rules of the entry helper
            that have no counterpart: "both `None` give an empty mapping"
            ([test_definition.md](../test_definition.md), section 3.1.1.1) and the error "only one of `yaml_path`
            and `entry` is set" (section 3.1.1.3)? The candidate is the settings module of Step 08.
         2. Is the rule "skip the items that are not mappings" (section 3.1.1.2) a part of the shared reader?
            [run.py:621-623](../../../../../.ci/run.py#L621-L623) has no such rule: `Experiment(**bench)` raises
            for such an item.
      2. Fixed by the sources:
         1. The harness keeps the duplicates of [ci_refactoring.md](../future_work/ci_refactoring.md), sections
            2.1-2.5, in one module, `harness/ci_shared.py`, and "The refactoring then replaces one module" (section
            1.4).
         2. Each place of the specification that describes a duplicate has the mark "**Shared with CI**"
            ([ci_refactoring.md](../future_work/ci_refactoring.md), section 1.2).
            [test_definition.md](../test_definition.md), section 3.1.1.2, has the mark for the read of the file and
            the selection of the entry. Sections 3.1.1.1 and 3.1.1.3 have no mark.
         3. The harness does not check the entries of a file that it does not select, and CI does
            ([ci_refactoring.md](../future_work/ci_refactoring.md), section 1.5.2).
      3. Candidate owning file (candidate; the user decides): [ci_refactoring.md](../future_work/ci_refactoring.md),
         section 1.4.
      4. Used by: Steps 05 and 08.
      5. User decisions: none.
   7. **E01.7: place of the checks of `name`.**
      1. Undefined:
         1. At which position of the order of [test_definition.md](../test_definition.md), section 1.9.1, does
            each of these checks run: `name` is present; `name` is a `str`; `name` follows TD80
            (`check_config_name()`)?
         2. Thus: does the code of Step 08 that checks the merged xDiT settings (section 3.1.4) call
            `check_config_name()`, or does only the decorator (Step 64) call it?
      2. Fixed by the sources:
         1. Section 1.9.1.3 checks "the merged xDiT settings: TD20, TD30, HL120 and HL160 (section 3.1)", and
            section 1.9.1.5 checks "the configuration name (TD80, section 7.3)"
            ([test_definition.md](../test_definition.md)).
         2. Section 3.1.4.1 says that "`name` is required and follows TD80 (section 7)"
            ([test_definition.md](../test_definition.md)).
         3. The decorator checks the type of `name` before it calls `check_config_name()`
            ([test_definition.md](../test_definition.md), section 1.9.3.1).
         4. TD80 says that the harness checks the names "together with the TD70 check".
      3. Candidate owning file (candidate; the user decides): [test_definition.md](../test_definition.md), sections
         1.9.1 and 3.1.4.1.
      4. Used by: Steps 08 and 64.
      5. User decisions: none.
4. **Single-step questions.**
   1. **Step 02.** None.
   2. **Step 03.**
      1. **Q03.1.** Which calls does the spike hook, and on which ranks? Evidence:
         [test_definition.md](../test_definition.md), section 2.1, lists four component paths for the
         configuration, and [component_paths.md](../component_paths.md), section 5.6.3, gives the expected
         mechanism of each of their elements. No source says which of them a spike uses.
      2. **Q03.2.** Does the spike apply the forced settings of TD90
         ([test_definition.md](../test_definition.md), section 3.2.2)? Evidence: the entry sets
         `use_torch_compile: true` ([wan2_2.yaml:23-39](../../../../../.ci/benchmark_configs/wan2_2.yaml#L23-L39)).
         TD90 applies to the instances of the harness. No source says if it applies to a spike.
      3. **Q03.3.** How does the script start the ranks, and how does it build and run the runner? Evidence: the
         sources describe these steps only for the rank program ([test_definition.md](../test_definition.md),
         section 3.1.7; [instance_a.md](../instance_a.md), section 2.2.6.1) and for the launcher
         ([spec_update.md](../../spec_update.md) `processes.md`: 11). No source describes them for a spike.
      4. **Q03.4.** Which time limit does the plain `timeout` of one run have? Evidence:
         [test_definition.md](../test_definition.md), section 6.1, gives the deadlines that the launcher enforces
         for A. A spike has no launcher, and no source gives a limit for it.
      5. **Q03.5.** Which comparison gives the result of a replay, and which state does the spike restore before
         a replay? Evidence: RL100.6 defines the bitwise comparison of the fidelity check, IA20 defines the
         random-number states, and RL100 keeps the ranks in a lock step with barriers. No source says which of
         these a spike does.
      6. **Q03.6.** What does the spike do with an input that `torch.save()` cannot save, or that FD30.3 does not
         permit? Evidence: FD30.3 makes such a call UNSUPPORTED in the harness. The spike must record the types of
         all inputs, so it can meet such an object. No source says what a spike does then.
   3. **Step 04.**
      1. **Q04.1.** Which packages does the spike block, and with which mechanism? Evidence: IB10.4 says only
         "vendor packages blocked". The list and the mechanism are the shared entity E32.2 (Step 32), which uses
         the facts of this spike. Only the outdated [instance_b.md](../instance_b.md) holds a hint, which does not
         bind.
      2. **Q04.2.** Which xDiT settings does the spike use for B? Evidence: the sources fix the self-attention
         backend `sdpa_efficient` and the removal of `cross_attention_backend`
         ([test_definition.md](../test_definition.md), sections 3.2.3, 4.2 and 4.3.2; IB80) and the list of the
         settings that B resets ([spec_update.md](../../spec_update.md) `instance_b.md`: 11). IB10.2, IB10.3 and
         IB10.5 name the other changes without setting names. The complete list is the shared entity E32.1
         (Step 32).
      3. **Q04.3.** How does the spike get the fp32 weights? Evidence: IB20 fixes the rule (B loads in bf16, or
         in the more precise type of A, and then casts all components at once by the rule of IB18), and IB10.1
         fixes the fp32 matrix precision. No source says which objects the cast covers and how it finds them.
         E23.1 (Step 23) holds the load dtype of B, and E32.7 (Step 32) holds the components that the cast
         converts; both use the facts of this spike.
      4. **Q04.4.** How does the spike measure the memory of a rank: host memory or device memory, as a peak or
         at fixed points? Evidence: no source defines a memory measurement.
      5. **Q04.5.** What are the cast results and the result of a replay in B? Does the spike cast the inputs of A
         with their layout kept (RL100.2, FD30.1) or with a plain conversion, and does it compare the outputs of B
         with the outputs of A? Evidence: RL100.2 and FD30.1 define the cast of the harness (Step 39), and TM10
         defines the metrics (Step 69). No source says what a spike does.
      6. **Q04.6.** Which time limit does the plain `timeout` of one run have? Evidence: as Q03.4, with the
         deadlines of B.
      7. **Q04.7.** How does the spike check IB30: around which code is the `TorchDispatchMode` audit active, what
         does it record, and what counts as an imprecise operation? Evidence: IB30 requires the audit for the run
         and the replays of B; [_facts/dispatch-mode-harness-ops.md](../_facts/dispatch-mode-harness-ops.md) shows
         that the audit also sees the operations of the harness. No source says what a spike does.
   4. **Step 05.**
      1. **Q05.1.** What does the flag builder do when `args` is absent or `None`? Evidence: the merged xDiT
         settings can have no `args` ([test_definition.md](../test_definition.md), section 3.1.4.3).
         [run.py:585](../../../../../.ci/run.py#L585-L585) iterates `e.args.items()` without a check, because
         `Experiment` requires `args` ([run.py:84-93](../../../../../.ci/run.py#L84-L93)). Layer 2 always adds
         `args` ([test_definition.md](../test_definition.md), section 3.2.2), so the callers of the plan give a
         mapping. No source says what the function does for another value.
      2. **Q05.2.** Which exception class does the reader raise for a top level that is not a list, and for a
         file without a mapping whose `name` is equal to `entry`? Evidence:
         [test_definition.md](../test_definition.md), section 3.1.1.3, lists these errors without a class. Section
         1.9.3 says "A value of a wrong type raises `TypeError`. Every other error raises `ValueError`" for the
         decorator. It does not say if the content of a YAML file is such a value. The decorator of Step 64 reads
         the answer in Step 05.5, because it chains its own exception to the error of the reader.
   5. **Step 06.** None.
   6. **Step 07.** None.
   7. **Step 08.**
      1. **Q08.1.** Which key order does layer 2 give `args`: does a forced key keep the position of a key that
         `args` already has (a `dict` update, as section 3.1.3.4 says for the merge), or does it go to the end?
         Evidence: [test_definition.md](../test_definition.md), section 3.2.2, says only that the values "replace
         the values of the merged xDiT settings". The order of `args` is the order of the flags, and argparse
         keeps the last of two spellings of one flag (section 3.1.3.4).
      2. **Q08.2.** Is a `bool` for `num_gpus` a `TypeError` or a `ValueError`? Evidence:
         [test_definition.md](../test_definition.md), section 3.1.4.5, says "a positive `int` that is not a
         `bool`", and section 1.9.3 says "A value of a wrong type raises `TypeError`. Every other error raises
         `ValueError`". A `bool` is an instance of `int`, and the text does not say on which side of the rule it
         is. The answer is one rule for each place that requires a number. Q63.2 (Step 62) refers to this
         question and asks only what is specific to `harness.Tolerance` (section 5.1.4).
   8. **Step 09.**
      1. **Q09.1.** Which code owns the table from an original class to its subclass, and how long does the table
         live? Evidence: [component_paths.md](../component_paths.md), section 5.3.2.5, says "The tracker keeps a
         table", but `resolve_paths()` needs the subclass for the class swap test (section 4.2.4.2) before the
         rank creates `CallTracker` (section 5.1.1). CP85.2.2 says that the subclass "is made once for each
         original class".
      2. **Q09.2.** Can `call_started()` return `None` as its token? Evidence:
         [component_paths.md](../component_paths.md), section 5.5, gives the token the type `object`. Section
         5.2.3 uses `None` in the stack entry for "no case selects the call". If an observer returns `None`, an
         interception that tests the token for `None` does not call `call_ended()`, which breaks section 5.5.3.
   9. **Step 10.**
      1. **Q10.1.** Which exception class do the path checks of stage 1 handle, and what does the attribute test
         do when a step raises for which the sources give no rule? Evidence:
         [component_paths.md](../component_paths.md), sections 4.2.1, 4.2.2.3 and 4.2.4.2, say "an exception"
         without a class; section 5.5.6 gives `Exception` only for the three mechanisms. Section 4.2.4.3 gives a
         rule for a `TypeError` of `vars(owner)` and for an exception of `setattr`. It gives no rule for another
         exception of `vars(owner)` and for an exception of the read `getattr(previous, name)`.
   10. **Step 11.** None.
   11. **Step 12.** None.
5. **Procedure.** The procedure of [plan.md](../plan.md), section 3.3.4, applies.
   1. At the start of the stage, the agent shows the user this step and the gate steps of the next stage
      ([plan.md](../plan.md), section 3.3.6).
   2. For each entity of item 3, the agent reads the sources and checks if a specification file defines the entity
      completely. It shows the user the exact list of what is missing, together with the questions of item 4, and
      stops. The agent does not decide an entity or a question, and it writes no code.
   3. The user decides the definitions of the entities and answers the questions of item 4. The agent writes the
      definitions, and the answers that more than one step uses, into the specification ([plan.md](../plan.md),
      sections 3.3.4.3 and 3.6), unless the user has the specification updated in a specification session. A step
      is blocked only by the entities and the questions that it uses: it waits until the table of item 6 holds the
      location of each such entity, and until the step holds the answer to each such question
      ([plan.md](../plan.md), section 3.3.5).
   4. After the last review of the changes of this step is clean, or the user overrode it ([plan.md](../plan.md),
      section 3.3.4.4), the agent writes the file and the section of each definition into the table of item 6. This
      location is the authority for the later steps, also if the file is otherwise an outdated hint
      ([plan.md](../plan.md), section 1.1.4).
   5. After the same review, the agent writes the answer to each question of item 4 into the step that uses it, in place
      of "not answered": into item 5 of a `code`, `test` or `doc` step, and into item 8 of a `spike` or `milestone` step
      ([plan.md](../plan.md), section 3.3.4.4.5). For the questions of this step, these places are Steps 03.8 and 04.8,
      and Steps 05.5, 08.5, 09.5 and 10.5. If an answer changes a target file, a prerequisite or the scope of a step,
      the agent changes that step text in the same edit.
   6. Each edit of a plan document and of a specification file is a protected document
      modification. It is a part of the modification plan that the user approves
      ([plan.md](../plan.md), section 3.2.8).
6. **Location table.**

   | Entity | Defined in (file, section) |
   |---|---|
   | E01.1 | [test_definition.md](../test_definition.md), section 1.3, [harness_tests.md](../harness_tests.md), sections 3.1, 3.2 and 4.3, and [instance_a.md](../instance_a.md), section 2.2.5 |
   | E01.2 | [harness_tests.md](../harness_tests.md), sections 2 and 3 |
   | E01.3 | [test_definition.md](../test_definition.md), section 1.3 |
   | E01.4 | [harness_tests.md](../harness_tests.md), section 4 |
   | E01.5 | [prototype_changes_new.md](../prototype_changes_new.md) |
   | E01.6 | [ci_refactoring.md](../future_work/ci_refactoring.md), section 1.4, and [test_definition.md](../test_definition.md), section 3.1.1.2 |
   | E01.7 | [test_definition.md](../test_definition.md), sections 1.9.1.3, 1.9.1.5 and 3.1.4.1 |

7. **Pass criteria.**
   1. Each entity E01.1-E01.7 has its file and section in the table of item 6, and the specification text there
      answers each question of item 3 for that entity.
   2. Each question of item 4 has its answer in the step that uses it.
   3. Each test path `<harness tests>/...` and each verification command of Steps 02-12 agrees with the definitions
      of E01.1 and E01.2.
   4. The user approved each edit.
   5. The last review of the changes of this step is clean, or the user overrode it ([plan.md](../plan.md), sections
      3.3.4.4 and 3.3.4.5).
