# Stage 0: foundation and discovery

Master index: [plan.md](../plan.md). This file holds Steps 01-12. Stage 0 fixes the packaging of the harness
(Step 01), gets facts from two spikes on the real Wan2.2 model (Steps 03 and 04), and builds the modules that need no
rank log and no data file: the package skeleton and the names of Appendix A (Step 02), the code that is shared with
CI (Step 05), the component path parser (Step 06), the replay-list functions (Step 07), the merged xDiT settings
(Step 08), and the call tracking (Steps 09-12).

## Step 01: Specification gate: packaging, and the single-step questions of Steps 02-12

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
         3. The command of the ranks runs `-m harness.instance_rank`, and "The package `harness` must be importable
            in the ranks, from the working directory or from `PYTHONPATH`"
            ([spec_update.md](../../spec_update.md) `processes.md`: 11).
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
         6. Do the tests that start `gloo` ranks get the marker `gloo` of [pytest.ini](../../../../pytest.ini)?
            The first such tests are in Steps 22, 30 and 40, before Step 46. [pytest.ini](../../../../pytest.ini)
            sets `--strict-markers` and registers the marker `gloo` ("spawns multiple ranks over Gloo on CPU; no
            accelerator required"). [index.md](../index.md), section 2.3.11, puts "pytest markers and CI
            integration" outside version 1. The answer applies to each test of the harness that starts `gloo`
            ranks. E46.5 (Step 46) refers to this item and asks only what goes beyond it.
      2. Fixed by the sources:
         1. The harness has a test set. Its tests run on CPU only, unless the tested behavior needs a GPU (HL140).
         2. The file `harness_tests.md` lists the tests of the harness, the fake runner and the location of the
            tests ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 1). The file does not
            exist.
         3. The file names the tests that need a GPU and the reason for each
            ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 16).
      3. Candidate owning file (candidate; the user decides): `harness_tests.md`. If the user chooses this file, the
         specification session also does the items that wait for it: [spec_update.md](../../spec_update.md)
         (`index.md`: 1; `harness_tests.md (new file)`: 7).
      4. Used by: every `code` and `test` step (target files and verification commands); Steps 22 and 47 (the fake
         runner); Steps 50 and 82 (the GPU tests); Step 10 (the fake objects of the path tests); Steps 28, 30 and
         40 (the fake runner module, and the marker of the tests that start `gloo` ranks); Step 78 (the support
         code that Steps 78 and 79 share). The entities E17.8 (Step 17), E46.2 and E46.5 (Step 46), and E62.7
         (Step 62) build on this entity.
      5. User decisions: the file `harness_tests.md` must be created (user decision, 2026-12-01;
         [spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 1).
   3. **E01.3: names of harness modules that pytest must not collect.**
      1. Undefined:
         1. The name of the module of the decorator `harness.configuration()`. The plan writes it as
            `harness/<decorator module>.py`.
         2. The rule that keeps pytest from collecting a module of `harness/` as a test module: a naming rule (no
            module of `harness/` matches `test_*.py` or `*_test.py`), an exclusion of `harness/` from the
            collection, or both?
      2. Fixed by the sources:
         1. When pytest collects `tests/component`, it collects a module `harness/test_definition.py` as a test
            module, and a module-level function `test_c` of it becomes a test. A module of a package that is not a
            test package must not match `python_files`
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
         with their layout kept (RL100 step 2, FD30.1) or with a plain conversion, and does it compare the outputs of B
         with the outputs of A? Evidence: RL100 step 2 and FD30.1 define the cast of the harness (Step 39), and TM10
         defines the metrics (Step 69). No source says what a spike does.
      6. **Q04.6.** Which time limit does the plain `timeout` of one run have? Evidence: as Q03.4, with the
         deadlines of B.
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
   3. The user has the specification updated in a specification session, and answers the questions of item 4. A
      step is blocked only by the entities and the questions that it uses: it waits until the table of item 6
      holds the location of each such entity, and until the step holds the answer to each such question
      ([plan.md](../plan.md), section 3.3.5).
   4. When the specification defines an entity, the agent writes the file and the section of the definition into
      the table of item 6. This location is the authority for the later steps, also if the file is otherwise an
      outdated hint ([plan.md](../plan.md), section 1.1.4).
   5. The agent writes the answer to each question of item 4 into the step that uses it, in place of "not
      answered": into item 5 of a `code`, `test` or `doc` step, and into item 8 of a `spike` or `milestone` step
      ([plan.md](../plan.md), section 3.3.4.4). For the questions of this step, these places are item 8 of
      Steps 03 and 04, and item 5 of Steps 05, 08, 09 and 10. If an answer changes a target file, a prerequisite
      or the scope of a step, the agent changes that step text in the same edit.
   6. Each edit of this file, of [plan.md](../plan.md) and of a specification file is a protected document
      modification. It is a part of the modification plan that the user approves
      ([plan.md](../plan.md), section 3.2.8).
6. **Location table.**

   | Entity | Defined in (file, section) |
   |---|---|
   | E01.1 | |
   | E01.2 | |
   | E01.3 | |
   | E01.4 | |
   | E01.5 | |
   | E01.6 | |
   | E01.7 | |

7. **Pass criteria.**
   1. Each entity E01.1-E01.7 has its file and section in the table of item 6, and the specification text there
      answers each question of item 3 for that entity.
   2. Each question of item 4 has its answer in the step that uses it.
   3. Each test path `<harness tests>/...` and each verification command of Steps 02-12 agrees with the definitions
      of E01.1 and E01.2.
   4. The user approved each edit.

## Step 02: Package skeleton, `conftest.py`, and the names of Appendix A

1. **Type and goal.** `code`. Create the package `harness` with an `__init__.py` that imports nothing, the
   `conftest.py` of `tests/component`, and the module with the names, the encodings and the path helpers of
   [requirements_appendix_a.md](../requirements_appendix_a.md). After this step, a test of the harness can import
   `harness`.
2. **Prerequisites.** Step 01: E01.1, E01.2, E01.3 and E01.5 are defined.
3. **Target files.**
   1. `xDiT/tests/component/harness/__init__.py` (mandated: [test_definition.md](../test_definition.md), section
      1.3).
   2. `xDiT/tests/component/conftest.py` (design basis: [pytest_integration.md](../pytest_integration.md),
      sections 1.3 and 1.5). If E01.1 defines an import mechanism that needs another file, the session of Step 01
      adds that file to this item.
   3. `xDiT/tests/component/harness/names.py` (suggested).
   4. `<harness tests>/test_names.py` (suggested; location from Step 01).
   5. `<harness tests>/test_package.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: [requirements_appendix_a.md](../requirements_appendix_a.md);
      [requirements.md](../requirements.md) (TD75, TD80, RL10, PI20.2.2, PI50, FD10, FD20, FD40).
   2. Up-to-date specification: [test_definition.md](../test_definition.md), sections 1.2, 1.3 and 7.3;
      [component_paths.md](../component_paths.md), section 8; [instance_a.md](../instance_a.md), sections 2.3.3
      and 2.3.4.
   3. Handover notes: [spec_update.md](../../spec_update.md) (`harness_tests.md (new file)`: 9.5;
      `pytest_integration.md`: 11).
   4. Facts: [pytest-sibling-package-import.md](../_facts/pytest-sibling-package-import.md).
   5. Step 01.6: the definitions of E01.1, E01.2, E01.3 and E01.5.
   6. Design basis: [pytest_integration.md](../pytest_integration.md), sections 1.3 and 1.5.
5. **Answers to single-step questions.** None.
6. **Scope and key invariants.**
   1. `harness/__init__.py` imports no harness module, no torch, no xfuser and no pytest at module level
      ([test_definition.md](../test_definition.md), section 1.3; [instance_a.md](../instance_a.md), section
      2.3.3). In this step it exports no public name. Step 64 adds the lazy exports (PEP 562).
   2. `conftest.py` excludes `_prototypes` from the collection with `collect_ignore = ["_prototypes"]` (design
      basis: [pytest_integration.md](../pytest_integration.md), section 1.5), as E01.5 defines. It gives pytest
      the import mechanism that E01.1 defines. It defines no fixture, no option and no hook: Step 74 adds the
      plugin part.
   3. `harness/names.py` holds the code of [requirements_appendix_a.md](../requirements_appendix_a.md) with the
      same behavior: `NAME_MAX`, `CONFIG_NAME_MAX`, `_Codec`, `path_id_to_file_part()`,
      `path_id_from_file_part()`, `check_basename_length()`, `check_config_name()`, `TEST_ID_SEP`,
      `tstcase_id()`, `parse_tstcase_id()`, `INSTANCES`, `check_roots()`, `config_dir()`, `rank_log_name()`,
      `parse_rank_log_name()`, `data_file_name()`, `parse_data_file_name()`, `metrics_file_path()` and
      `parse_metrics_file_path()`.
   4. The name `tstcase_id` stays as Appendix A writes it. Appendix A distorts the name so that pytest does not
      detect the function as a test function.
   5. Both codecs keep the guarantees of `_Codec` in Appendix A: `decode(encode(x)) == x` for every non-empty
      `str`, and `decode()` raises `ValueError` for every string that `encode()` cannot produce. The file codec
      follows FD40, and the test ID codec follows PI50.
   6. `harness/names.py` imports only `os`, `re` and `string`, as Appendix A does.
   7. The module names follow E01.3.
   8. This step does not implement the fixtures, the options and the hooks of pytest (Step 74), and it does not
      implement the lazy exports of `harness/__init__.py` (Step 64).
7. **Estimated production code lines.** About 125: about 120 for the code of Appendix A, and at most 5 for
   `conftest.py`.
8. **Required tests.**
   1. Round trips and rejections of `path_id_to_file_part()` / `path_id_from_file_part()` and of `tstcase_id()` /
      `parse_tstcase_id()`: ASCII paths, paths with other characters (also CJK), a first `.` or `-`, wrong
      escapes, and the empty string. An ASCII path that follows CP30 and CP50 does not change in a test case ID
      (PI50.1).
   2. `check_config_name()`: valid names, the limit of 200 characters, the empty name, `.`, `..`, a first `.` or
      `-`, a character that is not ASCII, and a value that is not a `str`.
   3. `check_basename_length()` and `metrics_file_path()` at the limit of 255 bytes, with ASCII names and with CJK
      names ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 9.5).
   4. `check_roots()`: equal paths, one path inside the other, symlinks, and separate directories (FD10).
   5. `rank_log_name()` / `parse_rank_log_name()` and `data_file_name()` / `parse_data_file_name()`: a call part
      that contains `_`, wrong ranks (`bool`, negative, leading zeros), and a wrong content identifier.
   6. In a fresh interpreter that gets the package as E01.1 defines: after `import harness`, `sys.modules` has no
      `torch` module, no `xfuser` module, no `pytest` module and no submodule of `harness`
      ([test_definition.md](../test_definition.md), section 1.3).
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_names.py <harness tests>/test_package.py` (suggested paths;
      location from Step 01), started from the working directory and with the options that E01.1 defines.
   2. Command: `python -m pytest --collect-only -q` on the directory `xDiT/tests/component`, started as E01.1
      defines. The output names no node below `_prototypes/` and no node from a module of the package `harness`
      (E01.3). If the location of E01.2 puts the tests of the harness below `harness/`, the nodes of these tests
      are the only nodes below `harness/`.
   3. Checklist:
      1. the behavior of `harness/names.py` is the behavior of Appendix A;
      2. `harness/names.py` and `harness/__init__.py` import no torch, no xfuser and no pytest;
      3. `conftest.py` holds only the content of item 6.2;
      4. the file and module names agree with E01.2 and E01.3;
      5. the tests follow the testing skill ([SKILL.md](../../../../.github/skills/testing/SKILL.md)) where the
         specification does not differ ([index.md](../index.md), section 1.2).

## Step 03: Spike A on Wan2.2

1. **Type and goal.** `spike`. The harness rests on risky assumptions, and version 1 must validate them first
   ([index.md](../index.md), section 2.1.1). This spike validates on the real model, before harness code depends
   on them, that the calls of the real objects can be intercepted, that their inputs and outputs can be saved and
   read with `torch.save()` and `torch.load()` (FD30), and that a replay in the same process gives a result that
   can be compared. It gives facts to the gate steps 17, 23 and 46.
2. **Prerequisites.** Step 01: E01.4 is defined, and Q03.1-Q03.6 are answered. This step needs no harness code.
3. **What runs.**
   1. One throwaway script. No harness code is required. The script of Steps 03 and 04 together has at most about
      150 lines. If it grows beyond this size, stop and report to the user.
   2. The configuration `wan2_2.default.gfx950` as [test_definition.md](../test_definition.md), section 2.1,
      defines it: the YAML file, the entry, and the override `num_inference_steps: 5`
      ([index.md](../index.md), section 2.2.3). The entry sets `ulysses_degree: 8`
      ([wan2_2.yaml:23-39](../../../../../.ci/benchmark_configs/wan2_2.yaml#L23-L39)). The run uses 8 GPUs.
   3. The script hooks a few component calls of this configuration, dumps the inputs and the outputs of these
      calls with `torch.save()`, reads them back, replays the calls in the same process, and compares the
      outputs. The answers of item 8 fix the details.
4. **Permission and command rules.**
   1. Ask the user for permission before each run ([plan.md](../plan.md), section 3.5.1). The command has the form
      `/opt/brr/brr run --gpus 8 -- timeout <limit of Q03.4> <command of the script>`.
   2. The plain `timeout` is necessary, because no launcher enforces a deadline ([plan.md](../plan.md), section
      3.5.2). It is inside the `brr` command, so that the wait for the GPUs does not count.
   3. The script and its data are in the location that E01.4 defines.
   4. The spike does not change the xDiT source code. If it needs such a change, stop and ask the user (HL90;
      [plan.md](../plan.md), section 3.5.4).
5. **Questions to answer.** The spike is complete when it answers each question for each hooked call on each rank
   that Q03.1 names. A negative answer is also a result.
   1. Does the interception work on the real objects? For each hooked element: which rule and which mechanism of
      [component_paths.md](../component_paths.md), section 3.2, applies, and does it agree with section 5.6.3?
      Does the interception see each call? [test_definition.md](../test_definition.md), section 3.3.4, expects 4
      calls of `pipe.transformer` and 6 calls of `pipe.transformer_2`.
   2. Which Python types do the inputs and the outputs have? For the arguments and for the return value of each
      hooked call: the type of each container and of each leaf; for a tensor, also its class, dtype, device and
      layout.
   3. Do `torch.save()` and `torch.load()` save and restore this data?
   4. What does the replay give: the same outputs or other outputs, on each rank?
6. **What to record and where.**
   1. Record the answers of item 5 in the facts database [_facts/](../_facts/), as its `_rules.md` says: a fact
      file, and its section in [_facts/index.md](../_facts/index.md) ([plan.md](../plan.md), section 3.5.3). The
      fact file also gives the command, the xDiT commit, the versions of torch and diffusers, and the answers to
      Q03.1-Q03.6 that the run used.
   2. The edit of the facts database goes through the modification gate of the user.
   3. These gate steps use the facts: Step 17 uses the types of the leaves and of the containers of the inputs
      and the outputs for E17.3 and E17.4. Step 23 uses the result of the interception and of the replays for the
      questions of Step 31. Step 46 uses the facts for Q51.1.
   4. The dumps stay as E01.4 defines, because Step 04 replays them.
7. **What to do on failure.**
   1. A run that ends with an error, or that the `timeout` stops, is a result. Record what failed, with the
      message and the place, as item 6 says, report it to the user, and stop. The user decides how to continue.
   2. Do not change xDiT, the configuration, or the questions of item 5 to make the spike pass.
   3. If a failure shows that a requirement or a specification statement cannot hold, report this to the user
      with the evidence. A change of a requirement or of a decision is the decision of the user only
      ([plan.md](../plan.md), section 3.4.2).
8. **Answers to single-step questions.**
   1. Q03.1: not answered (asked in Step 01).
   2. Q03.2: not answered (asked in Step 01).
   3. Q03.3: not answered (asked in Step 01).
   4. Q03.4: not answered (asked in Step 01).
   5. Q03.5: not answered (asked in Step 01).
   6. Q03.6: not answered (asked in Step 01).

## Step 04: Spike B on Wan2.2

1. **Type and goal.** `spike`. This spike validates on the real model that the reference instance of IB10 can
   exist for the configuration: xDiT builds and runs with the vendor packages blocked (IB10.4), with the default
   attention backends (IB80) and with fp32 weights (IB10.1, IB20), and the dump of A can be replayed in it. It
   gives facts to the gate steps 23, 32, 42 and 46.
2. **Prerequisites.** Step 01: E01.4 is defined, and Q04.1-Q04.6 are answered. Step 03: its facts are recorded,
   and its dumps exist.
3. **What runs.**
   1. The script of Step 03, extended. The size limit of Step 03.3.1 applies to the script of both steps
      together.
   2. The configuration of Step 03.3.2, with these changes: the vendor packages are blocked, the attention
      backends are the defaults of B ([test_definition.md](../test_definition.md), sections 4.2 and 4.3), and
      the weights are fp32.
   3. The script builds and runs xDiT in this form, and it replays the dump of A that Step 03 wrote. The answers
      of item 8 fix the details.
4. **Permission and command rules.** The rules of Step 03.4 apply, with the limit of Q04.6.
5. **Questions to answer.** The spike is complete when it answers each question. A negative answer is also a
   result.
   1. Does B build and run? If it does not: which import, which check or which call fails?
   2. How much memory does each rank need? The memory that the fp32 weights need on each rank is not measured: an
      estimate of about 112 GB for the fp32 transformer weights of each rank is not verified.
   3. What do the casts give: the dtypes of the weights after the load and after the cast (IB20), and the result
      of the cast of the inputs of A (IB18)?
   4. Does the replay of the dump of A run in B, and what does it give?
6. **What to record and where.**
   1. Record the answers of item 5 as Step 03.6 says, with the answers to Q04.1-Q04.6 that the run used.
   2. These gate steps use the facts: Step 23 uses the load dtype and the cast of the weights (IB20) for E23.1.
      Step 32 uses the blocked packages for E32.2, the settings of B for E32.1, and the places of the weights for
      E32.7. Step 42 uses the result of the build and the run of B with the vendor packages blocked. Step 46 uses
      the facts for Q51.1.
   3. The memory of the ranks and the result of the build and the run are also evidence for M2 (Step 41).
7. **What to do on failure.** The rules of Step 03.7 apply. If B cannot build or run without a change of
   xDiT, stop and ask the user (HL90; [plan.md](../plan.md), section 3.5.4).
8. **Answers to single-step questions.**
   1. Q04.1: not answered (asked in Step 01).
   2. Q04.2: not answered (asked in Step 01).
   3. Q04.3: not answered (asked in Step 01).
   4. Q04.4: not answered (asked in Step 01).
   5. Q04.5: not answered (asked in Step 01).
   6. Q04.6: not answered (asked in Step 01).

## Step 05: CI-shared YAML reader and flag builders

1. **Type and goal.** `code`. Implement `harness/ci_shared.py`: the duplicates of the code of
   [run.py](../../../../../.ci/run.py) that the harness needs to read an entry of a CI benchmark YAML file and to
   build the command-line flags. The module is marked as shared with CI and as a subject of the CI refactoring.
2. **Prerequisites.** Step 01: E01.1, E01.2, E01.3 and E01.6 are defined, and Q05.1 and Q05.2 are answered.
   Step 02.
3. **Target files.**
   1. `xDiT/tests/component/harness/ci_shared.py` (suggested; [ci_refactoring.md](../future_work/ci_refactoring.md),
      section 1.4, names this module, so keep the name unless the user decides otherwise).
   2. `<harness tests>/test_ci_shared.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (TD20, TD30, TD50, HL120, HL160).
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
   1. Q05.1: not answered (asked in Step 01).
   2. Q05.2: not answered (asked in Step 01).
6. **Scope and key invariants.**
   1. **Field names.** The module gives the set of the field names of the `Experiment` class of CI: `name`,
      `tags`, `runner`, `model`, `args`, `entrypoint`, `num_gpus` and `revision`
      ([ci_refactoring.md](../future_work/ci_refactoring.md), section 2.1;
      [test_definition.md](../test_definition.md), section 3.1.2). The harness makes no `Experiment` object.
   2. **Entries of a file and selection by name.** The module reads a file with `yaml.safe_load`, goes through
      the items of the top-level list, and returns one entry whose `name` is equal to the given name
      ([test_definition.md](../test_definition.md), section 3.1.1.2;
      [ci_refactoring.md](../future_work/ci_refactoring.md), sections 2.2 and 2.3). It does not check the entries
      that it does not select ([ci_refactoring.md](../future_work/ci_refactoring.md), section 1.5.2). If several
      entries have the name, it may return any of them. An exception of `open()` or of `yaml.safe_load()` passes
      to the caller; the decorator raises its own exception from it
      ([test_definition.md](../test_definition.md), section 1.9.3.2; Step 64). A top level that is not a list, and
      a file without a mapping that has the name, are errors ([test_definition.md](../test_definition.md), section
      3.1.1.3). E01.6 defines if the rule "skip the items that are not mappings" and the rules of sections 3.1.1.1
      and 3.1.1.3 for `None` values are in this module or in Step 08.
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
   1. The reader: a file that does not exist, a file that is not valid YAML, a top level that is not a list, an
      entry name that no mapping has, a wrong entry that is not selected (no error), and a valid entry.
   2. The flag functions, with expected lists written out in the tests: the order of the keys, `True` and
      `False`, empty and non-empty `list` and `dict`, a `None` value (`--<key> None`), `int`, `float` and `str`
      values, `num_gpus` set and `None`, and arguments that the functions do not change.
   3. The behavior that the answer to Q05.1 defines.
   4. In a fresh interpreter: `import harness.ci_shared` loads no `torch` and no `xfuser` module.
   5. The tests of the three entry rules whose place E01.6 defines: `yaml_path=None` with `entry=None` gives an
      empty mapping; only one of `yaml_path` and `entry` set is an error; an item of the top-level list that is
      not a mapping is skipped ([test_definition.md](../test_definition.md), sections 3.1.1.1-3.1.1.3). The test
      of a rule is in this step if the location of E01.6 puts the rule into this module. Otherwise Step 08 holds
      the test (Step 08.8.5). No rule is without a test.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_ci_shared.py` (suggested path; location from Step 01),
      started as E01.1 defines.
   2. Checklist:
      1. each flag rule gives the result of [run.py:581-606](../../../../../.ci/run.py#L581-L606), and
         `json.dumps` has default arguments;
      2. each duplicate has the mark of item 6.6;
      3. the module holds only the code that E01.6 permits;
      4. no import of `run.py`, torch or xfuser.

## Step 06: Component path syntax parser

1. **Type and goal.** `code`. Implement `harness/component_paths.py`: `PathElement`, `ComponentPath` and
   `parse_component_path()`, which check the syntax of a component path during collection.
2. **Prerequisites.** Step 01: E01.1, E01.2 and E01.3 are defined. Step 02.
3. **Target files.**
   1. `xDiT/tests/component/harness/component_paths.py` (mandated:
      [component_paths.md](../component_paths.md), section 1.4.1).
   2. `<harness tests>/test_component_paths.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (CP20, CP30, CP50, CP60, CP140, HL100).
   2. Up-to-date specification: [component_paths.md](../component_paths.md), sections 1.4 and 2.
   3. Handover notes: [spec_update.md](../../spec_update.md) (`harness_tests.md (new file)`: 9.1;
      `pytest_integration.md`: 11).
   4. Design basis: none.
5. **Answers to single-step questions.** None.
6. **Scope and key invariants.**
   1. `ComponentPath` is a frozen dataclass with the fields `text` (the path as the user wrote it) and `elements`
      (a tuple of `PathElement`). `PathElement` is a frozen dataclass with the fields `name: str`,
      `indexes: tuple[str, ...]` (the texts in brackets, as written) and `call_number: int | None`. Its property
      `text` gives the name and the indexes as written, without the call number
      ([component_paths.md](../component_paths.md), sections 2.2.2 and 2.2.3).
   2. `parse_component_path(text: str) -> ComponentPath` reads the text from left to right: a name is the longest
      run of characters other than `.`, `[`, `]` and `:`; a text in brackets ends at the first `]`; a call number
      is the longest run of characters after `:` up to the next `.` or the end of the text. Then it checks each
      part ([component_paths.md](../component_paths.md), section 2.2.1).
   3. The rules of the parts ([component_paths.md](../component_paths.md), section 2.1):
      1. a name: `str.isidentifier()` is true, and `unicodedata.is_normalized("NFKC", name)` is true (CP30);
      2. a text in brackets: not empty, and each character is `-` or a character `c` for which
         `("_" + c).isidentifier()` is true; it has no NFKC rule (CP30);
      3. a call number: one or more ASCII digits; leading zeros are permitted; other digits are an error,
         although `int()` accepts them (CP50, CP60);
      4. no leading dot, no trailing dot, no empty element and no whitespace (CP30).
   4. The call number 0 is permitted on an element that is not the last element, and it is an error on the last
      element (CP60; [component_paths.md](../component_paths.md), section 2.3.1.3).
   5. An error raises `ValueError`. The message gives the requirement ID of the rule, the path, and the position
      of the wrong part, counted from 0. For a name that is not in NFKC form, the message also gives the NFKC
      form ([component_paths.md](../component_paths.md), section 2.3.2).
   6. The parser does not change the text ([component_paths.md](../component_paths.md), section 2.2.4; CP20).
   7. The module imports no torch ([component_paths.md](../component_paths.md), section 1.4.1) and no xfuser
      ([spec_update.md](../../spec_update.md) `pytest_integration.md`: 11). It does not read or write rank logs
      or data files, and it does not use pytest ([component_paths.md](../component_paths.md), section 1.4; HL100).
   8. This step does not implement the error of the decorator that names the module and the class
      ([component_paths.md](../component_paths.md), section 2.3.3; Step 64), and it does not implement the path
      checks that need the model (Steps 10 and 11).
7. **Estimated production code lines.** About 110.
8. **Required tests.**
   1. Valid paths: one element, several elements, several indexes on one element, the bracket texts `[0]`,
      `[-1]`, `[2-1]` and `[q]`, a name with a character that is not ASCII and is in NFKC form (`é`), a call
      number with leading zeros (`:03`), and `:0` on an element that is not the last element
      (`pipe.vae:0.decode`). `PathElement.text` and `ComponentPath.text` keep the written form.
   2. Each error of [component_paths.md](../component_paths.md), sections 2.1 and 2.3.1: the empty path, a
      leading dot, a trailing dot, an empty element, whitespace, a name that is not an identifier, a name that is
      not in NFKC form (the message gives the NFKC form), an empty bracket text, a bracket that is not closed, a
      wrong character in a bracket text, a digit that is not ASCII in a call number (`٣`), a negative call number,
      and `:0` on the last element. Each message gives the requirement ID and the position
      ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 9.1).
   3. In a fresh interpreter: `import harness.component_paths` loads no `torch`, no `xfuser` and no `pytest`
      module.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_component_paths.py` (suggested path; location from
      Step 01), started as E01.1 defines.
   2. Checklist:
      1. the dataclasses and the parser agree with [component_paths.md](../component_paths.md), section 2;
      2. each error message has the requirement ID, the path and the position;
      3. no import of torch, xfuser or pytest.

## Step 07: Pure RL80 replay-list functions

1. **Type and goal.** `code`. Implement `harness/replay_lists.py`: the pure functions `compare_replay_lists()`,
   `calls_of_a()` and `calls_not_found()`, and the dataclasses `Mark`, `Comparison` and `ListsOfA`.
2. **Prerequisites.** Step 01: E01.1, E01.2 and E01.3 are defined. Step 02.
3. **Target files.**
   1. `xDiT/tests/component/harness/replay_lists.py` (mandated: [instance_a.md](../instance_a.md), section 2.3).
   2. `<harness tests>/test_replay_lists.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (RL80, RL100, HLS17 rows 20, 26 and 27, HL50, HL120).
   2. Up-to-date specification: [instance_a.md](../instance_a.md), sections 2.3, 6.2, 6.3, 6.4.2, 6.4.3, 6.4.6
      and 6.5.2.
   3. Handover notes: [spec_update.md](../../spec_update.md) (`harness_tests.md (new file)`: 10, 14).
   4. Design basis: none.
5. **Answers to single-step questions.** None.
6. **Scope and key invariants.**
   1. The dataclasses ([instance_a.md](../instance_a.md), sections 6.2.2 and 6.4.6):
      `Mark(call_id: str, case_id: str, reason: str | None)`;
      `Comparison(final: list[str], marks: list[list[Mark]])`;
      `ListsOfA(calls, not_appropriate, not_found)` with the fields `calls: list[str]`,
      `not_appropriate: dict[str, tuple[list[int], list[int]]]` and `not_found: list[tuple[str, str]]`.
   2. `compare_replay_lists(lists: list[list[tuple[str, str]]]) -> Comparison`
      ([instance_a.md](../instance_a.md), section 6.2):
      1. empty `lists`, or a `call_id` that occurs two times in one `lists[i]`, raises `ValueError` (section
         6.2.1);
      2. the steps of RL80 run as section 6.2.3 says: a step appends the call to `final` if each rank has a
         current call and all current calls have the same call identifier; otherwise it marks the current call of
         each rank with the reason, and then it marks without a reason, in the order of `lists[i]`, each other
         item of `lists[i]` that is not in `final`, has no mark, and has the case identifier of the current call
         of some rank;
      3. the reason is `RL80: the current calls of the ranks differ: rank 0: <call_id>; rank 1: no current call;
         ...`, with one part for each rank in the order of the ranks; all marks with a reason in one step have
         the same text (section 6.2.4);
      4. when every list is empty, the result is `Comparison([], [[] for _ in lists])` (section 6.2.3);
      5. the marks of the items that are not current calls follow the order of `lists[i]`, not the order of the
         cases, and the work stays inside the bound of section 6.2.5.5.
   3. `calls_of_a(final_replay_list: list[str], a_rank_calls: list[tuple[list[str], list[str]]]) ->
      tuple[list[str], dict[str, tuple[list[int], list[int]]]]` ([instance_a.md](../instance_a.md), section
      6.4.2.1): empty `a_rank_calls` raises `ValueError`. The first result holds the calls of `final_replay_list`
      that are in `dumped_ids` and not in `mismatched_ids` for every rank of A, in the order of
      `final_replay_list`. The second result maps each other call of `final_replay_list`, in its order, to
      `(missing_dumped_ranks, mismatched_ranks)`, each in ascending order.
   4. `calls_not_found(dumped_of_a: list[tuple[str, str]], recorded_calls: set[str], case_level_cases: set[str])
      -> list[tuple[str, str]]` ([instance_a.md](../instance_a.md), section 6.4.2.2): a `call_id` that occurs two
      times in `dumped_of_a` raises `ValueError`. The result holds the items of `dumped_of_a` whose call
      identifier is not in `recorded_calls` and whose case identifier is not in `case_level_cases`, in the order
      of `dumped_of_a`.
   5. The module holds only pure functions ([instance_a.md](../instance_a.md), section 6.2.6). It imports no
      torch, no xfuser, no rank log code and no pytest ([instance_a.md](../instance_a.md), sections 2.3, 2.3.3
      and 6.4.6).
   6. This step does not implement the gather, the records of the marks and the calls of the extension points
      (Step 26), and it does not implement the read of the rank log of A (Step 38).
7. **Estimated production code lines.** About 130.
8. **Required tests.**
   1. `compare_replay_lists()` ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 10): equal
      lists; one rank (`W == 1`); all lists empty; one rank with an empty list; a call that one rank does not
      have; a call that only one rank has; two calls in different orders on two ranks; items of several cases
      that interleave in one mismatch step (the marks follow the order of `lists[i]`); a matching call that goes
      into `final` after a mismatch step; the calls of the cases of a step that are in `final` already keep their
      place; a case that gets a mark only because of the current call of another rank (HL50; the example of
      [instance_a.md](../instance_a.md), section 6.5.2); the reason only on the mark of the current call, and the
      mark of the current call first in a step (section 6.3.2); `ValueError` for empty `lists` and for a
      `call_id` that occurs two times.
   2. `calls_of_a()`: all ranks of A dumped all calls; some rank of A has no DUMPED for a call; some rank of A
      has CASE_CALLS_MISMATCH for a call; both for one call; the ranks in the second result in ascending order
      (RL100, HLS17 row 27); `ValueError` for empty `a_rank_calls`.
   3. `calls_not_found()`: the calls without a record come back in the order of `dumped_of_a`; a call that is in
      `recorded_calls`, also an open call, does not come back; a call of a case in `case_level_cases` does not
      come back; `ValueError` for a `call_id` that occurs two times.
   4. A call that A dumped and marked with CASE_CALLS_MISMATCH, and that B did not make: `calls_of_a()` does not
      put it into the list of A's calls, and `calls_not_found()` returns it
      ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 10; RL80).
   5. In a fresh interpreter: `import harness.replay_lists` loads no `torch`, no `xfuser` and no `pytest` module.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_replay_lists.py` (suggested path; location from Step 01),
      started as E01.1 defines.
   2. Checklist:
      1. the signatures, the fields and the `ValueError` rules agree with [instance_a.md](../instance_a.md),
         sections 6.2 and 6.4;
      2. the order of the marks is the order of `lists[i]`;
      3. the bound of section 6.2.5.5 holds;
      4. no import of torch, xfuser, rank log code or pytest.

## Step 08: Merged xDiT settings and layer-2 forced settings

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

## Step 09: Call interception mechanisms

1. **Type and goal.** `code`. Implement in `harness/call_tracking.py` the three mechanisms that intercept the
   calls of a tracked element: hooks on an `nn.Module`, the class swap, and the attribute wrapper, with the
   subclass factory and its table. The mechanisms reach the tracker only through one internal interface, so the
   tests of this step need no tracker.
2. **Prerequisites.** Step 01: E01.1, E01.2 and E01.3 are defined, and Q09.1 and Q09.2 are answered. Step 02.
   This step does not need Steps 06, 10, 11 and 12.
3. **Target files.**
   1. `xDiT/tests/component/harness/call_tracking.py` (mandated: [component_paths.md](../component_paths.md),
      section 1.4.2).
   2. `<harness tests>/test_interception.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (CP15, CP80.1, CP85.1-CP85.3, HL70, HL100).
   2. Up-to-date specification: [component_paths.md](../component_paths.md), sections 1.4, 3.2 and 5.1-5.5.
   3. Handover notes: [spec_update.md](../../spec_update.md) (`harness_tests.md (new file)`: 9.3).
   4. Design basis: none.
5. **Answers to single-step questions.**
   1. Q09.1: not answered (asked in Step 01).
   2. Q09.2: not answered (asked in Step 01).
6. **Scope and key invariants.**
   1. **The three mechanisms.** Each mechanism is code that installs one interception: on one module (section
      5.2), on one other object (section 5.3), or on one attribute of an owner object (section 5.4) of
      [component_paths.md](../component_paths.md). `CallTracker` (Step 12) calls this code for each tracked
      element (section 5.1.1).
   2. **Call handler (internal seam).** [component_paths.md](../component_paths.md), sections 5.1.3, 5.3.3 and
      5.5, make each mechanism depend on four operations of the tracker:
      1. tell if counting is on (section 5.1.3);
      2. tell if the tracker intercepted an object (section 5.3.3);
      3. start a call: update the counters, check the selection, and call `call_started()` for a selected call
         (section 5.5.1);
      4. end a call: call `call_ended()` (section 5.5.3).

      This step defines one internal interface with these four operations, the call handler. The mechanisms use
      the tracker only through it. The sources do not define this interface: it is private to
      `harness/call_tracking.py`, and the implementing agent chooses its form. Rationale: the tests of this step
      give the mechanisms a stub call handler, so they need no counters, no selection and no `CallTracker`.
      Step 12 makes `CallTracker` provide the call handler and does not change this interface
      ([plan.md](../plan.md), section 3.4.1).
   3. **Start and end of a call.** The start of a call gets what identifies the element, and `args` and `kwargs`
      as the caller passed them: for a module, the values that the pre-hook gets; for the class swap, the
      arguments of `obj(...)` without `self`; for the attribute wrapper, the arguments of the wrapper (section
      5.5.2). It tells the mechanism if a case selects the call. For a selected call, the mechanism ends the call
      exactly once: when the call returns, with the return value and `None`; when the call raises, with `None`
      and the exception (section 5.5.3). For a call that no case selects, the mechanism does not end the call
      (sections 5.5.1 and 5.5.3). The answer to Q09.2 defines how the mechanism knows that a case selected the
      call.
   4. **Counting off.** With counting off, the hooks return at once, and the class swap and the attribute wrapper
      only call the original (section 5.1.3; CP80.1).
   5. **Hooks** (section 5.2; CP85.1).
      1. The code registers a forward pre-hook with `prepend=True, with_kwargs=True` and a forward hook with
         `with_kwargs=True, always_call=True` (section 5.2.1).
      2. The pre-hook first pushes an entry onto a stack of the module, and then starts the call. The entry holds
         the exception that `sys.exc_info()` returns at that time, and the token of the observer, or `None` if no
         case selects the call. Thus the entry is on the stack also when the start of the call raises (section
         5.2.3).
      3. The forward hook returns immediately if the stack is empty. Otherwise it pops the entry (section 5.2.3).
      4. The forward hook decides that the call raised only if `sys.exc_info()` returns another exception than
         the one in the entry (section 5.2.4; CP85.1.2).
      5. When the call raised, the forward hook does not raise. When the call returned, the forward hook raises
         again the exception of the end of the call, if there is one (section 5.2.5; CP85.1.3).
      6. The limitations of section 5.2.6 are accepted (HL70). The code does not work around them.
   6. **Subclass factory and table** (section 5.3.2; CP85.2). The subclass:
      1. is made with the metaclass of the original class: `type(cls)(cls.__name__, (cls,), namespace)`;
      2. has the `__name__`, `__qualname__` and `__module__` of the original class;
      3. defines `__slots__ = ()`;
      4. overrides only `__call__`, made with `functools.wraps(cls.__call__)`;
      5. is made once for each original class. A table maps the original class to the subclass, and it notes each
         class for which the subclass cannot be made. The answer to Q09.1 defines the owner and the lifetime of
         the table.

      Step 10 uses this factory for the class swap test
      ([component_paths.md](../component_paths.md), section 4.2.4.2), which runs before the rank makes
      `CallTracker` (section 5.1.1). Implementation need, which the sources do not state: if the answer to Q09.1
      lets a subclass exist before a `CallTracker` exists, the override finds the call handler of an object when
      the object is called, not when the subclass is made. Rationale: no call handler exists when the subclass is
      made.
   7. **Class swap** (section 5.3). The code sets `obj.__class__` to the subclass. The override calls only
      `cls.__call__(self, *args, **kwargs)` of the original class if counting is off, or if the tracker did not
      intercept `self`, for example after `copy.copy()` of an intercepted object (section 5.3.3). Otherwise it
      starts the call, calls the original `__call__` inside `try: ... except Exception:`, ends the call, and then
      raises the exception of the call again or returns the result (section 5.3.4). Modules get no class swap
      (section 5.3.5).
   8. **Attribute wrapper** (section 5.4; CP85.3). The wrapper is a function made with
      `functools.wraps(<original value>)`, and the code sets it with `setattr(owner, name, wrapper)` (section
      5.4.2). If counting is off, the wrapper only calls the original value. Otherwise it works as the override
      of item 7 (section 5.4.3). Step 10 uses the code that makes the wrapper for the attribute test.
   9. **Exceptions.** The mechanisms handle only `Exception`. Another exception, for example
      `KeyboardInterrupt`, passes without an end of the call (section 5.5.6). The exception of a call reaches the
      caller. When the call returned, an exception of the end of the call becomes the exception of the call
      (section 5.5.5).
   10. **Lifetime.** The code has no removal of an interception: the interceptions stay installed until the rank
       ends (section 5.1.4). An exception of torch during the registration of a hook passes to the caller of the
       installation (section 5.1.5).
   11. The module does not read or write rank logs or data files, and it does not use pytest
       ([component_paths.md](../component_paths.md), section 1.4; HL100).
   12. This step does not implement the counters, the selection, the call identifiers, `counting()`,
       `interception_records()` and `replay_target()` (Step 12), and it does not implement the path checks
       (Steps 10 and 11).
7. **Estimated production code lines.** About 135-150.
8. **Required tests.** The tests use fake objects and a stub call handler. A test can set the stub to: counting
   off; object not intercepted; call not selected; the start raises; the end raises. The stub records its calls.
   1. Hooks: nested calls of one module (each forward hook gets the entry of its pre-hook); a module that raises
      (the end gets the exception, the hook does not raise, the caller gets the exception of the module); a call
      of a module while the caller handles another exception (CP85.1.2); an exception of the end after a normal
      return reaches the caller; a `prepend=True` pre-hook that is registered later and raises before the pre-hook
      of the harness pushes (the guard for the empty stack); a start that raises, alone and inside a nested call
      of the same module (the outer call still gets its own entry); the handler gets the arguments of the caller
      when a pre-hook that is registered earlier replaces the arguments (CP85.1.1); counting off (no call of
      start or end, no entry on the stack); a call that no case selects (no end); the two limitations of
      [component_paths.md](../component_paths.md), section 5.2.6, with the behavior that the section describes.
   2. Subclass factory and class swap: a plain callable object; an object of a class with `__slots__`; an object
      of a class with the metaclass `ABCMeta`; `inspect.signature` gives the signature of the original
      `__call__`; the subclass has the `__name__`, `__qualname__` and `__module__` of the original class; two
      objects of one class get the same subclass; a class for which the subclass cannot be made is noted, for
      example `function`; `copy.copy()` of an intercepted object only calls the original; counting off only
      calls the original; an exception of the call reaches the end of the call and then the caller; a
      `BaseException` that is not an `Exception` passes without an end of the call.
   3. Attribute wrapper: a bound method, a plain function and a `functools.partial` object as the original
      value; `inspect.signature` gives the signature of the original value; a reference that code saved before
      the installation does not reach the handler (CP15); a method that a wrapper object with `__getattr__`
      forwards, with the harness wrapper on the wrapped object: the calls through the wrapper object and the
      calls inside the wrapped object reach the handler ([component_paths.md](../component_paths.md), section
      3.2, example 3); counting off only calls the original value.
   4. The contract of [component_paths.md](../component_paths.md), section 5.5, for each mechanism: `args` and
      `kwargs` as the caller passed them; exactly one end for each selected start; an exception that passes
      through open selected calls of two elements gives each call its own end with the exception (section 5.5.7).
   5. The behavior that the answers to Q09.1 and Q09.2 define.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_interception.py` (suggested path; location from Step 01),
      started as E01.1 defines.
   2. Checklist:
      1. the pre-hook pushes its entry before it starts the call;
      2. the guard for the empty stack and the comparison of `sys.exc_info()` agree with
         [component_paths.md](../component_paths.md), sections 5.2.3 and 5.2.4;
      3. the mechanisms use the tracker only through the call handler, and no test needs Step 12;
      4. with counting off, each mechanism only passes the call through;
      5. the subclass and the wrapper keep the signature, and the subclass keeps the names and the layout;
      6. no rank log code, no data file code and no pytest.

## Step 10: `resolve_paths` stage 1

1. **Type and goal.** `code`. Implement in `harness/call_tracking.py` the function `resolve_paths(root,
   case_ids)` with its result `PathResolution` and with stage 1 of the path checks: the walk over the elements,
   the callable checks, and the test that finds the rule of each callable element. This step also provides the
   fake objects that the tests of Steps 10-12 use.
2. **Prerequisites.** Step 01: E01.1, E01.2 and E01.3 are defined, and Q10.1 is answered. Step 02. Step 06
   (`parse_component_path()`). Step 09 (the subclass factory with its table, and the code that makes the
   attribute wrapper).
3. **Target files.**
   1. `xDiT/tests/component/harness/call_tracking.py` (mandated: [component_paths.md](../component_paths.md),
      section 1.4.2).
   2. `<harness tests>/test_path_resolution.py` (suggested; location from Step 01).
   3. `<harness tests>/path_fakes.py` (suggested; location and import from Step 01): the factories of the fake
      objects. The name does not match `test_*.py`.
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (CP10, CP15, CP30, CP40, CP50, CP85.2-CP85.4, CP140,
      IA80, HL100).
   2. Up-to-date specification: [component_paths.md](../component_paths.md), sections 3.1-3.3, 4.1, 4.2 and 4.5.
   3. Handover notes: [spec_update.md](../../spec_update.md) (`harness_tests.md (new file)`: 9.2, 9.3).
   4. Design basis: none.
5. **Answers to single-step questions.**
   1. Q10.1: not answered (asked in Step 01).
6. **Scope and key invariants.**
   1. **Interface** ([component_paths.md](../component_paths.md), section 4.1). `resolve_paths(root, case_ids)`
      gets the runner model object and the case identifiers in the order of `components`. It returns a
      `PathResolution` with `errors`, a mapping from the case identifier to the reason for each case with a path
      error, and with the resolved paths without a path error: the objects, the rules, the owner objects and the
      parents of their elements. The sources name only the member `errors`; the implementing agent chooses the
      names and the form of the other members. In this step the function runs stage 1 only. `PathResolution` has
      its complete interface from this step on, so that Step 11 adds stages 2 and 3 without a change of the
      interface ([plan.md](../plan.md), section 3.4.1). A path with a path error does not go into the later
      stages (section 4.1.2).
   2. **Elements.** The function gets the elements of each case identifier from `parse_component_path()` of
      Step 06.
   3. **Walk** (section 4.2). For each path, the previous object at the start is `root`. For each element, from
      left to right:
      1. `obj = getattr(previous, name)`. An exception of `getattr` is a path error. If the first element holds
         `None`, the path has a path error (CP40).
      2. For each text in brackets: if `obj` is an `nn.ModuleDict`, `obj = obj[text]`, also when the text has
         only digits. Otherwise the text must match `-?[0-9]+`, and `obj = obj[int(text)]`. A text that is not an
         integer on another object, or an exception of the indexing, is a path error (section 4.2.2).
      3. If the element is the last element, or if it has a call number, `callable(obj)` must be true (CP10,
         CP50). Otherwise the path has a path error.
      4. For a callable element, the function finds the rule (item 4).
      5. The object of the element is the previous object for the next element.
   4. **Rule of a callable element** (section 4.2.4; CP15, CP85), in this order:
      1. `isinstance(obj, torch.nn.Module)` is true: the object rule with hooks. The function does not test the
         hooks.
      2. Otherwise the class swap test: the function gets the subclass of `type(obj)` from the factory of
         Step 09, sets `obj.__class__` to it, and then sets `obj.__class__` back to the original class. If the
         subclass cannot be made, or if the assignment raises an exception, the object rule does not apply
         (CP85.2.3).
      3. Otherwise, if the element ends with a name and not with an index, the attribute test (section 4.2.4.3):
         1. The function finds the owner object: `obj.__self__` if `obj` is a bound method
            (`isinstance(obj, types.MethodType)`), otherwise the previous object (section 3.2). The owner refuses
            the wrapper, and the test ends, if `vars(owner)` raises `TypeError`, or if the first class in
            `type(owner).__mro__` whose `__dict__` has the key `name` holds there an object whose type has
            `__set__` or `__delete__`.
         2. It notes if `vars(owner)` has the key `name`, and its value.
         3. It calls `setattr(owner, name, wrapper)` with a test wrapper that the code of Step 09 makes. Then it
            notes if `vars(owner)` holds the wrapper under the key `name`.
         4. It reads `getattr(previous, name)`: through the path.
         5. If `vars(owner)` has another state under the key `name` than item 2 noted, it restores that state
            with `setattr(owner, name, <noted value>)`, or with `delattr(owner, name)` if item 2 noted no key. It
            does not assign to `vars(owner)`.
         6. The attribute rule applies if `setattr` did not raise, `vars(owner)` held the wrapper, and the read
            returned the test wrapper itself (`is`).
      4. Otherwise no rule applies, and the path has a path error (CP15). The reason gives the result of each
         test.
   5. **Identity** (section 3.3; CP85.4). The identity of an element is the object for the object rule, and the
      pair of the owner object and the attribute name for the attribute rule. The key of a table is `id()` of the
      object, or `id()` of the owner object together with the attribute name. Each table entry keeps a strong
      reference to the object or to the owner object. The code does not use an object as a key.
   6. **Reasons** (section 4.5). Each reason starts with the requirement ID and names the element as the path
      writes it. Stage 1 has the six path errors of the table of section 4.5.
   7. **Other exceptions.** An exception in `resolve_paths()` that is not a path error, for example from an undo
      of item 4, passes to the caller (section 4.1.6). The answer to Q10.1 defines the exception class of a path
      error and the steps of the attribute test that have no rule in the sources.
   8. **Fake objects.** `path_fakes.py` gives the tests the factories of fake runner model objects with elements
      of each kind of [component_paths.md](../component_paths.md), section 3.2: modules in an `nn.ModuleList` and
      in an `nn.ModuleDict`, other callable objects, functions, bound methods, and owners that refuse a wrapper.
      The tests of Steps 11 and 12 use the same factories. The tests need no model
      ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 9).
   9. The module does not read or write rank logs or data files, and it does not use pytest
      ([component_paths.md](../component_paths.md), section 1.4; HL100).
   10. This step does not implement the parents (stage 2) and the overlap (stage 3) (Step 11), and it does not
       install an interception (Step 12).
7. **Estimated production code lines.** About 110-125.
8. **Required tests.**
   1. Each path error of stage 1 in the table of [component_paths.md](../component_paths.md), section 4.5. Each
      reason starts with the requirement ID and names the element as the path writes it; the reason for "no rule
      applies" gives the result of each test.
   2. Indexes: an `nn.ModuleDict` with keys that have only digits; a list and a tuple with a positive and a
      negative index; a `dict` with `str` keys (path error); a text that is not an integer on an object that is
      not an `nn.ModuleDict` (path error); an index out of range (path error).
   3. Rules: a module gets the object rule with hooks; another callable object gets the object rule with the
      class swap; a plain function, a bound method and a `functools.partial` object get the attribute rule; an
      element that ends with an index and holds a function, for example `funcs[0]`, has a path error.
   4. The attribute test with an owner that has `__slots__`, with a property that has a setter, and with an owner
      whose `__setattr__` raises ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 9.2).
      After each test, the owner has the state that it had before.
   5. The read through the path: a classmethod, and a bound method that code stored under another name
      (`holder.cb = other.method`), have a path error ([component_paths.md](../component_paths.md), section 4.2,
      "Reason for the read through the path"). After the test, the class and `other` have the state that they had
      before.
   6. A method that a wrapper object with `__getattr__` forwards: the owner is the wrapped object, and the
      attribute rule applies ([component_paths.md](../component_paths.md), section 3.2, example 3).
   7. The undo of each test ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 9.3): after
      the class swap test, the object has its original class; after the attribute test, `vars(owner)` has no key
      that it did not have, and it has the same value object under a key that it had.
   8. An exception of an undo passes out of `resolve_paths()` ([component_paths.md](../component_paths.md),
      section 4.1.6).
   9. Identity: two paths that reach the same object, for example with the indexes `[0]` and `[-N]`, give the
      same identity; an object whose class overrides `__hash__` and `__eq__` gives no call of these methods.
   10. The behavior that the answer to Q10.1 defines.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_path_resolution.py` (suggested path; location from
      Step 01), started as E01.1 defines.
   2. Checklist:
      1. the order of the checks and of the rule tests agrees with [component_paths.md](../component_paths.md),
         section 4.2;
      2. the descriptor check reads only the first class of `type(owner).__mro__` whose `__dict__` has the key,
         and the type of the object there;
      3. each test undoes its change, and the restore uses `setattr` or `delattr`, not `vars(owner)`;
      4. each table entry keeps a strong reference, and no user object is a key;
      5. `PathResolution` needs no change of its interface for Step 11;
      6. no rank log code, no data file code and no pytest.

## Step 11: `resolve_paths` stages 2 and 3

1. **Type and goal.** `code`. Add to `resolve_paths()` stage 2, which fixes one parent for each tracked element,
   and stage 3, which finds the paths that overlap.
2. **Prerequisites.** Step 01: E01.1 and E01.2 are defined. Step 10.
3. **Target files.**
   1. `xDiT/tests/component/harness/call_tracking.py` (mandated: [component_paths.md](../component_paths.md),
      section 1.4.2).
   2. `<harness tests>/test_path_resolution.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (CP80.5, CP85.4, CP120, CP140).
   2. Up-to-date specification: [component_paths.md](../component_paths.md), sections 3.3, 3.4, 4.1, 4.3, 4.4
      and 4.5.
   3. Handover notes: [spec_update.md](../../spec_update.md) (`harness_tests.md (new file)`: 9.2).
   4. Design basis: none.
5. **Answers to single-step questions.** None.
6. **Scope and key invariants.**
   1. **Stage 2** ([component_paths.md](../component_paths.md), section 4.3; CP80.5).
      1. The function goes through the paths that passed stage 1 in the order of `case_ids`. In each path, it
         goes through the tracked elements from left to right and computes the parent of each element: the
         nearest tracked element before it in the path, or none (section 3.4.1). Elements that are not callable
         do not count. "None" is also a parent. The function compares elements by their identity (section 3.3).
      2. If an earlier path, or an earlier position in the same path, fixed another parent for an element, the
         path has a path error. The reason names the element and the path that fixed the other parent, and it
         says that another configuration can test the path (section 4.3.3).
      3. Otherwise the path fixes the parents of its elements that have no fixed parent (section 4.3.4).
      4. A path with a path error of this stage fixes no parent (section 4.3.5).
      5. A path that passes this stage keeps the parents that it fixed, also if stage 3 gives it a path error
         (section 4.3.6).
   2. **Stage 3** (section 4.4; CP120).
      1. The function groups the paths that passed stage 2 by the identity of their last element.
      2. Two paths of a group are disjoint if one tracked element has a call number in both paths and the two
         numbers differ. Otherwise they overlap (section 4.4.3).
      3. Each path that overlaps another path of its group has a path error. The reason names all paths that it
         overlaps (section 4.4.4).
   3. **Result.** `errors` holds the reasons of all three stages. The resolved paths without a path error hold
      the parents of their elements (section 4.1.3). Each reason starts with the requirement ID and names the
      element as the path writes it (section 4.5).
   4. The checks see only the given case identifiers, so the result can depend on the selection (section 4.1.4).
      The code has no check against this.
   5. This step does not write the UNRESOLVABLE_PATH records (Step 25), and it does not install an interception
      (Step 12).
7. **Estimated production code lines.** About 55-65.
8. **Required tests.** The tests use the fake objects of Step 10.
   1. Stage 2: the result depends on the order of the paths; a path with a parent error fixes no parent, so a
      later path with the same element passes; the parent none (`a.f`, then `pipe.a.f`, where the runner model
      object and `pipe` hold the same callable object `a`); one element two times in one path (`pipe.a.b.a`,
      where `b` is not callable and holds a reference back to `a`); two pipelines that hold the same module
      (`pipe.transformer:1`, then `second_pipe.transformer:2`); a path keeps the parents that it fixed when stage
      3 gives it a path error. The reason starts with `CP80.5`, names the element and the earlier path, and says
      that another configuration can test the path ([component_paths.md](../component_paths.md), section 4.5).
   2. Stage 3: the disjoint pairs and the overlapping pairs of the examples of
      [component_paths.md](../component_paths.md), section 4.4.5. The reason of a path starts with `CP120` and
      names every path that it overlaps.
   3. A path with a path error of stage 1 does not take part in stages 2 and 3.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_path_resolution.py` (suggested path; location from
      Step 01), started as E01.1 defines.
   2. Checklist:
      1. the order of the three stages, and the rules of the parents, agree with
         [component_paths.md](../component_paths.md), sections 4.1.2 and 4.3;
      2. the comparison of elements uses the identity of section 3.3;
      3. the interface of `PathResolution` is the interface of Step 10;
      4. no rank log code, no data file code and no pytest.

## Step 12: `CallObserver`, `CallTracker`, counters, and `<call_id>`

1. **Type and goal.** `code`. Complete `harness/call_tracking.py` with `CallObserver` and `CallTracker`: the
   installation of the interceptions, the counters and their resets, the selection, the call identifiers,
   `counting()`, `interception_records()` and `replay_target()`.
2. **Prerequisites.** Step 01: E01.1 and E01.2 are defined. Step 09 (the mechanisms and the call handler).
   Steps 10 and 11 (`resolve_paths()` and `PathResolution`).
3. **Target files.**
   1. `xDiT/tests/component/harness/call_tracking.py` (mandated: [component_paths.md](../component_paths.md),
      section 1.4.2).
   2. `<harness tests>/test_call_tracker.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (CP50, CP60, CP70, CP80, CP85, CP90, CP100, CP110,
      CP130, IA80, HL100).
   2. Up-to-date specification: [component_paths.md](../component_paths.md), sections 3.4, 5.1, 5.5-5.7, 6 and
      7.
   3. Handover notes: [spec_update.md](../../spec_update.md) (`harness_tests.md (new file)`: 9.3, 9.4).
   4. Design basis: none.
5. **Answers to single-step questions.** None.
6. **Scope and key invariants.**
   1. **`CallObserver`** ([component_paths.md](../component_paths.md), section 5.5) is this `typing.Protocol`:

      ```python
      class CallObserver(Protocol):
          def call_started(self, case_id: str, call_id: str, args: tuple, kwargs: dict) -> object: ...
          def call_ended(self, token: object, result: object, exception: Exception | None) -> None: ...
      ```

   2. **`CallTracker(resolution, observer)`** installs one interception for each tracked element of the paths
      without a path error, with the mechanism of the rule of the element, and it makes the tables of the
      counters (section 5.1.1). It uses the mechanisms of Step 09 and provides their call
      handler. An exception of torch during the registration of a hook passes to the caller (section 5.1.5).
   3. **Counting** (section 5.1.3). The interceptions update the counters and report calls only inside `with
      tracker.counting():`. Outside this context, the counters do not change, and the observer gets no call.
   4. **Counters** (section 6.1; CP80). Each tracked element of the paths without a path error has one counter
      for all paths. The counter is 0 before the run. At a call of an element, the tracker adds 1 to the counter
      of the element, then sets the counters of its children, of their children, and so on, to 0 (section 3.4.3),
      and then checks the selection. Every call counts, whatever code makes it (CP80.4, CP110), also a call
      during an open call of the same element. The counters have no lock (section 5.1.6).
   5. **Selection** (section 6.2; CP90). A call of an element is selected by a case if the element is the last
      element of the path of the case, and if, for each tracked element of that path that has a call number, the
      counter of that element is equal to the call number. An element without a call number accepts any value
      (CP50). If two cases select one call, the tracker raises an exception, which passes through the code that
      calls the element (section 6.2.2).
   6. **Call identifier** (section 6.3; CP100). The call identifier of a selected call is the path of its case in
      which each tracked element carries the value of its counter at the time of the call, after the update of
      item 4. Elements that are not callable carry no number. The names and the indexes stay as the path writes
      them.
   7. **Reports to the observer** (section 5.5). Only for a selected call, the tracker calls `call_started()`
      with the case identifier, the call identifier and the arguments of the call, and keeps the token. It calls
      `call_ended()` exactly once for each `call_started()`.
   8. **`interception_records()`** (section 5.6; CP85.6) returns one record for each intercepted element, in the
      order in which the elements first appear in the paths without a path error. A record has the fields
      `call_rule` (`object` or `attribute`), `mechanism` (`hooks`, `class_swap` or `attribute_wrapper`),
      `element` (the path up to the element, without call numbers, as the first path without a path error that
      contains the element writes it) and `cases` (the case identifiers of the cases without a path error whose
      paths contain the element, in the order of `components`).
   9. **`replay_target(case_id)`** (section 5.7; CP85.5) returns the module for hooks, the object for the class
      swap, and the original value of [component_paths.md](../component_paths.md), section 5.4.1, for the
      attribute wrapper, not the attribute.
   10. The module does not read or write rank logs or data files, and it does not use pytest
       ([component_paths.md](../component_paths.md), section 1.4; HL100).
   11. This step does not write the records of `interception_records()` to the rank log and to the console, and
       it does not implement the observer of the harness (Step 25). It does not call the replay targets
       (Step 27).
7. **Estimated production code lines.** About 135-150.
8. **Required tests.** The tests use the fake objects of Step 10, real `resolve_paths()` results, and a test
   observer that records its calls.
   1. Counters and selection ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 9.4): the
      resets of the children over several levels; `:0` on an element that the run never calls
      (`pipe.vae:0.decode`); calls from outside the call of the parent; a call during an open call of the same
      element; several cases that share elements; a path without call numbers selects every call of its last
      element; a call that no case selects gives no call of the observer.
   2. Call identifiers: the exact text, also with an element that is not callable (`pipe:1.scheduler.step:7` in
      [component_paths.md](../component_paths.md), section 6.3.1.3), with a name that is not ASCII, and with
      indexes as written (`[-1]`, a string key); each identifier of a run is unique; a call identifier that is
      used as a path selects exactly its call (section 6.3.4).
   3. `counting()`: before the context and after it, a call changes no counter and gives no call of the observer;
      a call of `replay_target(case_id)` outside the context does not count (CP80.1;
      [spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 9.3).
   4. The observer contract with the real tracker: `args` and `kwargs` as the caller passed them for each
      mechanism; one `call_ended()` for each `call_started()`; an exception that passes through open calls of two
      selected cases gives each call its own `call_ended()` (section 5.5.7); the exception of `call_ended()`
      after a normal return reaches the caller (section 5.5.5).
   5. `interception_records()`: the order and the fields for a fake model with the paths of the example of
      [component_paths.md](../component_paths.md), section 5.6.3; a case with a path error is in no record.
   6. `replay_target()`: the module, the object, and the original value of the attribute, also after other code
      wraps the attribute again after the installation (section 5.7.3).
   7. Two cases that select one call (a defect that the test builds on purpose): the tracker raises, and the
      exception reaches the caller of the element.
   8. A method that a wrapper object with `__getattr__` forwards, through `resolve_paths()` and `CallTracker`:
      the calls inside the wrapped object reach the observer ([component_paths.md](../component_paths.md),
      section 3.2, example 3).
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_call_tracker.py <harness tests>/test_interception.py
      <harness tests>/test_path_resolution.py` (suggested paths; location from Step 01), started as E01.1
      defines.
   2. Checklist:
      1. the update of the counter and the reset of all descendants come before the selection;
      2. `CallObserver` is the Protocol of [component_paths.md](../component_paths.md), section 5.5;
      3. `interception_records()` and `replay_target()` agree with sections 5.6 and 5.7;
      4. the interface of the call handler of Step 09 has no change;
      5. the tables use `id()` keys with strong references;
      6. no rank log code, no data file code and no pytest.
