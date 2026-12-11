# Stage 5: test definition

Master index: [plan.md](../plan.md). This file holds Steps 62-64. Step 62 is the specification gate of the pytest
contract: its shared entities serve this stage and Stage 7
([stage_7_pytest_integration.md](stage_7_pytest_integration.md)). Steps 63 and 64 build the collection-time code of
[test_definition.md](../test_definition.md): the value types, the checks of the parameters of the configuration call,
the configuration decorator with the TD70 registry, and the lazy exports of `harness/__init__.py`. At the end of the
stage, pytest collects a configuration class and makes one case for each component path, without an import of torch
or xfuser. The runtime code of the fixtures and of the test function comes in Stage 7.

## Step 62: Specification gate: pytest contract

1. **Type and goal.** `gate`. The step contains no coding. It makes sure that the specification defines the entities
   that the decorator (Step 64) and the pytest integration (Steps 74-79) share, and it gets the answers to the
   single-step questions of Steps 63 and 64.
2. **Prerequisites.** Step 01 (passed; E62.4 and E62.7 build on E01.1, E01.2, E01.3 and E01.5) and Step 36 (passed;
   E62.6 builds on E36.3 and E36.5). E62.7 names E17.8 (Step 17) and E46.1 and E46.5 (Step 46) and asks nothing about
   them, so this step does not wait for Steps 17 and 46. The step needs no code step.
3. **Shared entities.**
   1. **E62.1: the parametrization of `test_c`.**
      1. Undefined:
         1. the name of the argument that `pytest_generate_tests()` parametrizes;
         2. if the argument is a direct argument of `test_c`, or an `indirect` parameter of a fixture, and of which
            fixture;
         3. the value of the parameter of one case, for example the case identifier as a `str`;
         4. the `scope` argument of `metafunc.parametrize()`;
         5. the full argument list of `test_c`, with each pytest fixture that it requests, for example the `check`
            fixture of `pytest-check` and `record_property`;
         6. how `xdittest_configuration` and `xdittest_case` get the configuration and the case identifier: from the
            parameter, from `request.node`, or from the test case ID with `parse_tstcase_id()`.
      2. Fixed by the sources:
         1. The hook gives `test_c` one case for each component path, and it does not parametrize the other test
            functions of the class ([test_definition.md](../test_definition.md) section 1.5.4; PI60.1).
         2. `test_c` has exactly one parametrization. Its ID is `<configuration_name>/<case_part>`, which
            `tstcase_id()` of [Appendix A](../requirements_appendix_a.md) makes (PI50).
         3. "The decorator defines the arguments of `test_c`", but the text does not list them. A direct
            parametrization of the name of a fixture replaces that fixture
            ([test_definition.md](../test_definition.md) section 1.6.1).
         4. pytest groups the tests by the values of parameters with module, package or session scope, and it sets up
            the configuration fixture once for each value of a class-scoped parameter that the fixture uses (TD85).
            The definition must keep one set-up of the configuration fixture for each configuration class (TD40).
         5. The reserved member names are `test_c`, `pytest_generate_tests` and the names that start with `xdittest_`
            ([test_definition.md](../test_definition.md) section 1.4.3).
         6. The design basis gives the configuration as an indirect parameter with module scope, made by `make_test`
            ([pytest_integration.md](../pytest_integration.md) section 3.1.1). This does not apply: TD10 and TD40
            require the decorator and a class-scoped configuration fixture
            ([spec_update.md](../../spec_update.md) `pytest_integration.md`: 1). If the value of the parameter is a
            configuration object, the rule "configuration objects compare by identity"
            ([pytest_integration.md](../pytest_integration.md) section 3.1.4) is a part of the question.
         7. `record_property` is not in the requirements, and the decision "keep it or remove it" is open
            ([spec_update.md](../../spec_update.md) `checks.md`: 7). E65.10 (Step 65) holds that decision, and the
            answer to item 3.1.1.5 follows it.
      3. Candidate owning file: [pytest_integration.md](../pytest_integration.md), which describes what the members of
         the class do ([test_definition.md](../test_definition.md) section 1.5) (candidate; the user decides).
      4. Used by: Steps 64, 75, 76, 77.
      5. User decisions: none.
   2. **E62.2: the session fixture, `run_mode` and the state of a session.**
      1. Undefined:
         1. the name of the session-scoped fixture of FD10 and of PI60.2, if these are one fixture or two, and if a
            fixture is `autouse`;
         2. how the "global `run_mode` flag" of PI60.2 is exposed to "other test code": its name, its type and its
            values;
         3. how other fixtures and test functions get the resolved absolute roots (FD10 says only "stores directories
            somehow");
         4. where the set of the names of the configurations that started is kept, and when it is emptied. The design
            basis keeps the set for "the pytest process" ([pytest_integration.md](../pytest_integration.md) section
            3.2). TD70 and [test_definition.md](../test_definition.md) section 7.4.5 speak of "one session", and the
            tests of the harness run several sessions in one process
            ([test_definition.md](../test_definition.md) section 7.4.1);
         5. the module that defines the session fixture (the plugin or `conftest.py`; see E62.4).
      2. Fixed by the sources:
         1. The fixtures of a configuration class are the members `xdittest_configuration` (class scope) and
            `xdittest_case` (function scope) ([test_definition.md](../test_definition.md) sections 1.5.2 and 1.5.3;
            TD40). The design basis puts both fixtures into `tests/component/conftest.py`
            ([prototype_changes.md](../prototype_changes.md) section 2.6.2). This does not apply (TD10;
            [spec_update.md](../../spec_update.md) `prototype_changes.md`: 3).
         2. A session-scoped fixture selects the run mode, sets the flag and, in a fresh run, deletes the
            configuration directories before the first configuration fixture runs (PI60.2, PI60.2.3).
         3. A session-level fixture resolves `--xdit_data_dir` and `--xdit_metrics_dir` and checks them with
            `check_roots()` (FD10; [Appendix A](../requirements_appendix_a.md)).
         4. The two modes are the fresh run and the rerun (PI10). The metrics record holds the run mode (TM70.4).
      3. Candidate owning file: [pytest_integration.md](../pytest_integration.md) (candidate; the user decides).
      4. Used by: Steps 64, 74, 76, 77. The definition of E65.3 (Step 65) uses the values of `run_mode`. Q74.2 and Q76.2
         (Step 73) build on this entity.
      5. User decisions: none.
   3. **E62.3: the result object of the configuration fixture.**
      1. Undefined:
         1. the fields of the object that `xdittest_configuration` returns, and if the object is immutable;
         2. if the configuration fixture reads and aggregates the rank logs one time ("processes results", TD40), or
            if each case fixture reads them ("the case fixture inspects all rank log files", PM20). E65.7 (Step 65)
            refers to this item and does not ask it again; one definition answers the point for both entities;
         3. what `xdittest_case` gives to `test_c`. E65.7 defines the result of the outcome resolver (Step 67) and
            the inputs of the check runner (Step 71), and the value must carry them. This item and E65.7 depend on
            each other, so one specification session defines this entity and E65.7 together.
      2. Fixed by the sources:
         1. The configuration fixture gives its results to the case fixtures through its return value, not through
            `self` and not through class attributes (TD40 and its rationale).
         2. The test function gets the results of the configuration fixture and the rank logs
            ([spec_update.md](../../spec_update.md) `checks.md`: 3).
         3. The reason that a launcher prints to stderr for a nonzero exit goes into the message of the error of
            PM10.1 (TD140; [spec_update.md](../../spec_update.md) `pytest_integration.md`: 10). E62.10 asks
            which fixture raises that error.
      3. Candidate owning file: [pytest_integration.md](../pytest_integration.md) (candidate; the user decides).
      4. Used by: Steps 76, 77. The definition of E65.7 (Step 65) must agree with it, and Steps 66, 67, 71 and 72 use
         this entity only through E65.7.
      5. User decisions: none.
   4. **E62.4: how pytest loads the harness plugin.**
      1. Undefined:
         1. the mechanism: hooks in `tests/component/conftest.py`, a plugin module that a `conftest.py` names in
            `pytest_plugins`, the option `-p`, or an entry point;
         2. the name of the plugin module, if there is one;
         3. the supported forms of the pytest command line, and what the harness does for another form;
         4. how the inner sessions of the tests of the harness load the plugin (see E62.7).
      2. Fixed by the sources:
         1. "The harness plugin empties the registry in `pytest_configure`"
            ([test_definition.md](../test_definition.md) section 7.4.1;
            [spec_update.md](../../spec_update.md) `pytest_integration.md`: 6). The plugin also registers the options
            of PI20.
         2. `tests/component/conftest.py` exists from Step 02 on with `collect_ignore = ["_prototypes"]` (design
            basis: [pytest_integration.md](../pytest_integration.md) section 1.5), and pytest needs a `conftest.py`
            in `tests/component` to import `harness`
            ([pytest-sibling-package-import.md](../_facts/pytest-sibling-package-import.md) fact 2; E01.1).
         3. The `testpaths` of [pytest.ini](../../../../pytest.ini) do not contain `tests/component`. The design basis
            runs the component tests with explicit paths
            ([pytest_integration.md](../pytest_integration.md) section 1.4).
         4. Facts about pytest 9.0.3 that limit the mechanism:
            1. a `pytest_plugins` variable in a `conftest.py` that pytest loads after its configuration stops the
               session with an error
               ([__init__.py:759-778](../../../../../../venv/lib/python3.12/site-packages/_pytest/config/__init__.py#L759-L778));
            2. pytest calls `pytest_addoption` only for initial conftest files
               ([hookspec.py:130-136](../../../../../../venv/lib/python3.12/site-packages/_pytest/hookspec.py#L130-L136)),
               which are the conftest files that it finds from the paths of the command line
               ([__init__.py:591-608](../../../../../../venv/lib/python3.12/site-packages/_pytest/config/__init__.py#L591-L608)).
         5. A harness module whose name matches `python_files` is collected as a test module, and its `pytest_*`
            functions act as hooks ([pytest-sibling-package-import.md](../_facts/pytest-sibling-package-import.md)
            consequence 2; E01.3).
         6. The mechanism keeps the definitions of Step 01: how pytest, the launcher and the ranks import `harness`
            (E01.1), and how the tests of the prototype run next to the package `harness` (E01.5).
      3. Candidate owning file: [pytest_integration.md](../pytest_integration.md) (candidate; the user decides).
      4. Used by: Steps 74, 78, 81.
      5. User decisions: none.
   5. **E62.5: how the harness recognizes its items in `session.items`.**
      1. Undefined:
         1. the test that tells if an item of `session.items` is a case of a configuration class. A configuration
            class can have other test functions ([test_definition.md](../test_definition.md) section 1.4.3), and one
            session can hold tests that are not tests of the harness;
         2. how the session fixture and the configuration fixture get the configuration name and the case identifier
            of an item: from the test case ID with `parse_tstcase_id()` (the wording of PI60.2.2), or from the
            parameter of E62.1;
         3. how the configuration fixture finds the items of its own configuration (by the class object or by the
            configuration name);
         4. confirmation that an item of `test_c` with an added parametrization gets no special handling
            ([test_definition.md](../test_definition.md) section 1.6.1: "The harness does not check them, and the user
            is responsible").
      2. Fixed by the sources:
         1. The session fixture has access to all test case names that are about to run, and each name gives the
            configuration name exactly (PI60.2.2).
         2. The instances get only the cases that pytest selected; without a selection, all cases (TD110).
         3. The design basis reads `request.session.items` and takes "the tests whose configuration parameter is its
            configuration" ([pytest_integration.md](../pytest_integration.md) section 3.3). `selected_cases()` of the
            prototype ([harness.py:27-39](../../_prototypes/pytest_integration/harness.py#L27-L39)) filters by the
            module of the fixture and by a parameter name. The module filter does not fit, because one test module
            holds many configuration classes (TD10; [prototype_changes.md](../prototype_changes.md) section 2.6.3).
         4. The selected cases go to the ranks in the order of `components`
            ([instance_a.md](../instance_a.md) section 2.2.3, field `cases`).
      3. Candidate owning file: [pytest_integration.md](../pytest_integration.md) (candidate; the user decides).
      4. Used by: Steps 74, 75, 76.
      5. User decisions: none.
   6. **E62.6: the rule "none of these files exists" of PI60.2.2 against HL120.**
      1. Undefined:
         1. which files the test "If none of these files exists, it's a fresh run" reads for a selected
            configuration: only the log of rank 0 of A and of B, the logs of the ranks 0 to N-1, every file that
            matches `<instance>_rank_*.jsonl`, or the configuration directory. HL120 says that every part of the
            harness "never infers" the set of ranks "from the files that exist", and that for the pytest part an
            instance without a `world_size` value in the log of rank 0 "has no records";
         2. the set "all rank log files" of the pass-record condition for an instance without a usable N, for example
            an instance B that did not start (TD115), and for a configuration directory that holds rank logs but no
            log of rank 0.
      2. Fixed by the sources:
         1. Without `--xdit_allow_rerun`, the session is always a fresh run (PI40, PI60.2.1).
         2. With the option, the fixture inspects the rank logs of the configurations of the cases to run. If no
            such file exists, the session is a fresh run. Otherwise the session is a fresh run if and only if all
            rank logs have the record `case=<case_id> pass=true` for all cases to run, and it is a rerun in every
            other case. A rank log that does not exist is a log without records (PI60.2.2, HL120).
         3. One mode applies to the whole session (PI60.2; [index.md](../index.md) section 3.6.1).
         4. For the pytest part, N of an instance is the `world_size` value in the log of rank 0 (HL120).
         5. One reader of the rank logs serves the launcher, the pytest part and `InstanceB`
            ([spec_update.md](../../spec_update.md) `files.md`: 16). E36.3 gives its rule for a file that does not
            exist, and E36.5 gives the rule for N.
      3. Candidate owning file: [pytest_integration.md](../pytest_integration.md) (candidate; the user decides).
      4. Used by: Steps 74, 78.
      5. User decisions: none.
   7. **E62.7: `pytester` and the inner sessions of the tests of the harness.**
      1. Undefined:
         1. how the tests get the `pytester` fixture. The `pytester` plugin is not active by default.
            [pytest.ini](../../../../pytest.ini) and [conftest.py](../../../conftest.py) of `tests/` do not enable it,
            and both files are outside `tests/component`. The fact of item 3.4.2.4.1 limits a `pytest_plugins`
            variable in `tests/component/conftest.py`;
         2. which tests run the inner session in the test process and which in a separate process.
            [test_definition.md](../test_definition.md) section 7.4.1 names `pytester` runs in one process. The output
            tests of the prototype use a separate process, "so the inner session writes to a real pipe as in CI, or to
            a pseudo-terminal"
            ([test_harness_output.py:3-4](../../_prototypes/pytest_integration/harness_output_tests/test_harness_output.py#L3-L4));
         3. how an inner session, whose working directory is a temporary directory, imports `harness`, loads the
            plugin (E62.4), and makes `harness` importable for the launcher and the ranks that it starts ("from the
            working directory or from `PYTHONPATH`", [spec_update.md](../../spec_update.md) `processes.md`: 11).
      2. Fixed by the sources:
         1. The tests for the errors during collection run pytest several times in one process, "for example with
            `pytester`" ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 8).
         2. The fake runner reaches the ranks through the environment variable `XDITTEST_RUNNER_FACTORY`, which goes
            through pytest, the launcher and torchrun without a change ([instance_a.md](../instance_a.md) section
            2.2.6.3).
         3. E01.2 gives the location of the tests of the harness and of their helpers, and E01.1 gives the import
            mechanism, also for the module of the fake runner factory in the ranks.
         4. Other gate steps define these points, also for an instance that an inner session starts, and this step
            does not ask them again: the master address and the master port of the instances (E17.8, Step 17), the
            way in which the control of the faults reaches the ranks through pytest and the launcher (E46.1.1.6,
            Step 46), the marker of the tests that start `gloo` ranks (E01.2.1.6, Step 01), and the
            selection of the tests of the harness in a CPU run (E46.5, Step 46).
      3. Candidate owning file: `harness_tests.md`, which [spec_update.md](../../spec_update.md)
         (`harness_tests.md (new file)`: 1) asks for (candidate; the user decides).
      4. Used by: Steps 74, 75, 76, 77, 78, 79.
      5. User decisions: none.
   8. **E62.8: the channel of the warnings of PM80, PM85 and PM90.**
      1. Undefined:
         1. how the case fixture "issues a warning": `warnings.warn()` or another channel, and the warning category;
         2. what happens when the user turns warnings into errors (`-W error`, `filterwarnings`). An exception from
            the warning call in the case fixture gives the outcome "error" and stops the other warnings, but PM80,
            PM85 and PM90 apply "whatever the pytest outcome is".
      2. Fixed by the sources:
         1. The case fixture issues the warnings, one for each unit that PM80, PM85 and PM90 name, whatever the
            outcome of the case is, also in a rerun (PM80, PM85, PM90;
            [spec_update.md](../../spec_update.md) `pytest_integration.md`: 9 and 12).
         2. PM80 gives its message word for word. E65.1 covers the layout of the messages of PM85 and PM90.
      3. Candidate owning file: [pytest_integration.md](../pytest_integration.md) (candidate; the user decides).
      4. Used by: Steps 77, 78, 79. E65.1 (Step 65) names this entity for the channel and does not ask it again.
      5. User decisions: none.
   9. **E62.9: the marker file of a configuration directory.**
      1. Undefined: if a marker file exists. If it does: its name and content, the step that writes it (the creation
         of the directory, Step 76), the check before the deletion (Step 74), and the outcome for a directory
         without it.
      2. Fixed by the sources:
         1. A fresh run deletes the directories of the configurations that have cases to run, with all their
            content, and PI60.2.3 states no condition for the deletion.
         2. There is no lock: no code prevents parallel sessions (FD10;
            [spec_update.md](../../spec_update.md) `files.md`: 1).
         3. The requirements do not mention a marker file: "Ask the user whether it stays"
            ([spec_update.md](../../spec_update.md) `files.md`: 2). PI60, TD115 and FD10 take the place of the
            lock, the marker file, the state ABOUT_TO_START and the instance status CLEAN of the design basis
            ([spec_update.md](../../spec_update.md) `pytest_integration.md`: 2; `prototype_changes.md`: 2;
            [pytest_integration.md](../pytest_integration.md) sections 3.4-3.6;
            [prototype_changes.md](../prototype_changes.md) section 2.8).
      3. Candidate owning file: `files.md` (candidate; the user decides).
      4. Used by: Steps 74, 76. Q74.2 and Q76.2 (Step 73) build on this entity.
      5. User decisions: none.
   10. **E62.10: the fixture that raises the error of PM10.1, and B after a failed launcher of A.**
       1. Undefined:
          1. which fixture raises the error after a nonzero exit of a launcher. The design basis raises in the
             configuration fixture ([pytest_integration.md](../pytest_integration.md) section 3.6;
             [prototype_changes.md](../prototype_changes.md) section 2.1.3). pytest then does not run the case
             fixture, so the warnings that "the case fixture must issue" "whatever the pytest outcome is" (PM80,
             PM85, PM90) do not come. The other form: the configuration fixture keeps the reason in its result
             (E62.3), and the case fixture raises after the warnings;
          2. if the configuration fixture runs the launcher of B after a nonzero exit of the launcher of A when the
             rank logs of A have a DUMPED record. TD115 states only the DUMPED condition;
          3. confirmation that the cases of a second start (TD70) get no warning of PM80, PM85 and PM90, because the
             configuration fixture stops the configuration;
          4. confirmation that PM10.1 applies only in the session that ran the launcher. A rerun runs no
             launcher (PI10.2), and no source defines a record of the failure of a launcher.
       2. Fixed by the sources:
          1. A nonzero exit of a launcher gives every case of the configuration a pytest error, and the message has
             the reason that the launcher prints to stderr (TD140, PM10.1;
             [spec_update.md](../../spec_update.md) `pytest_integration.md`: 10; `processes.md`: 22).
          2. A check of the configuration fixture stops a configuration that starts a second time in one session
             (TD70; [test_definition.md](../test_definition.md) section 7.4.5).
       3. Candidate owning file: [pytest_integration.md](../pytest_integration.md) (candidate; the user decides).
       4. Used by: Steps 67, 68, 76, 77, 79. E65.1 (Step 65) names this entity for the fixture that raises the error of
          PM10.1 and does not ask it again. Q74.2 and Q76.2 (Step 73) build on this entity.
       5. User decisions: none.
4. **Single-step questions.**
   1. Step 63:
      1. **Q63.1.** Do `harness.Deadlines` and `harness.Reference` check their fields when the user makes the object,
         or only in the decorator? Evidence: [test_definition.md](../test_definition.md) section 1.9.1 says that the
         decorator checks the rules "when it gets the class, so that each message can name the class", in a fixed
         order, and sections 4 and 6.4 say only "checks during collection". A check in `__post_init__()` raises in the
         body of the test module, before the decorator runs: its message cannot name the class, and it comes before
         the check of section 1.9.1.1. No source permits or forbids such a check. `harness.Tolerance` is a
         `typing.NamedTuple` (section 5.1.3), which accepts every value when it is made, so its check can run only
         in the decorator.
      2. **Q63.2.** Does the answer to Q08.2 (Step 01) also apply to the fields `abs` and `rel` of
         `harness.Tolerance`? Q08.2 asks the rule one time, for `num_gpus`: is a `bool` in a place that requires a
         number a `TypeError` or a `ValueError` ([test_definition.md](../test_definition.md) sections 1.9.3 and
         3.1.4.5). Evidence for this question: section 5.1.4 says "a finite `int` or `float` that is not negative
         and not a `bool`", and no source gives the tolerances a rule of their own. If the answer for the tolerances
         differs from the answer to Q08.2, the specification must state the two rules. A change of the code of Step
         08 is a change of an earlier decision, which the user decides ([plan.md](../plan.md) section 3.4.2).
   2. Step 64:
      1. **Q64.1.** Which checks run at [test_definition.md](../test_definition.md) section 1.9.1.1 and which at
         section 1.9.1.4, where two sections state the same rule? Evidence: section 2.2.4 says that `components` "is
         required and must not be empty", and section 5.1.7 lists "`components` is a non-empty mapping with `str`
         keys" under the checks of the tolerances. Section 2.2 gives the types of `fidelity_check_override`,
         `deadlines` and `reference`, and sections 4, 6.4 and 8.4 give the checks of their contents. Section 2.2.3
         says that `overrides` is a mapping or `None`, and section 3.1.3.1 states the same rule in the merge, which
         is at section 1.9.1.3 (the code of Step 08). The order of section 1.9.1 decides which error the user sees
         when a configuration call has two errors.
5. **Procedure.**
   1. The agent that runs this step checks each entity of item 3 against the sources, shows the user the exact list of
      what is not defined, and stops.
   2. The user has the specification updated in a specification session. A step that uses an entity is blocked until
      the specification defines the entity ([plan.md](../plan.md) section 3.3.5).
   3. When the specification defines an entity, the agent writes the file and the section of the definition into the
      table of item 6. That location is authoritative for the later steps, also when [plan.md](../plan.md) section
      1.3 lists the file as outdated (section 1.1.4).
   4. The agent asks the user each question of item 4 and writes each answer into item 5 of the step that uses it.
   5. Each edit of a plan document or of a specification document goes through the modification gate of the user
      ([plan.md](../plan.md) section 3.2.8).
6. **Location table.**

   | Entity | Defined in (file, section) |
   |---|---|
   | E62.1 | |
   | E62.2 | |
   | E62.3 | |
   | E62.4 | |
   | E62.5 | |
   | E62.6 | |
   | E62.7 | |
   | E62.8 | |
   | E62.9 | |
   | E62.10 | |

7. **Pass criteria.** Each row of the table of item 6 has a location, and the specification text at that location
   answers every question of the entity. Item 5 of Step 63 and of Step 64 holds an answer for each question of
   item 4. Step 63 needs only the answers to Q63.1 and Q63.2; it does not wait for the entities. Step 64 needs E62.1,
   E62.2 and the answer to Q64.1.

## Step 63: Configuration types and parameter validation

1. **Type and goal.** `code`. Implement the public value types `harness.Tolerance`, `harness.Deadlines` and
   `harness.Reference`, and the functions that check the parameters `yaml_path`, `entry`, `components`,
   `fidelity_check_override`, `deadlines` and `reference` of the configuration call and copy its mapping parameters
   other than `overrides`. Step 64 calls these functions in the order of
   [test_definition.md](../test_definition.md) section 1.9.1.
2. **Prerequisites.** Step 02 (the package `harness`). Step 62 (gate; this step needs the answers to Q63.1 and Q63.2
   and no shared entity of Step 62). Step 01 (gate; E01.1 and E01.2 for the tests, and the answer to Q08.2, which
   Step 08.5 holds). Step 32 (gate; only E32.3.2.4, the one place of the permitted dtype names) and Step
   52 (gate; only E52.2, which says who resolves a `None` deadline to the default of A or B and which step holds the
   table of the defaults).
3. **Target files.**
   1. `xDiT/tests/component/harness/config_types.py` (suggested).
   2. `<harness tests>/test_config_types.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) TD10, TD100, TM10, TM50, IA50, IB10.1, IB70, IB80, HL150,
      UC4, UC10.
   2. Up-to-date specification: [test_definition.md](../test_definition.md) sections 1.3, 1.8, 1.9.1, 1.9.3, 2.2, 4,
      5.1, 6 and 8.
   3. Handover notes: [spec_update.md](../../spec_update.md) (`pytest_integration.md`: 11; `processes.md`: 8).
   4. Design basis: none.
5. **Answers to single-step questions.**
   1. Q63.1: not answered (asked in Step 62).
   2. Q63.2: not answered (asked in Step 62).
6. **Scope and key invariants.**
   1. `harness.Tolerance` is a `typing.NamedTuple` with the fields `abs` and `rel`. The default of each field is
      `1e-10` ([test_definition.md](../test_definition.md) section 5.1.3; TM10, TM50).
   2. A tolerance value is a finite `int` or `float` that is not negative and not a `bool`. The value 0 is valid: the
      harness does not reject it, and the user is responsible
      ([test_definition.md](../test_definition.md) section 5.1.4).
   3. `harness.Deadlines` is a frozen dataclass with the keyword-only fields `loading`, `run`, `after_run`, `cleanup`,
      `call` and `since_last_record`. Each field is a positive `datetime.timedelta`, or `None` (the default) for the
      default deadline of the instance. The checks during collection are the types and the positive values
      ([test_definition.md](../test_definition.md) sections 6.1, 6.2 and 6.4).
   4. The default deadlines of A and of B are the values of the table of
      [test_definition.md](../test_definition.md) section 6.1 (TD100). E52.2 says which part of the harness replaces
      `None` by a default, and which step holds the table of the defaults. If the location of E52.2 gives the table
      to the pytest side, this step holds it. If it gives the table to the launcher, the step of Stage 4 that E52.2
      names holds it, and this step has no copy of the values.
   5. `harness.Reference` is a frozen dataclass with these keyword-only fields
      ([test_definition.md](../test_definition.md) section 4; IB70):
      1. `dtype`: one of `"float32"` (the default), `"bfloat16"` and `"float16"`. The set of these names exists one
         time for this step and for `InstanceB.__init__()` (Step 34), at the place that E32.3.2.4 defines;
      2. `self_attention_backend`: the default is `"sdpa_efficient"` (IB80);
      3. `cross_attention_backend`: `None` (the default) or a backend name;
      4. `fidelity_check_override`: a mapping from a component path to a `bool`, or `None` (the default);
      5. `deadlines`: a `harness.Deadlines` or `None` (the default).
   6. The checks of `harness.Reference` are the types of the fields, the value of `dtype`, and that each backend name
      is a non-empty `str` (or `None` for `cross_attention_backend`). The harness does not check the backend names
      against xDiT ([test_definition.md](../test_definition.md) section 4). The step does not change the layer-3
      builder of Step 33: E32.1.2.8 gives the form in which the builder gets the parameters of B, and Step 76
      gives the fields of `harness.Reference` to the builder in that form.
   7. `components` is a non-empty mapping with `str` keys. Each value is a mapping with `str` keys and
      `harness.Tolerance` values, and a value can be an empty mapping. The step does not check the syntax of the
      output names ([test_definition.md](../test_definition.md) section 5.1.7). The syntax check of the component
      paths belongs to Step 64 (section 1.9.1.6).
   8. `fidelity_check_override` and `reference.fidelity_check_override`: each key must be a key of `components`, and
      each value must be a `bool`. A path that is not a key has the flag `False` in A and the flag of A in B
      ([test_definition.md](../test_definition.md) sections 8.2-8.4; IA50).
   9. Copies ([test_definition.md](../test_definition.md) section 2.2.8): a mapping parameter is a
      `collections.abc.Mapping`. The step converts `components` and each of its values, `fidelity_check_override` and
      `reference.fidelity_check_override` to `dict` objects with `dict()`, so that a `types.MappingProxyType` works
      and no configuration keeps a reference to a mutable value of the caller. The copy of `overrides` is a part of
      the merge ([test_definition.md](../test_definition.md) section 3.1.3) and belongs to Step 08. This step does not
      copy `overrides` again.
   10. A value of a wrong type raises `TypeError`, and every other error raises `ValueError`. A check tests the type
       of a value before it uses the value ([test_definition.md](../test_definition.md) sections 1.9.3 and 1.9.3.1).
       The step gives one function for each group of rules (sections 2.2, 4, 5.1, 6 and 8), so that Step 64 can call
       them in the order that Q64.1 gives and can add the module, the class and the rule to the message (section
       1.9.3.2).
   11. The module imports no torch and no xfuser at module level. Reasons: the decorator imports it during
       collection ([test_definition.md](../test_definition.md) sections 1.8 and 4;
       [spec_update.md](../../spec_update.md) `pytest_integration.md`: 11), and the values of `dtype` are strings for
       this reason (section 4.1).
   12. The types of the two parameters that are not mappings and not harness types
       ([test_definition.md](../test_definition.md) sections 2.2.1 and 2.2.2): `yaml_path` is a `str`, an
       `os.PathLike` or `None`, and `entry` is a `str` or `None`. The rule "only one of `yaml_path` and `entry` is
       set" (section 3.1.1.3) is in the step that the location of E01.6 names (Step 05 or Step 08), and the check
       that `overrides` is a mapping (section 3.1.3.1) is in Step 08.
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
      section 6.1.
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
      `None` for `entry`, and a value of another type is a `TypeError`.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_config_types.py`, with the working directory and the options
      that Step 01 records.
   2. Checklist:
      1. the field names, the defaults and the keyword-only frozen dataclasses agree with
         [test_definition.md](../test_definition.md) sections 4, 5.1 and 6;
      2. the place of the checks agrees with the answer to Q63.1;
      3. no check goes beyond the rules of sections 2.2, 4, 5.1, 6 and 8;
      4. the module imports no torch and no xfuser at module level;
      5. a value of a wrong type raises `TypeError` and every other error raises `ValueError`, with the answers to
         Q08.2 and Q63.2;
      6. no checked value keeps a reference to a mutable mapping of the caller, and the step does not copy
         `overrides`.

## Step 64: TD70 registry, `@configuration`, and the lazy exports of `harness/__init__.py`

1. **Type and goal.** `code`. Implement the decorator `harness.configuration()` with all checks during collection,
   the TD70 registry of the session, the hook `pytest_generate_tests()` of the configuration class, the members that
   the decorator adds to the class, and the lazy exports of `harness/__init__.py`.
2. **Prerequisites.** Step 02 (`harness/__init__.py`, the names of Appendix A), Step 06 (`parse_component_path()`),
   Step 08 (the entry, the merge and the checks of the merged xDiT settings), Step 63. Step 01 (gate, passed: E01.1,
   E01.2, E01.3 and E01.7; the answer to Q05.2, which Step 05.5 holds) and Step 62 (gate, passed: E62.1 and
   E62.2, and the answer to Q64.1). The tests of this step do not need Step 74: they empty the registry themselves.
3. **Target files.**
   1. `xDiT/tests/component/harness/<decorator module>.py` (suggested; the name is E01.3).
   2. `xDiT/tests/component/harness/__init__.py` (mandated: [test_definition.md](../test_definition.md) section 1.3).
      The file exists from Step 02 on and imports nothing; this step adds the lazy exports.
   3. `<harness tests>/test_configuration_decorator.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) TD10, TD20, TD30, TD40, TD60, TD70, TD80, TD85, CP20, CP60,
      CP140, CP150, PI50, PI60.1, FD40, HL30, HL120, HL160; [requirements_appendix_a.md](../requirements_appendix_a.md)
      (`check_config_name()`, `tstcase_id()`, `metrics_file_path()`).
   2. Up-to-date specification: [test_definition.md](../test_definition.md) sections 1.3-1.9, 2.2 and 7;
      [component_paths.md](../component_paths.md) sections 1.4 and 2; [instance_a.md](../instance_a.md) sections
      2.3.3 and 2.3.4.
   3. Handover notes: [spec_update.md](../../spec_update.md) (`pytest_integration.md`: 1, 6 and 11;
      `harness_tests.md (new file)`: 8). Of item 8, this step holds the errors of the decorator, and Step 78 holds the
      tests in a pytest session.
   4. Facts: [pytest-sibling-package-import.md](../_facts/pytest-sibling-package-import.md).
   5. Design basis: none. `make_test` of [pytest_integration.md](../pytest_integration.md) sections 2 and 3 does not
      apply (TD10; [spec_update.md](../../spec_update.md) `pytest_integration.md`: 1).
5. **Answers to single-step questions.**
   1. Q64.1: not answered (asked in Step 62).
6. **Scope and key invariants.**
   1. The configuration call is `harness.configuration(*, yaml_path=None, entry=None, overrides=None, components,
      fidelity_check_override=None, deadlines=None, reference=None)`. All parameters are keyword-only, and the call
      has no `name` parameter ([test_definition.md](../test_definition.md) section 2.2; TD60).
   2. `harness.configuration(...)` only stores its parameters and returns the decorator. The decorator checks the
      rules when it gets the class, in the order of [test_definition.md](../test_definition.md) sections
      1.9.1.1-1.9.1.8, and stops at the first error. E01.7 gives the place of the checks of `name`, and the answer to
      Q64.1 gives the place of the rules that two sections state.
   3. The rules of the configuration class ([test_definition.md](../test_definition.md) section 1.4): the decorated
      object is a class; its name starts with `Test` (TD10); its only base class is `object`; the keys of
      `cls.__dict__` do not contain `__init__`, `__new__`, `__test__`, `test_c`, `pytest_generate_tests` or a name
      that starts with `xdittest_`; `cls.__qualname__` is equal to `cls.__name__`. The class can define all other
      members, and the harness does not check them (section 1.4.3).
   4. The decorator calls the checks of the parameter types of Step 63 (section 1.9.1.1, with the split that the
      answer to Q64.1 gives), the entry helper, the merge and the checks of the merged xDiT settings of Step 08, which
      hold the check and the copies of `overrides` (section 1.9.1.3), the other functions of Step 63 (section
      1.9.1.4), `parse_component_path()` of Step 06 for each key of
      `components` (section 1.9.1.6; CP60, CP140), and `metrics_file_path(".", <configuration name>, <case
      identifier>)` of Appendix A for each case (section 1.9.1.7; FD40). The entry helper of Step 08 resolves a
      relative `yaml_path` from `os.getcwd()`; the decorator calls it when it runs (section 2.2.1; TD20).
   5. Messages and exception types ([test_definition.md](../test_definition.md) section 1.9.3): a value of a wrong
      type raises `TypeError`, and every other error raises `ValueError`. The message names the module, the class and
      the rule. If a function that the decorator calls raises the error, the decorator raises an exception with this
      information, chained with `raise ... from` (section 1.9.3.2). The answer to Q05.2 (Step 01) gives the class of
      an error of the YAML reader of Step 05. Python itself raises the `TypeError` for a
      missing or an unknown parameter of `harness.configuration()` (section 1.9.3.3).
   6. The TD70 registry ([test_definition.md](../test_definition.md) section 7.4): one registry of the pytest
      session holds the name, the module and the class of each configuration.
      1. The decorator registers a configuration after all other checks, so the registry holds only configurations
         that passed them (section 1.9.1.8).
      2. If the registry has the name already, the decorator raises an error that names both classes and both
         modules (section 7.4.1).
      3. If the registry has a class with the same module and the same qualified name, the decorator raises an error
         (section 7.4.2).
      4. The module gives a function that empties the registry (suggested name: `reset_registry()`). The harness
         plugin calls it in `pytest_configure` (section 7.4.1); that call belongs to Step 74.
      5. Because the decorator registers during the import of the test module, the checks cover the configurations
         that `-k` deselects (TD70; section 7.4.4). Step 78 tests this with a pytest session.
   7. The decorator adds `test_c`, the class-scoped fixture `xdittest_configuration`, the function-scoped fixture
      `xdittest_case` and the hook `pytest_generate_tests()` to the class, and it returns the same class
      ([test_definition.md](../test_definition.md) section 1.5; TD10, TD40). The argument lists of these members
      follow E62.1 and E62.2. The members are the same for every configuration (section 1.6; HL30).
   8. `pytest_generate_tests()` ([test_definition.md](../test_definition.md) sections 1.5.4, 1.9.2 and 7.4.3):
      1. it raises an error if `metafunc.module.__name__` differs from `metafunc.cls.__module__`, or if
         `metafunc.definition.parent.name` differs from `metafunc.cls.__name__`;
      2. it gives `test_c` one case for each key of `components`, in the order of the keys (section 2.2.4), with the
         ID `tstcase_id(<configuration name>, <case identifier>)` (PI50, PI60.1, CP150), in the form that E62.1
         defines;
      3. it does not parametrize the other test functions of the class.
   9. Imports. The decorator runs during collection: it builds no model, does not import the xDiT runtime and starts
      no GPU work ([test_definition.md](../test_definition.md) section 1.8). The decorator module, and the modules
      that it imports at module level, import no torch and no xfuser. The decorator attaches the fixtures and `test_c`
      without an import of torch at collection time, for example with functions that import the runtime modules
      inside their bodies ([spec_update.md](../../spec_update.md) `pytest_integration.md`: 11). Steps 76 and 77 give
      the runtime code of the bodies, and Step 77 completes the wiring. Until Step 77, the tests of this step stop at
      collection or call the decorator and the hook directly.
   10. This step adds no module-level function whose name pytest reads as a test or as a hook to the decorator
       module. Reason: if the name of a module of the package matches `python_files`, pytest collects its
       module-level `test_*` functions and `Test*` classes, and its `pytest_*` functions act as hooks of that module
       ([pytest-sibling-package-import.md](../_facts/pytest-sibling-package-import.md) fact 3 and consequence 2;
       E01.3).
   11. `harness/__init__.py` exports `configuration`, `Tolerance`, `Deadlines` and `Reference`, the public names
       that [test_definition.md](../test_definition.md) sections 2.1, 2.2, 4, 5.1 and 6 use, with a module
       `__getattr__` (PEP 562). It imports no harness module, no torch, no xfuser and no pytest at module level
       ([test_definition.md](../test_definition.md) section 1.3; [instance_a.md](../instance_a.md) sections 2.3.3 and
       2.3.4).
   12. Not in this step: the check for an added parametrization of `test_c` (the harness has none,
       [test_definition.md](../test_definition.md) section 1.6.1); the reset of the registry in `pytest_configure`
       and the session fixture (Step 74); the configuration fixture (Step 76); the case fixture and `test_c`
       (Step 77); the errors of the flags, which the launcher finds (section 1.9.6).
7. **Estimated production code lines.** About 150-170. The parts: the class rules (about 20), the ordered calls of
   the checks of Steps 06, 08 and 63 with the chained messages (about 50), the registry with its two checks and the
   reset (about 20), the four members with their deferred imports (about 25), `pytest_generate_tests()` (about 20),
   and the lazy exports (about 15).
8. **Required tests.** Each test empties the registry itself before it uses the decorator.
   1. Each error of [test_definition.md](../test_definition.md) section 1.9.1, and the order of two errors of
      different items: wrong parameter types; an object that is not a class; a class name without `Test`; a base
      class other than `object`; each forbidden member name; a class in a function and a class in a class; an error
      of the merged xDiT settings (for example no `model`), which arrives with the module, the class and the rule and
      with the chained cause; errors of the parameters of B, of the tolerances, of the deadlines and of the flags; a
      wrong configuration name; a `name` that is not a `str`, which is a `TypeError` (section 1.9.3.1), if the
      location of E01.7 puts the checks of `name` into this step; a path that breaks the syntax and the call number
      0 on the last element; a metrics basename longer than 255 bytes; the same configuration name in two classes,
      with both classes and both modules in the message; the same module and qualified name two times.
   2. A configuration whose check fails is not in the registry: the same name is free for a later valid class.
   3. The permitted members stay permitted: helper methods, class attributes, other test functions, fixtures and
      `pytestmark` ([test_definition.md](../test_definition.md) section 1.4.3).
   4. `pytest_generate_tests()`, with a stand-in for `metafunc`: a class that another module imports is an error; a
      class under a second name (`TestB = TestA`) is an error; another test function of the class gets no
      parametrization; the IDs of `test_c` are equal to `tstcase_id()` and follow the order of `components`, also
      for a path with characters other than ASCII. Steps 77 and 78 hold these checks in a pytest session.
   5. Imports, each in a separate interpreter process: `import harness` loads no `harness.*` module, no torch, no
      xfuser and no pytest; the access to `harness.configuration`, `harness.Tolerance`, `harness.Deadlines` and
      `harness.Reference` loads no torch and no xfuser; the definition of a decorated class loads no torch and no
      xfuser ([test_definition.md](../test_definition.md) sections 1.3 and 1.8). The tests of the earlier steps that
      import a module of `harness` in a separate interpreter, for example those of Steps 02 and 14, still pass with
      the lazy exports.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_configuration_decorator.py`, with the working directory and the
      options that Step 01 records. Also run `python -m pytest --collect-only` on the directory `tests/component` as
      Step 01 records it, and check that pytest collects no test from a module of `harness/`.
   2. Checklist:
      1. the order of the checks agrees with [test_definition.md](../test_definition.md) section 1.9.1, with E01.7
         and with the answer to Q64.1;
      2. each message names the module, the class and the rule, and a wrapped error keeps its cause;
      3. the argument lists of the members and the parametrization agree with the locations that Step 62 records for
         E62.1 and E62.2;
      4. the registry holds only valid configurations, and no test depends on the order of the tests;
      5. `harness/__init__.py` passes the import checks of item 8.5, and the import checks of the earlier steps
         still pass.
