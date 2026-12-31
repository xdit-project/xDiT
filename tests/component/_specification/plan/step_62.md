# Step 62: Specification gate: pytest contract

Plan rules: [plan.md](../plan.md). Stage overview: [stage_5_test_definition.md](stage_5_test_definition.md).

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
            functions of the class ([test_definition_1.md](../test_definition_1.md): 1.5.4; [requirements_PI.md](../requirements_PI.md): PI60.1).
         2. `test_c` has exactly one parametrization. Its ID is `<configuration_name>/<case_part>`, which
            `tstcase_id()` of [Appendix A](../requirements_appendix_a.md) makes (PI50).
         3. "The decorator defines the arguments of `test_c`", but the text does not list them. A direct
            parametrization of the name of a fixture replaces that fixture
            (test_definition_1.md: 1.6.1).
         4. pytest groups the tests by the values of parameters with module, package or session scope, and it sets up
            the configuration fixture once for each value of a class-scoped parameter that the fixture uses ([requirements_TD.md](../requirements_TD.md): TD85).
            The definition must keep one set-up of the configuration fixture for each configuration class (TD40).
         5. The reserved member names are `test_c`, `pytest_generate_tests` and the names that start with `xdittest_`
            (test_definition_1.md: 1.4.3).
         6. The design basis gives the configuration as an indirect parameter with module scope, made by `make_test`
            ([pytest_integration.md](../pytest_integration.md) section 3.1.1). This does not apply: TD10 and TD40
            require the decorator and a class-scoped configuration fixture
            ([su_pytest_integration.md](../../su_pytest_integration.md): 1). If the value of the parameter is a
            configuration object, the rule "configuration objects compare by identity"
            ([pytest_integration.md](../pytest_integration.md) section 3.1.4) is a part of the question.
         7. `record_property` is not in the requirements, and the decision "keep it or remove it" is open
            ([su_checks.md](../../su_checks.md): 7). E65.10 (Step 65) holds that decision, and the
            answer to item: 3.1.1.5 follows it.
      3. Candidate owning file: [pytest_integration.md](../pytest_integration.md), which describes what the members of
         the class do (test_definition_1.md: 1.5) (candidate; the user decides).
      4. Used by: Steps 64, 75, 76, 77.
      5. User decisions: none.
   2. **E62.2: the session fixture, `run_mode` and the state of a session.**
      1. Undefined:
         1. the name of the session-scoped fixture of [requirements_FD.md](../requirements_FD.md): FD10 and of PI60.2, if these are one fixture or two, and if a
            fixture is `autouse`;
         2. how the "global `run_mode` flag" of PI60.2 is exposed to "other test code": its name, its type and its
            values;
         3. how other fixtures and test functions get the resolved absolute roots (FD10 says only "stores directories
            somehow");
         4. where the set of the names of the configurations that started is kept, and when it is emptied. The design
            basis keeps the set for "the pytest process" ([pytest_integration.md](../pytest_integration.md) section
            3.2). TD70 and [test_definition_7.md](../test_definition_7.md): 7.4.5 speak of "one session", and the
            tests of the harness run several sessions in one process
            (test_definition_7.md: 7.4.1);
         5. the module that defines the session fixture (the plugin or `conftest.py`; see E62.4).
      2. Fixed by the sources:
         1. The fixtures of a configuration class are the members `xdittest_configuration` (class scope) and
            `xdittest_case` (function scope) (test_definition_1.md: 1.5.2-1.5.3;
            TD40). The design basis puts both fixtures into `tests/component/conftest.py`
            ([prototype_changes.md](../prototype_changes.md) section 2.6.2). This does not apply (TD10;
            [su_prototype_changes.md](../../su_prototype_changes.md): 3).
         2. A session-scoped fixture selects the run mode, sets the flag and, in a fresh run, deletes the
            configuration directories before the first configuration fixture runs (PI60.2, PI60.2.3).
         3. A session-level fixture resolves `--xdit_data_dir` and `--xdit_metrics_dir` and checks them with
            `check_roots()` (FD10; [Appendix A](../requirements_appendix_a.md)).
         4. The two modes are the fresh run and the rerun (PI10). The metrics record holds the run mode ([requirements_TM.md](../requirements_TM.md): TM70.4).
      3. Candidate owning file: [pytest_integration.md](../pytest_integration.md) (candidate; the user decides).
      4. Used by: Steps 64, 74, 76, 77. The definition of E65.3 (Step 65) uses the values of `run_mode`. Q74.2 and Q76.2
         (Step 73) build on this entity.
      5. User decisions: none.
   3. **E62.3: the result object of the configuration fixture.**
      1. Undefined:
         1. the fields of the object that `xdittest_configuration` returns, and if the object is immutable;
         2. if the configuration fixture reads and aggregates the rank logs one time ("processes results", TD40), or
            if each case fixture reads them ("the case fixture inspects all rank log files", [requirements_PM.md](../requirements_PM.md): PM20). E65.7 (Step 65)
            refers to this item and does not ask it again; one definition answers the point for both entities;
         3. what `xdittest_case` gives to `test_c`. E65.7 defines the result of the outcome resolver (Step 67) and
            the inputs of the check runner (Step 71), and the value must carry them. This item and E65.7 depend on
            each other, so one specification session defines this entity and E65.7 together.
      2. Fixed by the sources:
         1. The configuration fixture gives its results to the case fixtures through its return value, not through
            `self` and not through class attributes (TD40 and its rationale).
         2. The test function gets the results of the configuration fixture and the rank logs
            (su_checks.md: 3).
         3. The reason that a launcher prints to stderr for a nonzero exit goes into the message of the error of
            PM10.1 (TD140; su_pytest_integration.md: 10). E62.10 asks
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
            (test_definition_7.md: 7.4.1;
            su_pytest_integration.md: 6). The plugin also registers the options
            of PI20.
         2. `tests/component/conftest.py` exists from Step 02 on with `collect_ignore = ["harness", "_prototypes"]`
            (test_definition_1.md: 1.3.1), and pytest needs a `conftest.py`
            in `tests/component` to import `harness`
            ([_facts/pytest-sibling-package-import.md](../_facts/pytest-sibling-package-import.md): fact 2; E01.1).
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
            functions act as hooks (_facts/pytest-sibling-package-import.md: consequence 2; E01.3).
         6. The mechanism keeps the definitions of Step 01: how pytest, the launcher and the ranks import `harness`
            (E01.1), and how the tests of the prototype run next to the package `harness` (E01.5).
      3. Candidate owning file: [pytest_integration.md](../pytest_integration.md) (candidate; the user decides).
      4. Used by: Steps 74, 78, 81.
      5. User decisions: none.
   5. **E62.5: how the harness recognizes its items in `session.items`.**
      1. Undefined:
         1. the test that tells if an item of `session.items` is a case of a configuration class. A configuration
            class can have other test functions (test_definition_1.md: 1.4.3), and one
            session can hold tests that are not tests of the harness;
         2. how the session fixture and the configuration fixture get the configuration name and the case identifier
            of an item: from the test case ID with `parse_tstcase_id()` (the wording of PI60.2.2), or from the
            parameter of E62.1;
         3. how the configuration fixture finds the items of its own configuration (by the class object or by the
            configuration name);
         4. confirmation that an item of `test_c` with an added parametrization gets no special handling
            (test_definition_1.md: 1.6.1: "The harness does not check them, and the user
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
            ([instance_a_2_2.md](../instance_a_2_2.md): 2.2.3, field `cases`).
      3. Candidate owning file: [pytest_integration.md](../pytest_integration.md) (candidate; the user decides).
      4. Used by: Steps 74, 75, 76.
      5. User decisions: none.
   6. **E62.6: the rule "none of these files exists" of PI60.2.2 against [requirements_HL.md](../requirements_HL.md): HL120.**
      1. Undefined:
         1. which files the test "If none of these files exists, it's a fresh run" reads for a selected
            configuration: only the log of rank 0 of A and of B, the logs of the ranks 0 to N-1, every file that
            matches `<instance>_rank_*.jsonl`, or the configuration directory. HL120 says that every part of the
            harness "never infers" the set of ranks "from the files that exist", and that for the pytest part an
            instance without a `world_size` value in the log of rank 0 "has no records";
         2. the set "all rank log files" of the pass-record condition for an instance without a usable N, for example
            an instance B that did not start (TD115), and for a configuration directory that holds rank logs but no
            log of rank 0;
         3. what the session fixture does when the read of the rank logs of one configuration raises (`OSError` or
            `ValueError`, [files_new_4.md](../files_new_4.md): 4.1.2, [files_new_5.md](../files_new_5.md): 5.4.2): an error for all cases of the session, or only for the cases of
            this configuration.
      2. Fixed by the sources:
         1. Without `--xdit_allow_rerun`, the session is always a fresh run (PI40, PI60.2.1).
         2. With the option, the fixture inspects the rank logs of the configurations of the cases to run. If no
            such file exists, the session is a fresh run. Otherwise the session is a fresh run if and only if all
            rank logs have the record `case=<case_id> pass=true` for all cases to run, and it is a rerun in every
            other case. A rank log that does not exist is a log without records (PI60.2.2, HL120).
         3. One mode applies to the whole session (PI60.2; [index.md](../index.md): 3.6.1).
         4. For the pytest part, N of an instance is the `world_size` value in the log of rank 0 (HL120).
         5. One reader of the rank logs serves the launcher, the pytest part and `InstanceB`
            (files_new_4.md: 4). E36.3 gives its rule for a file that does not
            exist, and E36.5 gives the rule for N.
      3. Candidate owning file: [pytest_integration.md](../pytest_integration.md) (candidate; the user decides).
      4. Used by: Steps 74, 78.
      5. User decisions: none.
   7. **E62.7: `pytester` and the inner sessions of the tests of the harness.**
      1. Undefined:
         1. how the tests get the `pytester` fixture: defined. `harness/conftest.py` sets
            `pytest_plugins = ["pytester"]` ([harness_tests.md](../harness_tests.md): 3.2.2). This item asks
            nothing more;
         2. which tests run the inner session in the test process and which in a separate process.
            test_definition_7.md: 7.4.1 names `pytester` runs in one process. The output
            tests of the prototype use a separate process, "so the inner session writes to a real pipe as in CI, or to
            a pseudo-terminal"
            ([test_harness_output.py:3-4](../../_prototypes/pytest_integration/harness_output_tests/test_harness_output.py#L3-L4));
         3. how an inner session, whose working directory is a temporary directory, imports `harness`, loads the
            plugin (E62.4), and makes `harness` importable for the launcher and the ranks that it starts
            (test_definition_1.md: 1.3).
      2. Fixed by the sources:
         1. The tests for the errors during collection run pytest several times in one process, "for example with
            `pytester`" ([su_harness_tests_new_file.md](../../su_harness_tests_new_file.md): 8).
         2. The fake runner reaches the ranks through the environment variable `XDITTEST_RUNNER_FACTORY`, which goes
            through pytest, the launcher and torchrun without a change (instance_a_2_2.md: 2.2.6.3).
         3. E01.2 gives the location of the tests of the harness and of their helpers, and E01.1 gives the import
            mechanism, also for the module of the fake runner factory in the ranks.
         4. Other gate steps define these points, also for an instance that an inner session starts, and this step
            does not ask them again: the master address and the master port of the instances (E17.8, Step 17), the
            way in which the control of the faults reaches the ranks through pytest and the launcher (E46.1.1.6,
            Step 46), the marker of the tests that start `gloo` ranks (E01.2.1.6, Step 01), and the
            selection of the tests of the harness in a CPU run (E46.5, Step 46).
      3. Candidate owning file: [harness_tests.md](../harness_tests.md) (candidate; the user decides).
      4. Used by: Steps 74, 75, 76, 77, 78, 79.
      5. User decisions: none.
   8. **E62.8: the channel of the warnings of PM80, PM85, PM90 and PM95.**
      1. Undefined:
         1. how the case fixture "issues a warning": `warnings.warn()` or another channel, and the warning category;
         2. what happens when the user turns warnings into errors (`-W error`, `filterwarnings`). An exception from
            the warning call in the case fixture gives the outcome "error" and stops the other warnings, but PM80,
            PM85, PM90 and PM95 apply "whatever the pytest outcome is".
      2. Fixed by the sources:
         1. The case fixture issues the warnings, one for each unit that PM80, PM85, PM90 and PM95 name, whatever the
            outcome of the case is, also in a rerun (PM80, PM85, PM90, PM95;
            su_pytest_integration.md: 9, 12).
         2. PM80 gives its message word for word. E65.1 covers the layout of the messages of PM85, PM90 and PM95.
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
            [su_files.md](../../su_files.md): 1).
         3. The requirements do not mention a marker file: "Ask the user whether it stays"
            (su_files.md: 2). PI60, TD115 and FD10 take the place of the
            lock, the marker file, the state ABOUT_TO_START and the instance status CLEAN of the design basis
            (su_pytest_integration.md: 2; su_prototype_changes.md: 2;
            [pytest_integration.md](../pytest_integration.md) sections 3.4-3.6;
            [prototype_changes.md](../prototype_changes.md) section 2.8).
      3. Candidate owning file: [files_new.md](../files_new.md) (candidate; the user decides).
      4. Used by: Steps 74, 76. Q74.2 and Q76.2 (Step 73) build on this entity.
      5. User decisions: none.
   10. **E62.10: the fixture that raises the error of PM10.1, and B after a failed launcher of A.**
       1. Undefined:
          1. which fixture raises the error after a nonzero exit of a launcher. The design basis raises in the
             configuration fixture ([pytest_integration.md](../pytest_integration.md) section 3.6;
             [prototype_changes.md](../prototype_changes.md) section 2.1.3). pytest then does not run the case
             fixture, so the warnings that "the case fixture must issue" "whatever the pytest outcome is" (PM80,
             PM85, PM90, PM95) do not come. The other form: the configuration fixture keeps the reason in its result
             (E62.3), and the case fixture raises after the warnings;
          2. if the configuration fixture runs the launcher of B after a nonzero exit of the launcher of A when the
             rank logs of A have a DUMPED record. TD115 states only the DUMPED condition;
          3. confirmation that the cases of a second start (TD70) get no warning of PM80, PM85, PM90 and PM95, because the
             configuration fixture stops the configuration;
          4. confirmation that PM10.1 applies only in the session that ran the launcher. A rerun runs no
             launcher (PI10.2), and no source defines a record of the failure of a launcher.
       2. Fixed by the sources:
          1. A nonzero exit of a launcher gives every case of the configuration a pytest error, and the message has
             the reason that the launcher prints to stderr (TD140, PM10.1;
             su_pytest_integration.md: 10; [su_processes.md](../../su_processes.md): 22).
          2. A check of the configuration fixture stops a configuration that starts a second time in one session
             (TD70; test_definition_7.md: 7.4.5).
       3. Candidate owning file: [pytest_integration.md](../pytest_integration.md) (candidate; the user decides).
       4. Used by: Steps 67, 68, 76, 77, 79. E65.1 (Step 65) names this entity for the fixture that raises the error of
          PM10.1 and does not ask it again. Q74.2 and Q76.2 (Step 73) build on this entity.
       5. User decisions: none.
4. **Single-step questions.**
   1. Step 63:
      1. **Q63.1.** Do `harness.Deadlines` and `harness.Reference` check their fields when the user makes the object,
         or only in the decorator? Evidence: test_definition_1.md: 1.9.1 says that the
         decorator checks the rules "when it gets the class, so that each message can name the class", in a fixed
         order, and [test_definition_4.md](../test_definition_4.md): 4 and [test_definition_6.md](../test_definition_6.md): 6.4 say only "checks during collection". A check in `__post_init__()` raises in the
         body of the test module, before the decorator runs: its message cannot name the class, and it comes before
         the check of test_definition_1.md: 1.9.1.1. No source permits or forbids such a check. `harness.Tolerance` is a
         `typing.NamedTuple` ([test_definition_5_1.md](../test_definition_5_1.md): 5.1.3), which accepts every value when it is made, so its check can run only
         in the decorator.
      2. **Q63.2.** Does the answer to Q08.2 (Step 01) also apply to the fields `abs` and `rel` of
         `harness.Tolerance`? Q08.2 asks the rule one time, for `num_gpus`: is a `bool` in a place that requires a
         number a `TypeError` or a `ValueError` (test_definition_1.md: 1.9.3 and [test_definition_3_1.md](../test_definition_3_1.md): 3.1.4.5). Evidence for this question: test_definition_5_1.md: 5.1.4 says "a finite `int` or `float` that is not negative
         and not a `bool`", and no source gives the tolerances a rule of their own. If the answer for the tolerances
         differs from the answer to Q08.2, the specification must state the two rules. A change of the code of Step
         08 is a change of an earlier decision, which the user decides (plan.md: 3.4.2).
         Answered in Step 01 with Q08.2: the general rule of test_definition_1.md: 1.9.3.4 applies; [step_63.md](step_63.md): 5.2 holds the answer.
   2. Step 64:
      1. **Q64.1.** Which checks run at test_definition_1.md: 1.9.1.1 and which at
         test_definition_1.md: 1.9.1.4, where two sections state the same rule? Evidence: [test_definition_2_2.md](../test_definition_2_2.md): 2.2.4 says that `components` "is
         required and must not be empty", and test_definition_5_1.md: 5.1.7 lists "`components` is a non-empty mapping with `str`
         keys" under the checks of the tolerances. test_definition_2_2.md: 2.2 gives the types of `fidelity_check_override`,
         `deadlines` and `reference`, and test_definition_4.md: 4, test_definition_6.md: 6.4 and [test_definition_8.md](../test_definition_8.md): 8.4 give the checks of their contents. test_definition_2_2.md: 2.2.3
         says that `overrides` is a mapping or `None`, and test_definition_3_1.md: 3.1.3.1 states the same rule in the merge, which
         is at test_definition_1.md: 1.9.1.3 (the code of Step 08). The order of test_definition_1.md: 1.9.1 decides which error the user sees
         when a configuration call has two errors.
5. **Procedure.**
   1. The agent that runs this step checks each entity of item: 3 against the sources, shows the user the exact list of
      what is not defined, and stops.
   2. The user has the specification updated in a specification session. A step that uses an entity is blocked until
      the specification defines the entity ([plan_step_gate.md](../plan_step_gate.md): 3.3.5).
   3. When the specification defines an entity, the agent writes the file and the section of the definition into the
      table of item: 6. That location is authoritative for the later steps, also when plan.md: 1.3 lists the file as outdated (plan.md: 1.1.4).
   4. The agent asks the user each question of item: 4 and writes each answer into item 5 of the step that uses it.
   5. Each edit of a plan document or of a specification document goes through the modification gate of the user
      (plan.md: 3.2.8).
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

7. **Pass criteria.** Each row of the table of item: 6 has a location, and the specification text at that location
   answers every question of the entity. step_63.md: 5 and [step_64.md](step_64.md): 5 holds an answer for each question of
   item: 4. Step 63 needs only the answers to Q63.1 and Q63.2; it does not wait for the entities. Step 64 needs E62.1,
   E62.2 and the answer to Q64.1.
