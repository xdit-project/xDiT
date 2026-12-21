# Step 77: Case fixture and `test_c` wiring

Plan rules: [plan.md](../plan.md). Stage overview: [stage_7_pytest_integration.md](stage_7_pytest_integration.md).

1. **Type and goal.** `code`. Implement the runtime code of the function-scoped fixture `xdittest_case` and of
   `test_c`, and connect them, with the configuration fixture of Step 76, to the members that the decorator of Step 64
   adds to the class.
2. **Prerequisites.** Step 64, Step 66 (the aggregator), Step 67 (the outcome resolver with the messages and the
   warnings), Step 71 (the check runner), Step 72 (the pass caching), Step 74, Step 76. For the tests that use a
   fresh run: Step 22 (the fake runner), E17.8 (Step 17), and E01.2.1.6 and E46.5 (Step 46), as in Step 76. Step
   01 (gate, passed: E01.1, E01.2, E01.3), Step 62 (gate, passed: E62.1, E62.2, E62.3, E62.7, E62.8, E62.10) and Step 65
   (gate, passed: E65.1, E65.7, E65.8, E65.10). Step 73 has no question for this step.
3. **Target files.**
   1. `xDiT/tests/component/harness/fixtures.py` (suggested).
   2. `xDiT/tests/component/harness/config_decorator.py` (mandated: [test_definition.md](../test_definition.md)
      section 1.3.6): the wiring of the members.
   3. `<harness tests>/test_case_fixture_wiring.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: HLS40 ([requirements_HLS.md](../requirements_HLS.md)), TD10 ([requirements_TD.md](../requirements_TD.md)), TD40, TD140, IA50 ([requirements_IA.md](../requirements_IA.md)), PI30 ([requirements_PI.md](../requirements_PI.md)), PI50, PI60.3, PM10 ([requirements_PM.md](../requirements_PM.md)),
      PM20, PM30, PM70, PM80, PM85, PM90.
   2. Up-to-date specification: [index.md](../index.md) sections 3.6.3, 3.6.4, 4.6 and 4.7;
      [test_definition.md](../test_definition.md) sections 1.5, 1.8 and 8.5; [instance_a.md](../instance_a.md)
      section 9.
   3. Handover notes: [spec_update.md](../../spec_update.md) (`pytest_integration.md`: 1, 9, 10, 11 and 12;
      `statuses.md`: 2 and 10; `checks.md`: 3).
   4. Design basis: [pytest_integration.md](../pytest_integration.md) sections 4 and 5;
      [prototype_changes.md](../prototype_changes.md) section 2.7. These parts do not apply:
      1. the outcomes of the outdated `statuses.md`, to which [pytest_integration.md](../pytest_integration.md)
         sections 4.2 and 4.3 refer: PM10, PM20 and PM30 apply
         ([spec_update.md](../../spec_update.md) `statuses.md`: 2);
      2. `record_property` ([pytest_integration.md](../pytest_integration.md) section 5.3): the decision is open
         ([spec_update.md](../../spec_update.md) `checks.md`: 7), and E65.10 holds it.
5. **Answers to single-step questions.** None.
6. **Scope and key invariants.**
   1. `xdittest_case` has function scope and runs before the test function of each selected case (TD40;
      [test_definition.md](../test_definition.md) section 1.5.3; [index.md](../index.md) section 3.6.3). It gets the
      result object of the configuration fixture (E62.3) and the case identifier (E62.1).
   2. The fixture has no outcome rule of its own. It uses the aggregator of Step 66 and the outcome resolver of Step
      67 for the statuses, the messages (PM70; E65.1) and the texts of the warnings, through the interfaces of
      E65.7. The resolver raises nothing and issues nothing; this step turns its result into the pytest error, the
      skip and the pytest warnings.
   3. **Warnings.** Whatever the outcome of the case is, also in a rerun, the fixture issues:
      1. one warning for each call and instance where the call has FIDELITY_FAILED on at least one rank of the
         instance and the fidelity check override flag of the instance is set, with the message of PM80 word for
         word (PM80, IA50; [test_definition.md](../test_definition.md) section 8.5);
      2. one warning for each instance of the configuration whose rank logs have the instance-level status CRASHED or
         HANGED (PM85; [spec_update.md](../../spec_update.md) `pytest_integration.md`: 9);
      3. one warning for each call, instance and warning text in the `warnings=` fields of the records of the call
         (PM90; [spec_update.md](../../spec_update.md) `pytest_integration.md`: 12).

      E62.8 gives the channel. The fixture issues the warnings before it skips the case or raises an exception.
      Reason: a skip and an exception end the fixture, and the warnings do not depend on the outcome.
   4. **Order of the rules** (PM10). The first rule that applies gives the outcome:
      1. a launcher exited with a nonzero code: error, with the reason of the launcher in the message (TD140;
         [spec_update.md](../../spec_update.md) `pytest_integration.md`: 10). E62.10 says which fixture raises it;
      2. PM30: in a rerun, when all ranks of the case have the record `case=<case_id> pass=true`, the fixture skips
         the case with the message "Passed in previous run" (PI30, PM30.2). PM30.1 does not occur in version 1;
      3. PM20: when no pair of ranks has DUMPED in A and REPLAYED in B for the case, the fixture raises an
         exception, which pytest shows as "error". The message lists every rank with its status and the other data
         of PM70 (HLS40). An instance-level problem thus shows as an error of each case (PM20), and an UNSUPPORTED
         case gets the outcome error, not skipped ([spec_update.md](../../spec_update.md) `statuses.md`: 2);
      4. otherwise the test function runs (PM40, PM50). This also applies when only some ranks have the pass record
         (PM30.2) or only some pairs of ranks have the data (PM20): the test function then fails.
   5. `test_c` calls the check runner of Step 71 with the data of the case, the run mode and the metrics root
      (E65.7). It has no check of its own ([index.md](../index.md) section 4.7). Its argument list is the one of
      E62.1. This step connects the pass caching of Step 72 at the place that E65.8 defines, with the value of
      `--xdit_no_cache_passed` (PI30).
   6. **Wiring.** The members that the decorator adds call this runtime code. The decorator module still imports no
      torch and no xfuser at module level: the bodies of the members import the runtime modules. The modules of the
      fixtures and of `test_c` can import pytest and torch at module level
      ([spec_update.md](../../spec_update.md) `pytest_integration.md`: 11;
      [test_definition.md](../test_definition.md) section 1.8).
   7. The node ID of a case is `<module path>::<class name>::test_c[<test case ID>]`
      ([test_definition.md](../test_definition.md) section 1.5; PI50).
   8. Not in this step: the rules of PM10-PM50 and the texts of the messages (Step 67); the metrics and the checks
      (Steps 69-71); the pass records and the deletion of the data files (Step 72); `record_property`, which follows
      E65.10.
7. **Estimated production code lines.** About 100.
8. **Required tests.** The tests can use prepared rank logs and data files in a rerun session, which runs no
   launcher (PI10.2), or a fresh run with the fake runner of Step 22.
   1. One test for each rule of item 6.4: the error after a nonzero exit of a launcher with the reason in the
      message; the skip with the text "Passed in previous run" in a rerun; the error of PM20 with a message that
      names the ranks and their statuses; a case with data that reaches `test_c`. Where prepared rank logs make two
      rules apply, the earlier rule of PM10 gives the outcome.
   2. A case with the pass record on some ranks only is not skipped: the test function runs and the case fails
      (PM30.2, PI30).
   3. The warnings of PM80, PM85 and PM90 come for a case that ends as error, skipped, passed and failed, in a fresh
      run and in a rerun, with the channel of E62.8. For the error of PM10.1 and for a second start, the test
      expects what the location of E62.10 defines.
   4. A decorated class runs through the configuration fixture, the case fixture and `test_c` to the outcome passed:
      the metrics file of the case exists, and each rank log has the pass record, unless `--xdit_no_cache_passed` is
      set (PI30). Step 78 checks the records of the metrics file.
   5. The node IDs of the cases follow PI50.
   6. In a separate interpreter process, `python -m pytest --collect-only` on a test module with a decorated class
      loads no torch and no xfuser ([test_definition.md](../test_definition.md) section 1.8).
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_case_fixture_wiring.py`, with the working directory and the
      options that Step 01 records. Also run the tests of Step 64 again.
   2. Checklist:
      1. the warnings come before the skip and before each exception of the fixture;
      2. the fixture and `test_c` hold no copy of a rule of PM10-PM50 and no message text of their own;
      3. the collection stays free of torch and xfuser;
      4. the argument lists agree with the locations of E62.1 and E62.2.
