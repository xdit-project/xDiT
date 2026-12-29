# Requirements and use cases of the component test harness
See [requirements.md](requirements.md)

## Requirements

### pytest integration
See [requirements_PI.md](requirements_PI.md)

#### Mapping statuses to pytest outcomes

**PM10.** The configuration fixture, the case fixture ([requirements_TD.md](requirements_TD.md): TD40) and the test function implement different parts of the mapping from statuses to pytest outcomes. The rules apply in this order, and the first rule that applies gives the outcome of the case: (1) the launcher exited with a nonzero code (TD140): error; (2) PM30: skip; (3) PM20: error; (4) PM40: passed; (5) PM50: failed. [requirements_IA.md](requirements_IA.md): IA60 and [requirements_IB.md](requirements_IB.md): IB10.6 name conditions under which a case cannot pass. They do not change this order.

**PM20.** **Errors.** In pytest, only setup/teardown or fixture code could emit errors. We generally turn into an error any situation where a test case doesn't have dumped data to work with: the case fixture inspects all rank log files and if it finds that no single corresponding pair of ranks reached DUMPED_A and REPLAYED_B status for the case, it marks the case as "error". If some rank pairs reached DUMPED_A and REPLAYED_B, but others don't, the test function runs on the obtained data, but eventually necessary fails later.
The configuration-(instance-)level errors are reported as case-level error.

**PM30.** **Skips.** Skips in pytest can be generated from both fixtures and test functions.
1. In a fresh run mode, a whole configuration (all cases of the configuration) can be "skipped" only if the configuration is explicitly not supported on the current hardware (not the case for harness version 1).
2. In a rerun mode a test case is "skipped" by the case fixture when all ranks of the case have `case=<case_id> pass=true` record. If only some ranks have the record, but others don't, the test function runs on the available data, but eventually necessary fails later.

**PM40.** **Passed.** Only the test function of a case sets the "passed" outcome. A case that reaches its test function (PM10) is "passed" if and only if all conditions below hold. Otherwise PM50 applies.

   1. **Records.** In each rank log of A and B, the records of the case and of its calls form only sequences that [requirements_HLS.md](requirements_HLS.md): HLS17 permits.
   2. **No case-level status.** No rank log of A or B has a case-level status record of the case (HLS17.18-HLS17.19, HLS17.21-HLS17.22).
   3. **No partial pass record.** No rank log of A or B has a case=<case_id> pass=true record (requirements_PI.md: PI30). If all rank logs have it, PM30 skips the case, and the test function does not run.
   4. **Calls.** Each call of the case that has a record in at least one rank log of A or B has these statuses on every rank of A and on every rank of B:
      1. in A, the last status of the call is FIDELITY_PASSED, or FIDELITY_FAILED when the fidelity check override flag of A is set (IA50, IA60);
      2. in B, the call has FIDELITY_PASSED, or FIDELITY_FAILED when the fidelity check override flag that applies to B is set (IA50), and the last status of the call is REPLAYED.
   
   A call without records on a rank does not meet this condition. So a call that only A has, that only B has (IB10.6), or that only some ranks have, fails the case.
   5. **Outputs.** For each call and each rank, the outputs that A captured and the outputs of the replay in B have exactly the configured names ([requirements_TM.md](requirements_TM.md): TM20) and the same structure, and contain no NaN and no Inf (TM35).
   6. **Values.** For each call, each rank and each output, the comparison of A with the corresponding rank of B passes the checks of TM10: each `int`, `bool`, `str` or `None` value is equal to its counterpart, and each other output meets its tolerances.

**PM50.** **Failed.** Every other status combination for a test case, whenever possible still runs tolerances checks, but even if the checks passes, necessary leads to a "failed" test outcome. Failure message MUST list all independent reasons that led to the failure.

**PM60.** A test reached test function (i.e. configuration and test fixture didn't generate errors or skips) independently checks captured outputs of each rank of A versus corresponding outputs of a replay with the inputs A that B rank did, against the same tolerance. The test runs as many checks as possible before it fails, like the `EXPECT_` macros of GoogleTest. It uses the installed `pytest-check` package. After/during doing checks, before generating failure, it writes a record to the case metric file with per-output tolerances, per-output per-rank values of tested metrics and the test per-output per-rank test outcome.

**PM70.** The error or failure message lists every rank with its status and, if known, the call identifier, the reason and other applicable information these requirements require to present to a user.

**PM80.** Whatever the pytest outcome is, the case fixture must issue one warning for each call and instance where the call has `status=FIDELITY_FAILED` on at least one rank of the instance and the fidelity check override flag of the instance is set (IA50). Message is "WARNING: the fidelity check of the call <call_id> failed on ranks <ranks> of instance <A or B>. The fidelity check override flag of the instance is set, so this failure does not fail the test. The cause can be valid nondeterminism or an incomplete isolation of the component. You are responsible to know which one it is."

**PM85.** Whatever the pytest outcome is, the case fixture must issue one warning for each instance of the configuration whose rank logs have the instance-level status CRASHED or HANGED (TD120.2). The message names the instance, the status, its reason, and the last `phase=` record of each rank.

**PM90.** Whatever the pytest outcome is, the case fixture must issue one warning for each call, instance and warning text in the `warnings=` fields ([requirements_FD.md](requirements_FD.md): FD30.6) of the records of the call. The message names the call identifier, the instance, the ranks whose records have the text, and the text.

**PM95.** Whatever the pytest outcome is, the case fixture must issue one warning for each instance whose rank logs have the record of audit issues outside of the captured calls (IB35.5). The message names the instance, the ranks that have the record, and the text of each of these records.

