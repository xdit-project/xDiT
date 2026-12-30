# Handover for the specification update

See [spec_update.md](spec_update.md)

## statuses.md

Coverage: [requirements_HLS.md](_specification/requirements_HLS.md): HLS10-HLS40, [requirements_PM.md](_specification/requirements_PM.md): PM10-PM50, PM70, PM80, PM85, PM90, PM95, [requirements_IA.md](_specification/requirements_IA.md): IA60, [requirements_HL.md](_specification/requirements_HL.md): HL50, HL60, [requirements_UC.md](_specification/requirements_UC.md): UC2.

1. [statuses.md](_specification/statuses.md): 1: replace the statuses with those of HLS15-HLS17. The name is HANGED, not HUNG. ERROR,
   NON_DETERMINISTIC, REPLAY_MISMATCH, NOT_REACHED_IN_B, DATA_COMPLETE, PASSED, FAILED and CLEAN do not exist.
2. statuses.md: 4: the outcomes follow PM10-PM50. In version 1, an UNSUPPORTED case gets the outcome error through PM20
   (no pair of ranks with DUMPED_A and REPLAYED_B), not skipped (PM30.1). A skip comes only from `pass=true`
   records in a rerun (PM30.2).
3. statuses.md: 1: "Users do not see status identifiers" contradicts PM70 (the message lists every rank with its status)
   and HLS10.
4. statuses.md: 2 (reuse run): rerun ([requirements_PI.md](_specification/requirements_PI.md): PI10, PI60.2, PM30.2).
5. statuses.md: 3 (statuses of an instance): HLS15.3 (UNSUPPORTED, CRASHED, HANGED). B starts by [requirements_TD.md](_specification/requirements_TD.md): TD115, not by an
   instance status.
6. Add the warnings of PM80.
7. CASE_CALLS_MISMATCH is a call-level status, settled in A and in B (HLS15.1,
   HLS16, HLS17 row 20). CALL_A_NOT_FOUND is a call-level settled status of B (HLS17 row 26); the A in its name is not
   an instance suffix (HLS20). The case-level statuses are HLS17 rows 18, 19, 21 and 22 (PM40.2). HL50 also accepts a
   wrong attribution of a failure that comes from the comparison of the replay lists ([requirements_RL.md](_specification/requirements_RL.md): RL80).
8. CALL_A_NOT_APPROPRIATE is a call-level settled status of B (HLS16, HLS17 row 27; User's decision). The A in its
   name is not an instance suffix (HLS20). A rank writes it directly after the status of the fidelity check of a call
   in B's final replay list that is excluded from B's list of A's calls because on some rank of A the call has no
   DUMPED record or has a CASE_CALLS_MISMATCH record (HLS16.3). CALL_A_NOT_APPROPRIATE settles the call.
9. phase=cleanup (RL125) comes after phase=replay and after a barrier of all ranks. When phase=replay ends normally, no
   call is pending, and the barrier makes sure that each rank logged its last status of phase=replay. Thus a crash or a
   hang in phase=cleanup adds the instance-level CRASHED or HANGED (TD120.2; [instance_a_8.md](_specification/instance_a_8.md): 8.4), and adds a
   call-level status only to an open call from a caught non-`Exception` `BaseException` (instance_a_8.md: 8.4.2).
   The instance-level status gives no outcome by itself, and PM85 gives a warning.
10. Add the warnings of PM85: one warning for each instance of the configuration whose rank logs have the
    instance-level CRASHED or HANGED, whatever the pytest outcome is, also in a rerun. The message names the instance,
    the status, its reason, and the last `phase=` record of each rank.
11. Add the warnings of PM90. The rank writes the warnings of a call ([requirements_FD.md](_specification/requirements_FD.md): FD30.4, FD30.5) into the field `warnings=` of the
    next status record of the call (FD30.6). A warning gives no status and no outcome. The warnings that a rank has not
    written when it ends early are lost, because the next record of the call is then a record of the launcher
    (TD120).
12. [instance_a_10.md](_specification/instance_a_10.md): 10 lists the statuses that a
    rank writes, with the sections that write them. The launcher writes HLS17 rows 16, 17, 21, 22, 24 and 25. Refer to
    that section in place of a second list of the statuses of the ranks.
13. Add the warnings of PM95: one warning for each instance whose rank logs have the record of audit issues outside of the
    captured calls, whatever the pytest outcome is, also in a rerun. The record gives no status and no outcome.
