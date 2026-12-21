# Step 56: Deadline monitor (TD100, RL70)

Plan rules: [plan.md](../plan.md). Stage overview: [stage_4_launcher.md](stage_4_launcher.md).

1. **Type and goal.** `code`. Implement the decision that tells, from the records of the N rank logs and the
   current time, if a rank missed a deadline of TD100 ([requirements_TD.md](../requirements_TD.md)), and which one.
2. **Prerequisites.** Steps 02 (`rank_log_name()`), 36 (E36.1, E36.2, E36.3, E36.5), 37 (tail and record model),
   52 (E52.2, E52.8, E52.9, Q56.1, Q56.2).
3. **Target files.**
   1. `xDiT/tests/component/harness/deadline_monitor.py` (suggested).
   2. `<harness tests>/test_deadline_monitor.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: TD100, TD110, TD120.2.1, RL10 ([requirements_RL.md](../requirements_RL.md)), RL20, RL70, RL125, RL130,
      HLS16 ([requirements_HLS.md](../requirements_HLS.md)), HL120 ([requirements_HL.md](../requirements_HL.md)).
   2. Up-to-date specification: [test_definition_6.md](../test_definition_6.md): 6;
      [instance_a_2_1.md](../instance_a_2_1.md): 2.1.2, [instance_a_2_5.md](../instance_a_2_5.md): 2.5.2, 2.5.4, [instance_a_5_6.md](../instance_a_5_6.md): 5.6.5, [instance_a_5_7.md](../instance_a_5_7.md): 5.7, [instance_a_6.md](../instance_a_6.md): 6, [instance_a_7.md](../instance_a_7.md): 7 (paragraph "Deadlines"), 8.1, 8.5.
   3. Handover notes: [spec_update.md](../../spec_update.md) (`processes.md`: 3, 14, 15, 20, 23, 25).
   4. The locations of E52.2, E52.8 and E52.9 in the table of Step 52, and of E36.1, E36.2, E36.3 and E36.5 in the
      table of Step 36.
   5. Design basis: [processes.md](../processes.md) section 4.1.
5. **Answers to single-step questions.**
   1. Q56.1: not answered (asked in Step 52).
   2. Q56.2: not answered (asked in Step 52).
6. **Scope and key invariants.**
   1. **One reader.** The monitor gets the records of each rank log from the tail of Step 37 and the state of a rank
      log from the record model of Step 37: the last `phase=` record with its timestamp, the latest
      `duration_excluded`, the open calls (HLS16.1) with the timestamp of the record that opened each, the timestamp
      of the last record, and `finished=true`. The step has no parser, no list of statuses and no list of classes of
      its own (plan.md: 2.5; [index.md](../index.md): 2.1.6). The tail gives only lines
      that end with `\n` ([spec_update.md](../../spec_update.md) `processes.md`: 15).
   2. **Ranks.** The monitor checks the ranks 0 to N-1, with N from the launcher. It does not infer the ranks from
      the files that exist (HL120).
   3. **Deadlines of a rank.** instance_a_2_1.md: 2.1.2 gives the deadline of each phase:
      1. before the first `phase=` record, and in phase=initialization: `since_last_record` (TD100.4);
      2. phase=loading: `loading`; phase=after_run: `after_run`; phase=cleanup: `cleanup` (TD100.1, TD100.2);
      3. phase=run: `run`, and `call` for each open call;
      4. phase=replay: `call` for each open call, and `since_last_record` while the rank has no open call. The
         phase has no phase deadline (instance_a_7.md: 7, paragraph "Deadlines");
      5. after `finished=true`: `since_last_record` only (TD100; [spec_update.md](../../spec_update.md)
         `processes.md`: 14.4). Q56.2 can limit this rule.
   4. **Phase deadline.** It runs from the timestamp of the `phase=` record to the next `phase=` record or to
      `finished=true` (TD100). In phase=run, the duration is the current time minus the timestamp of the record
      `phase=run` minus the latest `duration_excluded` (RL70).
   5. **Call deadline.** It runs from the timestamp of ABOUT_TO_START, PRE_FIDELITY or PRE_REPLAY while the call is
      open (TD100.3, HLS16.1). Several calls of a rank can be open, because listed components can be nested
      (TD120.2.2); each has its own deadline. The monitor does not subtract `duration_excluded` from it (TD100.3:
      the deadline includes file operations; [spec_update.md](../../spec_update.md) `processes.md`: 23).
   6. **`since_last_record`.** It runs from the timestamp of the last record of the rank log. Before the rank
      creates its log, the instance start moment is that timestamp (TD100.4; Q56.1). It applies to the barrier at
      the end of phase=replay, because that barrier comes before the record `phase=cleanup`
      ([instance_a_8.md](../instance_a_8.md): 8.1; [spec_update.md](../../spec_update.md) `processes.md`: 14.5),
      and to the steps of phase=replay outside an open call ([spec_update.md](../../spec_update.md) `processes.md`:
      25).
   7. **Barriers under a phase deadline.** A rank that waits in the barrier before `phase=after_run` is in
      phase=run, and a rank that waits in the barrier before `phase=replay` is in phase=after_run (RL80;
      instance_a_6.md: 6). The monitor needs no rule for them: the rules of item: 6.3-6.4 give this result.
   8. **Result.** The monitor returns no miss, or a miss that names the missed deadline of TD100 (TD120.2.1). The
      location of E52.9 gives the other content of the result and the rule for several misses in one read.
   9. **Time.** Record timestamps have a resolution of 1 second (instance_a_2_5.md: 2.5.2.1), so a computed duration can be up to 1 second above the real one. The tests use deadlines that this
      does not affect.
   10. **NCCL.** The monitor has no rule for the 10-minute timeout of the NCCL process group, unless the location of
       E52.8 gives one. Such an end is a crash, not a missed deadline ([instance_a_6_5.md](../instance_a_6_5.md): 6.5.3).
   11. Implementation need: the monitor gets the current time as an argument or from a function that the caller
       gives. Rationale: the tests of the deadlines then run without a wait.
   12. The monitor gets the six deadline values of the instance as E52.2 defines them. It does not import
       `harness.Deadlines` (Step 63).
   13. Not in this step: the loop, the polling interval and the stop of the instance (Step 58); the HANGED records
       (Step 57).
7. **Estimated production code lines.** About 110.
8. **Required tests.**
   1. Each phase deadline: `loading`, `run`, `after_run` and `cleanup`, each with a time just below and just above
      the limit.
   2. `run` with `duration_excluded`: a time above the limit that is below it after the subtraction gives no miss;
      the latest value counts.
   3. `call` in phase=run and in phase=replay (PRE_FIDELITY and PRE_REPLAY); two nested open calls where only the
      outer one or only the inner one is above the limit; a call above the limit of `call` in phase=run while `run`
      is below its limit; `duration_excluded` does not change the call deadline.
   4. `since_last_record`: before the rank log exists, with a rank log without a complete record (answer of Q56.1),
      before the first `phase=` record, in phase=initialization, between two calls of phase=replay, in the barrier
      at the end of phase=replay, and after `finished=true` (answer of Q56.2).
   5. No phase deadline in phase=replay; a phase deadline that ends at `finished=true`.
   6. A last line without `\n` is not a record until the rank completes it.
   7. One rank above a limit while the other ranks are below their limits; the result names the deadline.
   8. The other content of the result, and the result of several missed deadlines in one read, as the location of
      E52.9 defines them.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_deadline_monitor.py`, from the directory and with the import
      mechanism of E01.1.
   2. Checklist: the answers of Q56.1 and Q56.2 are in item: 5 and in the code; the module has no JSON parse and no
      status table; each rule of item: 6.3 has a test; the tests use no sleep.
