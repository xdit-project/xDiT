# Step 49: Rank tests that are specific to B

Plan rules: [plan.md](../plan.md). Stage overview: [stage_3_rank_hardening.md](stage_3_rank_hardening.md).

1. **Type and goal.** `test`. Test the behavior that only B has in the rank program, with the fake runner, `gloo`
   and 2 ranks that torchrun starts directly, after a run of A in the same configuration directory: the checks of [requirements_IB.md](../requirements_IB.md): IB80, the expected settings of layer 3, the dtype audit, CALL_A_NOT_FOUND, CALL_A_NOT_APPROPRIATE, the replays
   of the inputs of A with their failures, and the deletions of [requirements_RL.md](../requirements_RL.md): RL120 ([requirements_HL.md](../requirements_HL.md): HL140).
2. **Prerequisites.** Step 40 (the best-case test of A then B, and `rank_input_b()` and `run_instance()`). Step 33 (the layer-3 settings of
   B). Step 43 (IB80). Step 45 (the audit). Step 47 (the faults). Step 01 (gate: E01.1, and E01.2 with E01.2.1.6).
   Step 17 (gate: E17.8). Step 32 (gate: E32.1, E32.2, E32.3, E32.6, E32.7). Step 36 (gate: E36.6). Step 42 (gate: E42.1.1.7,
   E42.4, E42.5, E42.6). Step 46 (gate: E46.1, E46.2, E46.4, E46.5; Q49.1 answered).
3. **Target files.**
   1. `<harness tests>/test_rank_b.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: HL140, IB10, IB30, IB35, IB50, IB80, RL80, RL90, RL100, RL120,
      [requirements_HLS.md](../requirements_HLS.md): HLS17.10-HLS17.15, HLS17.26-HLS17.27.
   2. Up-to-date specification: [instance_a_2_4.md](../instance_a_2_4.md): 2.4, [instance_a_3_4.md](../instance_a_3_4.md): 3.4, [instance_a_6_1.md](../instance_a_6_1.md): 6.1, [instance_a_6_3.md](../instance_a_6_3.md): 6.3, [instance_a_6_4.md](../instance_a_6_4.md): 6.4, [instance_a_7_1.md](../instance_a_7_1.md): 7.1, [instance_a_7_2.md](../instance_a_7_2.md): 7.2, [instance_a_7_3.md](../instance_a_7_3.md): 7.3, [instance_a_9.md](../instance_a_9.md): 9, [instance_a_10.md](../instance_a_10.md): 10; [test_definition_3_2.md](../test_definition_3_2.md): 3.2 and [test_definition_4.md](../test_definition_4.md): 4; the definitions that the location
      tables of Steps 32, 36, 42 and 46 name for the entities of item: 2, and the locations of E01.1 and E01.2 (Step
      01) and of E17.8 (Step 17).
   3. Handover notes: [su_instance_b.md](../../su_instance_b.md): 2, 12-13, 16-17;
      [su_harness_tests_new_file.md](../../su_harness_tests_new_file.md): 2, 12, 14, 19, 23, 24.1-24.2, 24.4.
   4. Repository guidance: none. The testing skill does not apply ([index.md](../index.md): 1.4).
   5. Design basis: none.
5. **Answers to single-step questions.**
   1. Q49.1: not answered (asked in Step 46).
6. **Scope and key invariants.**
   1. Each test runs A and then B with `rank_input_b()` and `run_instance()` of Step 40 ([harness_tests.md](../harness_tests.md): 7.1.4-7.1.5), in one configuration directory, with 2 ranks and
      `gloo`. The rules of [step_48.md](step_48.md): 6.2-6.7 apply, and the ranks get the master address, the master port and
      the environment of E17.8. The import of `harness` and of the module of the fake runner in the ranks follows
      the location of E01.1, and the marker of the tests follows the location of E01.2.1.6.
   2. B gets the same cases as A (IB10.6), and its rank input has the field `reference`
      ([instance_a_2_2.md](../instance_a_2_2.md): 2.2.3). The test makes the rank input of B as the definitions of
      E32.1, E32.3 and E32.6 say.
   3. A test that needs a fault in one instance only uses the instance address of E46.1.
   4. Not in this step: the case statuses that the launcher appends after a crash of B, for example FAILED_TO_START for
      a call without CALL_A_NOT_APPROPRIATE (su_harness_tests_new_file.md: 14;
      Step 59); the deletion of the files that stay after B ends ([requirements_TD.md](../requirements_TD.md): TD150; Step 57); the pytest outcomes (Steps 68, 78,
      79).
7. **Estimated production code lines.** 0 (test code only; about 350 lines).
8. **Required tests.**
   1. **IB80** (instance_a_2_4.md: 2.4.1, instance_a_3_4.md: 3.4; E42.5), with the backends of Q49.1:
      1. a self-attention backend of B that declares a fallback: B ends in the pre-build stage with the
         instance-level UNSUPPORTED, a nonzero exit code of torchrun and no record `exception=`, after A ran;
      2. a backend that xDiT reports as unavailable in B (E42.5), for example because it needs a blocked vendor package: the same;
      3. a backend with a reason of IB80 that only the constructor of the runner sets: UNSUPPORTED in the
         post-build stage;
      4. a configuration of B without a backend that E42.5 rejects: no UNSUPPORTED.
   2. **Expected settings of B** (su_harness_tests_new_file.md: 19;
      test_definition_3_2.md: 3.2.4): with the settings of layer 3 (Step 33),
      `gemm_quantization` `none` and a removed `cross_attention_backend` give no UNSUPPORTED; an `args` key
      `cross-attention-backend` with another backend than the cross-attention backend of B gives the instance-level UNSUPPORTED.
   3. **Dtype audit** (su_harness_tests_new_file.md: 12; su_instance_b.md: 17):
      in a full run of B, the output of the ranks has the warning of E42.6 for the operation of the fake component that
      E46.4 defines, and no warning for an operation of the harness: the saves, the reads, the casts, the comparisons,
      `all_gather_object()` and the barriers. In the run of A, the output has no warning of the audit. The rank logs of B have no record `audit_issues=` and no reason with the text `dtype audit:` (IB35), so the code of the audit raised no exception.
   4. **CALL_A_NOT_FOUND** (HLS17.26; instance_a_6_1.md: 6.1.7, instance_a_6_4.md: 6.4.2.2): for a call that
      rank r of A dumped and that has no record in the log of rank r of B, when the case has no case-level status in that log, rank r of B writes the record after all other records of
      phase=after_run (su_harness_tests_new_file.md: 23). The record also comes
      for a call that has CASE_CALLS_MISMATCH in A (su_instance_b.md: 12.4).
   5. **CALL_A_NOT_APPROPRIATE** (HLS17.27; instance_a_7_1.md: 7.1.1.1;
      su_harness_tests_new_file.md: 14): for a call of the final replay list of
      B that one rank of A did not dump, and for a call that has CASE_CALLS_MISMATCH on a rank of A: each rank of B
      writes the record directly after the record that ends the fidelity check of the call; `reason=` names the ranks of
      A without DUMPED and the ranks of A with CASE_CALLS_MISMATCH; the call has no PRE_REPLAY.
   6. **Order of the records and deletions** (su_harness_tests_new_file.md: 24.4; instance_a_7_1.md: 7.1, instance_a_7_3.md: 7.3.3, instance_a_9.md: 9.3; RL120): in each rank log of B, all records of
      the fidelity checks come before the first PRE_REPLAY. After B ends, the files of the `files=` field of each DUMPED
      record of B whose call settled do not exist: after REPLAYED, after CALL_A_NOT_APPROPRIATE, after
      CASE_CALLS_MISMATCH and after a failure status of the replay of the inputs of A. The file of the `file=` field of
      each REPLAYED record exists. The data files of A exist.
   7. **Failures of the replay of the inputs of A on one rank** (su_harness_tests_new_file.md: 24.1-24.2; instance_a_7_3.md: 7.3):
      1. the inputs file of one rank of A is missing when B starts (the test deletes it between A and B):
         REPLAY_READ_FAILED with `reason=` and `traceback=` on that rank, REPLAYED on the other rank, and both
         ranks continue with the next call;
      2. the outputs file of the replay exists before B starts: REPLAY_WRITE_FAILED on that rank, and the existing
         file is unchanged ([instance_a_5_3.md](../instance_a_5_3.md): 5.3.8, [instance_a_5_4.md](../instance_a_5_4.md): 5.4.2);
      3. a component without a collective that raises in the replay of the inputs of A on one rank:
         REPLAY_EXCEPTION on that rank, and the lock step as in item: 8.7.1;
      4. an exception of `cast_inputs_of_a()`: REPLAY_CAST_FAILED, if the definition of E46.1 permits a fault for
         it. Otherwise the test of Step 39 or of Step 27 is the only test of this status.
   8. **Read of the rank log of A** (instance_a_6_4.md: 6.4.1.2): the rank log of one rank
      of A is missing when B starts: that rank of B ends in phase=after_run with the record `exception=`, and torchrun ends with a
      nonzero exit code.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_rank_b.py`, with the packaging of Step 01 and the selection
      of E46.5.
   2. Checklist:
      1. each test item of the table of E46.2 that names this step has a test;
      2. each test runs A before B in one configuration directory, on CPU, with `gloo`;
      3. no IB80 test depends on the installed vendor packages or on a GPU;
      4. the audit test shows a warning for the component and none for the harness;
      5. the rules of the checklist of step_48.md: 9.2.3-9.2.6 hold.
