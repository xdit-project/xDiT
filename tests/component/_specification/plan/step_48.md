# Step 48: Rank program of A on several ranks: failure paths

Plan rules: [plan.md](../plan.md). Stage overview: [stage_3_rank_hardening.md](stage_3_rank_hardening.md).

1. **Type and goal.** `test`. Test the failure paths of the rank program of A with the fake runner, `gloo` and 2
   ranks that torchrun starts directly: the instance-level UNSUPPORTED, the ends of a rank with the record
   `exception=`, the records of phase=after_run when the replay lists differ, and the lock step of phase=replay
   after a failure on one rank ([requirements_HL.md](../requirements_HL.md): HL140).
2. **Prerequisites.** Step 30 (the best-case test of A on several ranks, which starts torchrun with the code of E23.6.2.3). Step 28 (the answer to Q28.1). Step 29 (the answer to Q29.5). Step 37 (the reader of the rank logs). Step 43 (the support checks). Step 44 (the warnings of [requirements_FD.md](../requirements_FD.md): FD30.5). Step 47 (the faults). Step 01 (gate: E01.1, and E01.2 with E01.2.1.6). Step 17 (gate: E17.8). Step 42 (gate: E42.1.1.7, E42.2, E42.4). Step 46 (gate: E46.1, E46.2, E46.4, E46.5; Q48.1 and Q48.2 answered).
3. **Target files.**
   1. `<harness tests>/test_rank_a_failures.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: HL140, HL50, [requirements_IA.md](../requirements_IA.md): IA40, IA80, [requirements_RL.md](../requirements_RL.md): RL30-RL130, RL65, [requirements_TD.md](../requirements_TD.md): TD200, FD30.6,
      [requirements_HLS.md](../requirements_HLS.md): HLS17.
   2. Up-to-date specification: [instance_a_2_2.md](../instance_a_2_2.md): 2.2.6, [instance_a_2_7.md](../instance_a_2_7.md): 2.7, [instance_a_3_4.md](../instance_a_3_4.md): 3.4, [instance_a_4.md](../instance_a_4.md): 4.3, [instance_a_5_5.md](../instance_a_5_5.md): 5.5.5, [instance_a_5_6.md](../instance_a_5_6.md): 5.6, [instance_a_6.md](../instance_a_6.md): 6, [instance_a_6_3.md](../instance_a_6_3.md): 6.3, [instance_a_7_1.md](../instance_a_7_1.md): 7.1, [instance_a_7_3.md](../instance_a_7_3.md): 7.3, [instance_a_7_4.md](../instance_a_7_4.md): 7.4.4, [instance_a_10.md](../instance_a_10.md): 10; the definitions that the location tables name for E01.1 and E01.2
      (Step 01), E17.8 (Step 17), E42.1, E42.2 and E42.4 (Step 42), and E46.1, E46.2, E46.4 and E46.5 (Step 46).
   3. Handover notes: [su_harness_tests_new_file.md](../../su_harness_tests_new_file.md): 2-3, 12, 19, 21.4, 21.6, 22.5-22.6, 23, 24.1-24.2, 24.7-24.9, and su_harness_tests_new_file.md: 22.3 only for the test of item: 8.3.4.
   4. Repository guidance: none. The testing skill does not apply ([index.md](../index.md): 1.4).
   5. Design basis: none.
5. **Answers to single-step questions.**
   1. Q48.1: not answered (asked in Step 46).
   2. Q48.2: not answered (asked in Step 46).
6. **Scope and key invariants.**
   1. Each test starts torchrun with the command of Step 29 and the code of E23.6.2.3 (Step 29) that runs torchrun
      with a time limit, with `XDITTEST_RUNNER_FACTORY`
      set to the fake runner, 2 ranks and `gloo` (su_harness_tests_new_file.md: 16, 23-24). The master address, the master port and the environment of the ranks follow E17.8. The ranks
      import `harness` and the module of the fake runner as the location of E01.1 says, and the marker of the tests
      follows the location of E01.2.1.6. No test uses the launcher (Stage 4) or pytest fixtures of the
      harness (Stage 7).
   2. No launcher enforces a deadline in these tests. Thus each torchrun call has the time limit of the code of
      E23.6.2.3 (Step 29), which kills the processes of torchrun and the ranks when the limit ends ([step_30.md](step_30.md): 6.3). The
      tests of a hang and of a crash with their statuses are in Step 59.
   3. When one rank exits with a nonzero code, torchrun stops the other ranks
      (instance_a_2_7.md: 2.7.4). Thus a test of an end of a rank asserts the rank log of
      the rank that ends, and requires no record in the logs of the other ranks.
   4. A test asserts the records of the rank logs, which it reads with `read_records()` of Step 37 ([files_new_4.md](../files_new_4.md): 4.1), and the exit code of
      torchrun. It does not compute an expected value with the logic of the implementation. torchrun ends with 1 for each failed rank ([torchrun-rank-exit-code.md](../_facts/torchrun-rank-exit-code.md): fact 1), so a test
      through torchrun cannot check the exit code 1 of a rank (instance_a_2_7.md: 2.7.3). The tests of Step 28, which start a rank directly, check it.
   5. A scenario that a test of Steps 25-28 proves in one process is not a part of this step. This step proves
      what needs rank processes: the end of torchrun after a failed rank, the top level of `instance_rank.py`, the gather, and the barriers.
   6. The configurations of the tests have several cases, and a test of a fault asserts the records of each case
      on each rank (HL140). The rank with the fault follows the rule of E46.1.
   7. The tests run on CPU (HL140). What a test asserts about CUDA calls in a rank follows the location of E42.1.1.7.
   8. Not in this step: the statuses that the launcher appends (TD120; Step 59); the pytest outcomes (Steps 68, 78,
      79); the tests of B (Step 49).
7. **Estimated production code lines.** 0 (test code only; about 400 lines).
8. **Required tests.**
   1. **End of a rank with `exception=`** (su_harness_tests_new_file.md: 12;
      instance_a_2_7.md: 2.7.2-2.7.3). Step 28 holds the tests with one rank for
      `--help` in the flags, for `XDITTEST_RUNNER_FACTORY` set to `""`, for a rank log that exists before the rank
      starts, and for a run without a record `exception=` after `finished=true`. This step does not repeat them.
      It tests:
      1. an exception in each phase gives the record `exception=<type>: <message> traceback=<text>` and a nonzero
         exit code of torchrun. The phases that run no code of the runner use a fault that E46.1 permits. After an exception in
         phase=cleanup, the log of the rank has no record `finished=true` (RL130; instance_a_2_7.md: 2.7.3);
      2. a runner that does not initialize `torch.distributed`, or initializes it with other rank numbers or with
         another world size: the record `exception=` with `RuntimeError` and a message with the content of the answer to Q28.1 ([step_28.md](step_28.md): 5.1), and a nonzero exit code of torchrun
         (instance_a_4.md: 4.3).
   2. **Instance-level UNSUPPORTED on several ranks** (su_harness_tests_new_file.md: 12, 19; instance_a_3_4.md: 3.4). Step 43 holds the tests of
      the UNSUPPORTED end on one rank. This step runs on 2 ranks: an abbreviation of the flag of a forced setting;
      `profile: true`; a setting that only the built runner shows (the post-build stage, with a condition of E42.2
      and the fault of Step 47 that changes `config` in the constructor of the runner). For each: the record
      `status=UNSUPPORTED` with the reason of E42.4 in the log of at least one rank, the same reason in each such
      record, a nonzero exit code of torchrun, no record `exception=`, and no record `phase=loading`.
   3. **Capture in a rank process** (su_harness_tests_new_file.md: 22.5-22.6;
      instance_a_5_5.md: 5.5.5, instance_a_5_6.md: 5.6):
      1. an exception that the pipeline does not handle: the record `exception=`, a nonzero exit code of torchrun, and the call
         keeps CALL_EXCEPTION;
      2. an exception of the synchronization of RL65.2: the record `exception=` and a nonzero exit code of torchrun;
      3. an exception of the synchronization of RL65.3: the same, no ABOUT_TO_START of the call, and the
         `traceback=` of the record `exception=` has the note `before the call <call_id> of the case <case_id>
         (RL65.3)`;
      4. only if the location of E46.2.1.5 asks for a test of RL65.1 in a rank process: an exception of the
         synchronization of RL65.1 after a return of a component gives CALL_EXCEPTION to the call, and the caller
         of the component gets the exception (su_harness_tests_new_file.md: 22.3). Otherwise only the tests of Steps 25 and 27, which start no rank,
         test RL65.1.
   4. **phase=after_run** (su_harness_tests_new_file.md: 23;
      [instance_a_6_1.md](../instance_a_6_1.md): 6.1, instance_a_6_3.md: 6.3):
      1. replay lists that differ between the ranks, because one rank does not make a call: each rank writes the
         CASE_CALLS_MISMATCH records of its own calls, with `reason=` only on the mark of its current call, and
         the reason names the current call of each rank;
      2. the NOT_REACHED records of a rank come before its CASE_CALLS_MISMATCH records;
      3. a call with CASE_CALLS_MISMATCH gets no PRE_FIDELITY, and the other calls get their fidelity checks on all
         ranks;
      4. the two barriers of instance_a_6.md: 6, if the answer to Q48.2 puts them into
         this step.
   5. **phase=replay** (su_harness_tests_new_file.md: 24.1-24.2, 24.8-24.9;
      instance_a_7_1.md: 7.1, instance_a_7_3.md: 7.3):
      1. a component without a collective whose replay gives another result on one rank: FIDELITY_FAILED on that
         rank, FIDELITY_PASSED on the other rank, and both ranks continue with the next call and write
         `finished=true`;
      2. a component that raises in the replay on one rank: FIDELITY_EXCEPTION with `reason=` and `traceback=` on
         that rank, and the lock step as in item: 8.5.1;
      3. a failure of the read on one rank (a fault that E46.1 permits): FIDELITY_READ_FAILED on that rank, no call
         of the component for this replay on that rank, and the lock step as in item: 8.5.1;
      4. an exception of the synchronization of step 3 and of step 5 (RL65.4): the record `exception=` with the
         note of instance_a_7_3.md: 7.3.4 in `traceback=`, and a nonzero exit code of torchrun;
      5. no rank log of A has PRE_REPLAY or CALL_A_NOT_APPROPRIATE.
   6. **`TORCH_FORCE_WEIGHTS_ONLY_LOAD=1`** in the environment of the ranks, which the test starts with torchrun and without the launcher, with the
      inputs file of Q48.1: the `reason=` of FIDELITY_READ_FAILED names the variable and the error of
      `torch.load()` (su_harness_tests_new_file.md: 24.7;
      instance_a_7_4.md: 7.4.4).
   7. **Warnings in the records** (FD30.6; su_harness_tests_new_file.md: 21.6):
      a call whose inputs have views of one storage with two dtypes and two storages that overlap has both warnings in
      its DUMPED record, and the next record of the call has no warning of the save.
   8. **An input that FD30.3 does not permit** (su_harness_tests_new_file.md: 21.4): a call with an `nn.Module` argument gets the call-level UNSUPPORTED on each rank, the pipeline run
      continues, and the other cases get their statuses.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_rank_a_failures.py`, with the packaging of Step 01 and the
      selection of E46.5.
   2. Checklist:
      1. each test item of the table of E46.2 that names this step has a test;
      2. each test starts torchrun directly, on CPU, with `gloo`;
      3. no test repeats a test of Steps 25-28 that needs no rank process;
      4. no test requires a record of a rank that torchrun stopped;
      5. each torchrun call has a time limit, and no process stays alive after the tests;
      6. the tests assert all cases of the configuration on all ranks.
