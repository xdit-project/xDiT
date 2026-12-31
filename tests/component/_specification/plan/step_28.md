# Step 28: Rank entrypoint `harness/instance_rank.py`

Plan rules: [plan.md](../plan.md). Stage overview: [stage_1_instance_a.md](stage_1_instance_a.md).

1. **Type and goal.** `code`. Implement `harness/instance_rank.py`: `main(holder)` with the complete order of the phases, the
   barriers between the phases, the read of `XDITTEST_RUNNER_FACTORY`, and the top level of the exceptions and exit
   codes. The calls of the support checks are not in this step; Step 43 adds them at the two places that this step
   prepares.
2. **Prerequisites.** Steps 14 (`RankInput`), 15 (the writer, `end_rank()`, `end_with_exception()`), 16 (`device.py`),
   21 (`xdit_runner.py`), 22 (the fake runner, for the tests), 24, 25, 26, 27 and 23 (gate: E23.1, E23.3, E23.5, Q28.1).
   Gate entities of earlier gates: E01.1 and E01.2 (Step 01; the import of the fake runner module in a rank, and the
   marker of the tests that start `gloo` ranks), E13.1 (the keys of the records), E13.2 and E13.6 (Step 13), and
   E17.8 (Step 17).
3. **Target files.**
   1. `xDiT/tests/component/harness/instance_rank.py` (mandated: [instance_a_2_3.md](../instance_a_2_3.md): 2.3).
   2. `<harness tests>/test_instance_rank.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: [requirements_RL.md](../requirements_RL.md): RL10, RL20, RL30, RL40, RL50, RL80, RL90, RL125, RL130,
      [requirements_IA.md](../requirements_IA.md): IA80, [requirements_HL.md](../requirements_HL.md): HL20, HL80, HL120, HL140.
   2. Up-to-date specification: [instance_a_2_1.md](../instance_a_2_1.md): 2.1, [instance_a_2_2.md](../instance_a_2_2.md): 2.2, instance_a_2_3.md: 2.3, [instance_a_2_6.md](../instance_a_2_6.md): 2.6, [instance_a_2_7.md](../instance_a_2_7.md): 2.7, [instance_a_3_1.md](../instance_a_3_1.md): 3.1, [instance_a_3_2.md](../instance_a_3_2.md): 3.2, [instance_a_3_3.md](../instance_a_3_3.md): 3.3, [instance_a_3_4.md](../instance_a_3_4.md): 3.4.4, [instance_a_4.md](../instance_a_4.md): 4, [instance_a_6.md](../instance_a_6.md): 6, [instance_a_8.md](../instance_a_8.md): 8, [files_new_2.md](../files_new_2.md): 2; the locations
      of E23.1, E23.3 and E23.5 in the table of Step 23; the locations of E13.2 (the form of `started=true` and
      `finished=true`) and E13.6 (the exception types of `RankInput`) in the table of Step 13; the location of E17.8
      in the table of Step 17; the answers to Q15.1 ([step_15.md](step_15.md): 5) and to Q21.1 ([step_21.md](step_21.md): 5).
   3. Handover notes: [su_harness_tests_new_file.md](../../su_harness_tests_new_file.md): 11-12, 16-17.
   4. Design basis: none.
5. **Answers to single-step questions.**
   1. Q28.1: The implementing agent selects the texts, and the tests check only this content:
      1. an error of `RankInput.from_json()` gives the message of the exception (instance_a_2_2.md: 2.2.4). An error of the number of arguments or of the environment names the number or the variable, its value or its absence, and the rule. An error of the creation of the rank log names the configuration directory, the instance and the rank, and gives the message of the exception ([instance_a_2_5.md](../instance_a_2_5.md): 2.5.1);
      2. the warning of rank 0 names `XDITTEST_RUNNER_FACTORY` and its value, and says that the variable overrides the default runner factory (instance_a_2_2.md: 2.2.6.4);
      3. the `RuntimeError` for a missing or wrong default process group has the content of instance_a_4.md: 4.3.
6. **Scope and key invariants.**
   1. **Imports** (instance_a_2_3.md: 2.3.2-2.3.3). At module level, `instance_rank.py` imports no torch, no
      xfuser, and no module that imports them. It imports `xdit_runner.py`, `device.py`, `call_tracking.py`,
      `capture.py`, `data_files.py`, `after_run.py`, `replay.py`, `torch` and `torch.distributed` only inside
      functions, after `points.process_setup()`. No module imports `instance_rank.py`.
   2. **`main(holder)`** does these steps in this order and returns its exit code. `holder` is the `RankLogHolder` of instance_a_2_7.md: 2.7.1:
      1. It checks that `len(sys.argv) == 2`, reads the rank input with `RankInput.from_json(sys.argv[1])`, checks
         that `LOCAL_RANK` matches `0|[1-9][0-9]*` and `LOCAL_WORLD_SIZE` matches `[1-9][0-9]*`, and that `W >= 1`
         and `0 <= rank < W`. It reads the factory variable only as `os.environ.get("XDITTEST_RUNNER_FACTORY")`. On
         an error of these checks it prints the reason to stderr and returns 1, and it creates no rank log
         (instance_a_2_2.md: 2.2.4, 2.2.6.2, instance_a_2_6.md: 2.6.1.1). The location of E13.6 gives the exception types of
         `RankInput.from_json()` that `main()` handles in this way.
      2. It creates its rank log with the writer of Step 15, with the constructor of the answer to Q15.1, and directly after that sets `holder.writer`. On an
         error of the creation it prints the reason to stderr and returns 1, and it writes nothing into the file
         (instance_a_2_5.md: 2.5.1). Then it calls `write_started(W)` (instance_a_2_5.md: 2.5.2), with W equal to `int(LOCAL_WORLD_SIZE)`
         (instance_a_2_6.md: 2.6.1.2; RL30).
      3. If the variable is present in `os.environ`, also with the value `""`, it writes `runner_factory=<value>`,
         and the rank with `int(LOCAL_RANK) == 0` prints a warning to stderr (instance_a_2_2.md: 2.2.6, instance_a_2_6.md: 2.6.1.3).
      4. It makes the extension-point object, `ExtensionPoints(rank_input)` in A, at the place and with the handling
         of errors that the location of E23.3 gives. `InstanceB` comes with Step 34.
      5. phase=initialization: `start_phase("initialization")`; `points.process_setup()` as the first step; directly
         after it, the rank enters `torch.inference_mode()`, and the block stays until the rank ends; the setup of
         logging through `xdit_runner.py`, with the custom-factory path when the value of item: 6.2.1 is not `None`,
         through the function and the parameter of the answer to Q21.1; `load_factory(spec)` (instance_a_2_6.md: 2.6.1.4, instance_a_3_1.md: 3.1).
      6. It writes `flags=<the runner flags>` and then calls `parse_flags()` (instance_a_3_2.md: 3.2.1-3.2.2). A
         `SystemExit` of argparse leaves `main()` (instance_a_3_2.md: 3.2.3).
      7. The place of the pre-build support check (instance_a_3_2.md: 3.2.4). `main()` has here a list of reasons that is empty
         in this step. If the list is not empty, `main()` writes the instance-level record `status=UNSUPPORTED
         reason=<reasons>`, with the reasons joined by `; `, and returns 1 without a call of `build_runner()`
         (instance_a_3_4.md: 3.4.4).
      8. `build_runner(namespace, factory)` (instance_a_3_3.md: 3.3.1).
      9. The place of the post-build support check (instance_a_3_4.md: 3.4.2), with the same list, record and return code as
         item: 6.2.7.
      10. phase=loading: `start_phase("loading")`; `input_args = load_model(...)`; then the check that
          `torch.distributed.is_initialized()` is true, that `torch.distributed.get_rank()` is equal to
          `int(LOCAL_RANK)` and that `torch.distributed.get_world_size()` is equal to W, with a `RuntimeError`
          otherwise (with these four values for a mismatch); then `device.configure_mode()`; then
          `points.after_load(runner)` (instance_a_4.md: 4.2-4.4).
      11. phase=run: `start_phase("run")`; `run_phase()`; then `torch.distributed.barrier()` on the default process
          group, while the rank is still in phase=run ([instance_a_5.md](../instance_a_5.md): 5, instance_a_6.md: 6).
      12. phase=after_run: `start_phase("after_run")`; `after_run_phase()`; then `torch.distributed.barrier()`, while
          the rank is still in phase=after_run (instance_a_6.md: 6, [instance_a_6_1.md](../instance_a_6_1.md): 6.1.8).
      13. phase=replay: `start_phase("replay")`; `replay_phase(lists, capture, tracker, points, writer, instance,
          config_dir, rank)`; then `torch.distributed.barrier()`, while the rank is still in phase=replay ([instance_a_7.md](../instance_a_7.md): 7, instance_a_8.md: 8.1).
      14. phase=cleanup: `start_phase("cleanup")`; `runner.cleanup()`; the record `finished=true`; return 0
          (instance_a_8.md: 8.2-8.3).
   3. `main()` calls no extension point in the load of the model (instance_a_4.md: 4.2.2).
   4. The three barriers of item: 6.2.11-6.2.13 run outside `model_execution_context()` (instance_a_6.md: 6, instance_a_8.md: 8.1.3). For each of the three, this also follows from [instance_a_2_4.md](../instance_a_2_4.md): 2.4.1: the context is entered only
      around `runner.run(input_args)` and around `target(*args, **kwargs)`.
   5. **Top level** (instance_a_2_7.md: 2.7.1-2.7.2). The file runs `main(holder)` only inside `if __name__ ==
      "__main__":`. The block makes `holder = RankLogHolder()` and calls `end_rank(code, holder.writer)` with the return code of `main(holder)`. It catches each
      `BaseException` that leaves `main()`, also `SystemExit` and `KeyboardInterrupt`, and calls
      `end_with_exception(exc, holder.writer)`.
   6. **Exit codes** (instance_a_2_7.md: 2.7.3). The exit code is 0 only after `finished=true`. The returns of
      item: 6.2.1-6.2.2, 6.2.7, 6.2.9 write no record `exception=`.
   7. `main()` has no check of the instance besides the selection of the class of the extension-point object
      (instance_a_2_4.md: 2.4.1), and it has no check of N of its own (instance_a_3_3.md: 3.3.3).
   8. This step does not implement: the calls `pre_build_support_facts()`, `pre_build_unsupported_reasons()`,
      `points.pre_build_support_reasons()`, `support_facts()`, `unsupported_reasons()` and `points.support_reasons()`,
      and the parse of `expected_flags` (Step 43, which fills the lists of item: 6.2.7, 6.2.9 and tests the
      UNSUPPORTED record); `InstanceB` (Step 34); the tests with several ranks (Step 30) and with a runner that fails
      (Steps 47 and 48).
   9. State until Step 43. The lists of item: 6.2.7, 6.2.9 are always empty. Thus a rank writes no instance-level
      record `status=UNSUPPORTED`, and it does not use the fields `expected_flags` and `expected_fields` of the rank
      input. A configuration with a condition of instance_a_3_4.md: 3.4.1.2, or with a mismatch of the expected
      settings (instance_a_3_4.md: 3.4.3), is not rejected: the rank goes on with `build_runner()` and the phases,
      and it reaches `finished=true` or ends with an exception.
   10. State until Step 34. `main()` makes only the object of A (item: 6.2.4). For a rank input with the field
       `instance` equal to `"B"` (instance_a_2_2.md: 2.2.3), `main()` raises `NotImplementedError` at the place of
       the creation of the extension-point object, so the rank ends through the top level of item: 6.5 with exit code
       1 and never runs B with the behavior of A. No source defines this state; it is an implementation choice of
       this step. Step 34 puts the creation of `InstanceB(rank_input)` in the place of this line and adds the module-level import of `harness.instance_b`. No test of this
       step starts a rank with a rank input of B.
7. **Estimated production code lines.** About 125. The order of `main()` is one procedure, so the step stays in one
   piece.
8. **Required tests.** The tests start one rank as a subprocess `python -m harness.instance_rank <rank input>`, with
   instance A, W equal to 1, the fake runner of Step 22 in `XDITTEST_RUNNER_FACTORY`, and the environment of
   instance_a_2_2.md: 2.2.5 as the location of E17.8 says. The rank imports `harness` and the module of the fake
   runner as the location of E01.1 says. They run on CPU. The marker of the tests that start `gloo` ranks follows the
   location of E01.2 (E01.2.1.6 in Step 01).
   1. In a fresh interpreter, `import harness.instance_rank` leaves `sys.modules` without `torch`, without `xfuser` and
      without their submodules, and does not run `main()` (su_harness_tests_new_file.md: 17). The test uses `probe_imports()` of `harness/testing/import_probe.py` ([harness_tests.md](../harness_tests.md): 2.5).
   2. Errors before the rank log: a wrong number of arguments; a rank input that `RankInput.from_json()` rejects;
      `LOCAL_RANK` and `LOCAL_WORLD_SIZE` that are absent, not canonical (`01`, `+1`, `1.0`) or out of range. Each
      gives exit code 1, a reason on stderr with the content of the answer to Q28.1, and no rank log.
   3. A rank log that exists before the start: exit code 1, a reason on stderr with the content of the answer to Q28.1, and the file is unchanged
      (su_harness_tests_new_file.md: 12).
   4. The best case: exit code 0; the first record is `started=true world_size=1`; `runner_factory=<value>` follows it;
      the six `phase=` records are in order; `flags=` is in phase=initialization; the last record is `finished=true`;
      the log has no record `exception=` (su_harness_tests_new_file.md: 12).
      Rank 0 prints the warning to stderr, with the content of the answer to Q28.1.
   5. `XDITTEST_RUNNER_FACTORY=""`: the records `runner_factory=""` and `exception=`, and exit code 1 (instance_a_2_2.md: 2.2.6).
   6. `--help` in the runner flags: the record `exception=` with `SystemExit`, and exit code 1. A flag that the parser
      rejects: the same, and `flags=` is in the rank log before it (su_harness_tests_new_file.md: 12; instance_a_2_7.md: 2.7.3.2, instance_a_3_2.md: 3.2).
   7. Not in this step: an exception in each phase, a runner that does not initialize `torch.distributed` or initializes
      it with other rank numbers or another world size, and the UNSUPPORTED ends (su_harness_tests_new_file.md: 12; Steps 43 and 48).
9. **Verification command and reviewer checklist.**
   1. Command, with the packaging of Step 01: `python -m pytest <harness tests>/test_instance_rank.py`.
   2. Checklist:
      1. The import test runs in a fresh interpreter.
      2. The order of `main()` agrees with instance_a_2_6.md: 2.6.1, and each barrier is in the phase that
         instance_a_6.md: 6, instance_a_8.md: 8.1 give.
      3. Each end of the rank goes through `end_rank()` or `end_with_exception()`.
      4. The writer reaches the `__main__` block as the location of E23.3 says, without hidden global state.
      5. Step 43 can add the support checks at item: 6.2.7, 6.2.9 without a change of another line of `main()`.
      6. A rank input of B does not run with the object of A (item: 6.10).
