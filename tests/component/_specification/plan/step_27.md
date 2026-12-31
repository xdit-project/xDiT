# Step 27: `phase=replay`

Plan rules: [plan.md](../plan.md). Stage overview: [stage_1_instance_a.md](stage_1_instance_a.md).

1. **Type and goal.** `code`. Implement `harness/replay.py` with `replay_phase()`: the fidelity checks, the
   CALL_A_NOT_APPROPRIATE records, the replays of the inputs of A, and the procedure of [requirements_RL.md](../requirements_RL.md): RL100 for one call with its
   failure statuses and the lock step. The step implements the complete procedure of
   [instance_a_7.md](../instance_a_7.md): 7 and stays in one piece.
2. **Prerequisites.** Steps 02 (`data_file_name()`), 12 (`replay_target()`), 15 (the writer, `end_with_exception()`),
   16 (`device.py`), 19 (`save_outputs()`), 20 (`read_inputs()`, `read_outputs()`, `compare_outputs()` and
   `alignment_warnings()`), 24 (`ExtensionPoints`), 25 (`Capture`, `exception_texts()`, `Problem` and `problem_fields()`) and 23
   (gate: E23.4, E23.5, Q27.1). Gate entities and questions of earlier gates: E13.1 (the keys of the records) and
   E13.4 (Step 13), and E17.1 (Step 17).
3. **Target files.**
   1. `xDiT/tests/component/harness/replay.py` (mandated: [instance_a_2_3.md](../instance_a_2_3.md): 2.3).
   2. `<harness tests>/test_replay.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: [requirements_IA.md](../requirements_IA.md): IA20, IA40, IA50, IA80, [requirements_IB.md](../requirements_IB.md): IB35, IB50, RL65, RL75, RL90, RL100, RL120,
      [requirements_FD.md](../requirements_FD.md): FD30.4, FD30.6, [requirements_HL.md](../requirements_HL.md): HL140, [requirements_HLS.md](../requirements_HLS.md): HLS17.5-HLS17.15, HLS17.27.
   2. Up-to-date specification: instance_a_2_3.md: 2.3, [instance_a_2_4.md](../instance_a_2_4.md): 2.4, [instance_a_2_5.md](../instance_a_2_5.md): 2.5.7, [instance_a_2_7.md](../instance_a_2_7.md): 2.7.2, [instance_a_2_8.md](../instance_a_2_8.md): 2.8.3, [instance_a_5_8.md](../instance_a_5_8.md): 5.8, [instance_a_7_1.md](../instance_a_7_1.md): 7.1, [instance_a_7_2.md](../instance_a_7_2.md): 7.2, [instance_a_7_3.md](../instance_a_7_3.md): 7.3, [instance_a_7_4.md](../instance_a_7_4.md): 7.4, [instance_a_7_5.md](../instance_a_7_5.md): 7.5, [instance_a_7_6.md](../instance_a_7_6.md): 7.6, [instance_a_10.md](../instance_a_10.md): 10;
      [component_paths_5.md](../component_paths_5.md): 5.7; [files_new_2.md](../files_new_2.md): 2, [files_new_3.md](../files_new_3.md): 3; the locations of E23.4 and E23.5 in the table of Step
      23; the location of E13.4 (`warnings=`).
   3. Handover notes: [su_harness_tests_new_file.md](../../su_harness_tests_new_file.md): 21.6, 24.2-24.4, 24.6-24.9.
   4. Facts: [stored-exception-keeps-locals.md](../_facts/stored-exception-keeps-locals.md);
      [weights-only-env-override.md](../_facts/weights-only-env-override.md).
   5. Design basis: none.
5. **Answers to single-step questions.**
   1. Q27.1: The example of instance_a_7_1.md: 7.1.1.1.1 is the format. An empty part is absent, and the text always starts with `RL100: `.
6. **Scope and key invariants.**
   1. **Interface.** `replay_phase(lists, capture, tracker, points, writer, instance, config_dir, rank)`. `lists` is
      the 3-tuple `(final, calls, not_appropriate)` of Step 26 (instance_a_7.md: 7). The case of each call comes
      from the call-to-case map of the capture (instance_a_7_1.md: 7.1).
   2. **Steps of the phase** (instance_a_7_1.md: 7.1), in this order:
      1. For each call of `final`, in its order: the procedure of item: 6.3 as a fidelity check. If the call is a key
         of `not_appropriate`, directly after the procedure: the record `status=CALL_A_NOT_APPROPRIATE case=<case_id>
         call=<call_id> reason=<reason>`, and then `points.dumped_call_settled(call_id,
         capture.dumped_paths(call_id))`. `<reason>` names the ranks of A without DUMPED and the ranks of A with
         CASE_CALLS_MISMATCH from `not_appropriate[call_id]`, without an empty part, with the text of the answer to
         Q27.1 (instance_a_7_1.md: 7.1.1.1).
      2. Then, for each call of `calls`, in its order: the procedure of item: 6.3 as a replay of the inputs of A
         (instance_a_7_1.md: 7.1.2).
      3. `replay_phase()` has no check of the instance and does not read the fidelity check override flag. With the
         empty lists of A, it runs only the fidelity checks (instance_a_7_1.md: 7.1.4-7.1.5).
   3. **Procedure for one call** (instance_a_7_2.md: 7.2). It gets the call identifier, the case identifier and the kind of the
      replay. The procedure has the seven steps of RL100 (instance_a_7_2.md: 7.2.1-7.2.7). In the text of this plan step, "step 1" to "step 7" in lower case are these steps of
      RL100, not steps of this plan.
      1. RL100.1. A fidelity check writes `status=PRE_FIDELITY case=<case_id> call=<call_id>`. A replay of the
         inputs of A writes `status=PRE_REPLAY case=<case_id> call=<call_id> file=<basename>`, where `<basename>` is
         `data_file_name(instance, rank, call_id, content_id)` with the content identifier `replay.pt` (files_new_3.md: 3.1). The rank does not check the length of this basename (instance_a_7_2.md: 7.2.1).
      2. RL100.2, the read. A fidelity check calls `read_inputs()` and `read_outputs()` on `config_dir` joined
         with `data_file_name(instance, rank, call_id, content_id)`, with the content identifiers `inputs.pt`
         and `outputs.pt`. A replay of the inputs of A calls `read_inputs()` on `config_dir` joined with
         `data_file_name("A", rank, call_id, content_id)`, with the content identifier `inputs.pt`, and then
         `points.cast_inputs_of_a(read.args, read.kwargs)`; the replay uses the arguments that this call returns
         (instance_a_7_2.md: 7.2.2.1-7.2.2.2).
      3. RL100.2, the alignment. `alignment_warnings(read, args, kwargs)` examines the arguments of the replay,
         and the rank appends its warnings to the list of the warnings of the call (instance_a_7_2.md: 7.2.2.3). This call is
         not inside the `try` of the read or of the cast (item: 6.6). The function returns an empty list until Step 44, which changes only its body and its docstring ([step_20.md](step_20.md): 6.6). This step holds the call and the tests of item: 8.7, 8.9.
      4. RL100.3 and RL100.5. `device.synchronize()`, and then `torch.distributed.barrier()` on the default process
         group (instance_a_7_2.md: 7.2.3, 7.2.5). If the synchronization raises, the rank adds the note `in step <3 or 5> of
         the <fidelity check or replay of the inputs of A> of the call <call_id> of the case <case_id> (RL65.4)` with
         `add_note()` and calls `end_with_exception(err, writer)` (instance_a_7_3.md: 7.3.4).
      5. RL100.4. The rank gets `target = tracker.replay_target(case_id)` and follows the code of instance_a_7_2.md: 7.2.4:
         `saved = device.get_rng_states()`; inside `try`: `device.set_rng_states(rng_states)`, then `with
         points.model_execution_context(): result = target(*args, **kwargs)` and `device.synchronize()` (RL65.1), with `points.open_audit_issues()` directly before them and `points.close_audit_issues()` in a `finally` after them, and then `combine()` of the `AuditIssues` with the texts of the exception or `None`; without a problem, for
         a replay of the inputs of A, `save_outputs(path, result)` with `path` equal to `config_dir` joined with the
         basename of step 1; after a failure, the failure record and the synchronization of RL65.2; in `finally`:
         `device.set_rng_states(saved)`. After the `finally`, for a failure in a replay of the inputs of A:
         `points.dumped_call_settled(call_id, capture.dumped_paths(call_id))`. `rng_states` is `read.rng_states`.
         Inside `model_execution_context()` run only `elapsed = writer.start_timer()` and then `target(*args, **kwargs)`. `duration = elapsed()` comes directly after the synchronization of RL65.1 (RL75).
      6. RL100.6, fidelity check only. `differences = compare_outputs(expected, result)`. An empty list gives
         `status=FIDELITY_PASSED case=<case_id> call=<call_id> duration=<duration>`. Otherwise the record is `status=FIDELITY_FAILED
         case=<case_id> call=<call_id> duration=<duration> reason=<differences>`, with the items joined by `; ` (instance_a_7_2.md: 7.2.6).
      7. RL100.7, replay of the inputs of A only. `status=REPLAYED case=<case_id> call=<call_id>
         duration=<duration> file=<basename>`, with the basename of step 1, and then `points.dumped_call_settled(call_id,
         capture.dumped_paths(call_id))` (instance_a_7_2.md: 7.2.7).
   4. **Failure statuses** (instance_a_7_3.md: 7.3.1). Only an `Exception` of these steps, and in B an audit issue (IB35), gives a failure status, in place of the
      status of step 6 or 7:
      1. `read_inputs()` or `read_outputs()`: FIDELITY_READ_FAILED or REPLAY_READ_FAILED.
      2. `cast_inputs_of_a()`: REPLAY_CAST_FAILED.
      3. The call, or the synchronization of RL65.1 directly after it: FIDELITY_EXCEPTION or REPLAY_EXCEPTION. An `Exception` of `model_execution_context()`, or of the start or the end of its context manager, gives the same status (instance_a_2_4.md: 2.4.2), and also an audit issue, which does not leave the context manager as an exception.
      4. `save_outputs()`, also `UnsupportedData`: REPLAY_WRITE_FAILED.
   5. **After a failure** (instance_a_7_3.md: 7.3.2-7.3.3):
      1. The record is `status=<failure> case=<case_id> call=<call_id> reason=<type>: <message> traceback=<text>`,
         with the texts of the location of E23.4, or for audit issues with the texts of `combine()` (instance_a_7_3.md: 7.3.2). Only REPLAY_WRITE_FAILED also has `duration=<duration>`. The rank writes it when the failure occurs; in step 4, before the
         restore of the random-number states.
      2. Directly after the record: `device.synchronize()` (RL65.2). If it raises, the rank calls
         `end_with_exception(err, writer)`, also after a failure of step 2.
      3. In a replay of the inputs of A, after the synchronization of RL65.2 (and in step 4 after the restore of the
         random-number states): `points.dumped_call_settled()`.
      4. After a failure of step 2, the procedure does not run step 4 and runs steps 3 and 5. After a failure of step
         4, it runs step 5. It does not run steps 6 and 7.
   6. **Defects** (instance_a_7_3.md: 7.3.5). The procedure catches no other exception. An exception of a barrier, of
      `device.get_rng_states()` or `device.set_rng_states()`, of `replay_target()`, of `data_file_name()`, of
      `alignment_warnings()`, of `dumped_call_settled()`, of `open_audit_issues()`, of `close_audit_issues()` or of
      `compare_outputs()`, and each `BaseException` that is not an `Exception`, leaves `replay_phase()` and ends the
      rank through the top level of Step 28.
   7. **Warnings** (instance_a_7_2.md: 7.2.8). The record that ends the procedure (the status of step 6 or 7, or the failure
      status) carries the warnings of the call, in the form of E13.4, and then the list is empty. PRE_FIDELITY,
      PRE_REPLAY and CALL_A_NOT_APPROPRIATE have the form of a record without warnings.
   8. **Memory** (instance_a_7_2.md: 7.2.9). After the alignment check, the procedure keeps of the result of `read_inputs()`
      only the arguments of the replay and `read.rng_states`. After a failure of step 2, it clears `read`,
      `expected`, `args` and `kwargs` before steps 3 and 5. `failure` keeps the texts and not the exception. The
      procedure keeps no reference to the inputs, to the outputs of the read or to the result after it ends.
   9. **`device.py`.** `replay.py` calls `device.synchronize()`, `device.get_rng_states()` and
      `device.set_rng_states()` through the module object `device`, and it does not test `is_cpu_mode()` at these
      calls (instance_a_2_8.md: 2.8.3).
   10. `replay.py` imports no pytest. Its dependencies are those of its row in instance_a_2_3.md: 2.3.
   11. This step does not implement: the check inside `alignment_warnings()` (Step 44); the deletion in
       `InstanceB.dumped_call_settled()` (Step 38) and `InstanceB.cast_inputs_of_a()` (Step 39); the barrier at the end of phase=replay (Step 28); the tests with
       `gloo` and two ranks (Steps 30, 48 and 49).
7. **Estimated production code lines.** About 160. The procedure is cohesive, so the step stays in one piece.
8. **Required tests.** The tests run in the test process on CPU, with stand-ins that the test makes: a replacement of
   `torch.distributed.barrier()` that counts its calls; replacements of the functions of the module `device`; a
   tracker stand-in with `replay_target()`; a capture stand-in with the interface of E23.5; a subclass of
   `ExtensionPoints` that records its calls; a replacement of `end_with_exception()` that records its arguments and
   raises a `BaseException` of the test (the reason is in [step_25.md](step_25.md): 8; the procedure does not catch such an
   exception, item: 6.6). The data files come from `save_inputs()` and `save_outputs()` of Step 19, also the inputs
   files with the instance `"A"` for the replays of the inputs of A.
   1. Each status of HLS17.5-HLS17.15, HLS17.27: FIDELITY_PASSED; FIDELITY_FAILED with the differences joined by `; `;
      FIDELITY_READ_FAILED and REPLAY_READ_FAILED (a missing file, and a file that `torch.load()` rejects);
      REPLAY_CAST_FAILED; FIDELITY_EXCEPTION and REPLAY_EXCEPTION, from the call and from the synchronization of RL65.1;
      REPLAY_WRITE_FAILED; REPLAYED; CALL_A_NOT_APPROPRIATE with only the first part, with only the second part, and
      with both parts. Each failure record has `reason=` and `traceback=` (su_harness_tests_new_file.md: 24.2).
      For an exception for which `traceback.format_exception()` raises ([format-exception-failures.md](../_facts/format-exception-failures.md)), `traceback=` has the stack (instance_a_2_7.md: 2.7.2.1), and the
      procedure continues as after each other failure.
   2. A failure of step 2 does not run step 4, and the barriers of steps 3 and 5 still run; a failure of step 4 runs
      step 5 (su_harness_tests_new_file.md: 24.2).
   3. The random-number states after the procedure are the states before it, also after an exception of the call
      (su_harness_tests_new_file.md: 24.3).
   4. The order: all fidelity checks come before the first PRE_REPLAY; CALL_A_NOT_APPROPRIATE comes directly after the
      record that ends the fidelity check of its call, also after a failure status; `dumped_call_settled()` runs after
      REPLAYED, after CALL_A_NOT_APPROPRIATE, and after the synchronization of RL65.2 (and the restore of the states) of
      a failure of a replay of the inputs of A, and not after a status of a fidelity check
      (su_harness_tests_new_file.md: 24.4).
   5. The paths: a fidelity check reads the files of `instance`; a replay of the inputs of A reads the inputs file of
      `"A"` and writes the file of the field `file=`.
   6. `model_execution_context()` is active only during `writer.start_timer()` and `target(*args, **kwargs)`.
   7. Warnings: with a stand-in for `alignment_warnings()` that returns two
      warnings, both are in the record that ends the procedure, and PRE_FIDELITY, PRE_REPLAY and CALL_A_NOT_APPROPRIATE
      have none; the next record of the call has none (su_harness_tests_new_file.md: 21.6, 24.6).
   8. An exception of the synchronization of step 3 and of step 5: `end_with_exception()` gets the exception with the
      note of item: 6.3.4. An exception of the synchronization of RL65.2, after a failure of step 2 and after a failure
      of step 4: `end_with_exception()` gets it, and the failure record exists (su_harness_tests_new_file.md: 24.8, the part without a rank process).
   9. Defects: an exception of `compare_outputs()`, of `replay_target()`, of the barrier and
      of `alignment_warnings()` leaves `replay_phase()`, and the call has no failure status.
   10. With the empty lists of A, the rank log has no PRE_REPLAY and no CALL_A_NOT_APPROPRIATE
       (su_harness_tests_new_file.md: 24.9).
   11. With `TORCH_FORCE_WEIGHTS_ONLY_LOAD=1` in `os.environ` and an inputs file that the weights-only unpickler
       rejects, the `reason=` of FIDELITY_READ_FAILED names the variable (instance_a_7_4.md: 7.4.4). The test of
       su_harness_tests_new_file.md: 24.7 with ranks that torchrun
       starts is in Step 48.
   12. After the procedure of a call, no object of the procedure refers to the inputs or to the result (a `weakref`
       to an input tensor is dead while the garbage collector is disabled).
   13. Audit issues, with a subclass of `ExtensionPoints` that keeps the open `AuditIssues` and a component that adds an issue to them, in a fidelity check and in a replay of the inputs of A:
       1. an issue gives FIDELITY_EXCEPTION or REPLAY_EXCEPTION with the text and the traceback of the issue, no file of the field `file=`, and the next call of the list runs with a new `AuditIssues`;
       2. an issue and an exception of the call: the reason names both, and `traceback=` is the one of the exception;
       3. an exception of the start and of the end of the context manager of `model_execution_context()` gives the same statuses, and the next call runs;
       4. each opened `AuditIssues` is closed one time, and `open_audit_issues()` gets the texts of instance_a_2_4.md: 2.4.1.
   14. `duration=` (RL75), with a controlled clock: FIDELITY_PASSED, FIDELITY_FAILED, REPLAYED and REPLAY_WRITE_FAILED have it, and no other record of the phase has it. It includes the time of the call and of the synchronization of RL65.1, and not the time of the read, the cast, the barriers, the save and the comparison.
9. **Verification command and reviewer checklist.**
   1. Command, with the packaging of Step 01: `python -m pytest <harness tests>/test_replay.py`.
   2. Checklist:
      1. The steps and their order agree with instance_a_7_1.md: 7.1, instance_a_7_2.md: 7.2, instance_a_7_3.md: 7.3, and step 4 agrees with the code of
         instance_a_7_2.md: 7.2.4.
      2. Only the read, the cast, the call with its synchronization, its audit context and its audit issues, and `save_outputs()` give failure statuses.
      3. No exception object stays in a variable after its `except` clause.
      4. `device.*` is called through the module object.
      5. No check of the instance, and no pytest import.
