# Step 27: `phase=replay`

Plan rules: [plan.md](../plan.md). Stage overview: [stage_1_instance_a.md](stage_1_instance_a.md).

1. **Type and goal.** `code`. Implement `harness/replay.py` with `replay_phase()`: the fidelity checks, the
   CALL_A_NOT_APPROPRIATE records, the replays of the inputs of A, and the procedure of RL100 ([requirements_RL.md](../requirements_RL.md)) for one call with its
   failure statuses and the lock step. The step implements the complete procedure of
   [instance_a_7.md](../instance_a_7.md): 7 and stays in one piece.
2. **Prerequisites.** Steps 02 (`data_file_name()`), 12 (`replay_target()`), 15 (the writer, `end_with_exception()`),
   16 (`device.py`), 19 (`save_outputs()`), 20 (`read_inputs()`, `read_outputs()`, `compare_outputs()`, and
   `alignment_warnings()` only with option 1 of Q20.1, item: 6.3.3), 24 (`ExtensionPoints`), 25 (`Capture`) and 23
   (gate: E23.4, E23.5, Q27.1). Gate entities and questions of earlier gates: E13.1 (the keys of the records) and
   E13.4 (Step 13), and E17.1 and Q20.1 (Step 17; the answer to Q20.1 is in [step_20.md](step_20.md): 5).
3. **Target files.**
   1. `xDiT/tests/component/harness/replay.py` (mandated: [instance_a_2_3.md](../instance_a_2_3.md): 2.3).
   2. `<harness tests>/test_replay.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: IA20 ([requirements_IA.md](../requirements_IA.md)), IA40, IA50, IA80, IB50 ([requirements_IB.md](../requirements_IB.md)), RL65, RL90, RL100, RL120,
      FD30.4 ([requirements_FD.md](../requirements_FD.md)), FD30.6, HL140 ([requirements_HL.md](../requirements_HL.md)), HLS17 rows 5-15 and 27 ([requirements_HLS.md](../requirements_HLS.md)).
   2. Up-to-date specification: instance_a_2_3.md: 2.3, [instance_a_2_4.md](../instance_a_2_4.md): 2.4, [instance_a_2_7.md](../instance_a_2_7.md): 2.7.2, [instance_a_2_8.md](../instance_a_2_8.md): 2.8.3, [instance_a_5_8.md](../instance_a_5_8.md): 5.8, [instance_a_7_1.md](../instance_a_7_1.md): 7.1, [instance_a_7_2.md](../instance_a_7_2.md): 7.2, [instance_a_7_3.md](../instance_a_7_3.md): 7.3, [instance_a_7_4.md](../instance_a_7_4.md): 7.4, [instance_a_7_5.md](../instance_a_7_5.md): 7.5, [instance_a_7_6.md](../instance_a_7_6.md): 7.6, [instance_a_10.md](../instance_a_10.md): 10;
      [component_paths_5.md](../component_paths_5.md): 5.7; the locations of E23.4 and E23.5 in the table of Step
      23; the locations of E13.4 (`warnings=`) and E17.1 (content identifiers).
   3. Handover notes: [spec_update.md](../../spec_update.md) (`files.md`: 21; `harness_tests.md (new file)`: 21.6,
      24.2-24.4, 24.6-24.9).
   4. Facts: [stored-exception-keeps-locals.md](../_facts/stored-exception-keeps-locals.md);
      [weights-only-env-override.md](../_facts/weights-only-env-override.md).
   5. Design basis: none.
5. **Answers to single-step questions.**
   1. Q27.1: not answered (asked in Step 23).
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
      1. RL100 step 1. A fidelity check writes `status=PRE_FIDELITY case=<case_id> call=<call_id>`. A replay of the
         inputs of A writes `status=PRE_REPLAY case=<case_id> call=<call_id> file=<basename>`, where `<basename>` is
         `data_file_name(instance, rank, call_id, content_id)` with the content identifier of the outputs of a replay
         of the inputs of A. The rank does not check the length of this basename (instance_a_7_2.md: 7.2.1).
      2. RL100 step 2, the read. A fidelity check calls `read_inputs()` and `read_outputs()` on `config_dir` joined
         with `data_file_name(instance, rank, call_id, content_id)`, with the content identifiers of the inputs file
         and of the outputs file. A replay of the inputs of A calls `read_inputs()` on `config_dir` joined with
         `data_file_name("A", rank, call_id, content_id)`, with the content identifier of the inputs file, and then
         `points.cast_inputs_of_a(read.args, read.kwargs)`; the replay uses the arguments that this call returns.
         `read_inputs()` gets `cpu_mode=device.is_cpu_mode()` (instance_a_7_2.md: 7.2.2.1-7.2.2.2, instance_a_7_4.md: 7.4.1.2).
      3. RL100 step 2, the alignment. `alignment_warnings(read, args, kwargs)` examines the arguments of the replay,
         and the rank appends its warnings to the list of the warnings of the call (instance_a_7_2.md: 7.2.2.3). This call is
         not inside the `try` of the read or of the cast (item: 6.6). The answer to Q20.1 in step_20.md: 5
         decides which step holds three things: the call of `alignment_warnings()` in `replay.py`; the test of
         [spec_update.md](../../spec_update.md) (`harness_tests.md (new file)`: 24.6), which is the test of item: 8.7;
         and the defect test for `alignment_warnings()`, which is a part of the test of item: 8.9.
         1. With option 1 of Q20.1, the function exists from Step 20 on with the signature of instance_a_7_5.md: 7.5 and
            returns an empty list until Step 44. This step holds the call and the two tests. Step 44 changes only
            the body of the function.
         2. With option 2 of Q20.1, the function does not exist before Step 44. This step then holds no call of the
            function, no test of item: 8.7 and no `alignment_warnings()` part of the test of item: 8.9, and Step 20 is
            a prerequisite of this step only for the reads and `compare_outputs()`. Step 44 holds the call and the
            two tests: it has `replay.py` and the test file of this step as target files, and this step as a
            prerequisite.
      4. RL100.3 and RL100.5. `device.synchronize()`, and then `torch.distributed.barrier()` on the default process
         group (instance_a_7_2.md: 7.2.3, 7.2.5). If the synchronization raises, the rank adds the note `in step <3 or 5> of
         the <fidelity check or replay of the inputs of A> of the call <call_id> of the case <case_id> (RL65.4)` with
         `add_note()` and calls `end_with_exception(err, writer)` (instance_a_7_3.md: 7.3.4).
      5. RL100.4. The rank gets `target = tracker.replay_target(case_id)` and follows the code of instance_a_7_2.md: 7.2.4:
         `saved = device.get_rng_states()`; inside `try`: `device.set_rng_states(rng_states)`, then `with
         points.model_execution_context(): result = target(*args, **kwargs)` and `device.synchronize()` (RL65.1); for
         a replay of the inputs of A, `save_outputs(path, result)` with `path` equal to `config_dir` joined with the
         basename of step 1; after a failure, the failure record and the synchronization of RL65.2; in `finally`:
         `device.set_rng_states(saved)`. After the `finally`, for a failure in a replay of the inputs of A:
         `points.dumped_call_settled(call_id, capture.dumped_paths(call_id))`. `rng_states` is `read.rng_states`.
         Only `target(*args, **kwargs)` runs inside `model_execution_context()`.
      6. RL100.6, fidelity check only. `differences = compare_outputs(expected, result)`. An empty list gives
         `status=FIDELITY_PASSED case=<case_id> call=<call_id>`. Otherwise the record is `status=FIDELITY_FAILED
         case=<case_id> call=<call_id> reason=<differences>`, with the items joined by `; ` (instance_a_7_2.md: 7.2.6).
      7. RL100.7, replay of the inputs of A only. `status=REPLAYED case=<case_id> call=<call_id>
         file=<basename>`, with the basename of step 1, and then `points.dumped_call_settled(call_id,
         capture.dumped_paths(call_id))` (instance_a_7_2.md: 7.2.7).
   4. **Failure statuses** (instance_a_7_3.md: 7.3.1). Only an `Exception` of these steps gives a failure status, in place of the
      status of step 6 or 7:
      1. `read_inputs()` or `read_outputs()`: FIDELITY_READ_FAILED or REPLAY_READ_FAILED.
      2. `cast_inputs_of_a()`: REPLAY_CAST_FAILED.
      3. The call, or the synchronization of RL65.1 directly after it: FIDELITY_EXCEPTION or REPLAY_EXCEPTION.
      4. `save_outputs()`, also `UnsupportedData`: REPLAY_WRITE_FAILED.
   5. **After a failure** (instance_a_7_3.md: 7.3.2-7.3.3):
      1. The record is `status=<failure> case=<case_id> call=<call_id> reason=<type>: <message> traceback=<text>`,
         with the texts of the location of E23.4. The rank writes it when the failure occurs; in step 4, before the
         restore of the random-number states.
      2. Directly after the record: `device.synchronize()` (RL65.2). If it raises, the rank calls
         `end_with_exception(err, writer)`, also after a failure of step 2.
      3. In a replay of the inputs of A, after the synchronization of RL65.2 (and in step 4 after the restore of the
         random-number states): `points.dumped_call_settled()`.
      4. After a failure of step 2, the procedure does not run step 4 and runs steps 3 and 5. After a failure of step
         4, it runs step 5. It does not run steps 6 and 7.
   6. **Defects** (instance_a_7_3.md: 7.3.5). The procedure catches no other exception. An exception of a barrier, of
      `device.get_rng_states()` or `device.set_rng_states()`, of `replay_target()`, of `data_file_name()`, of
      `alignment_warnings()` (with option 1 of Q20.1, item: 6.3.3), of `dumped_call_settled()` or of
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
   11. This step does not implement: the check inside `alignment_warnings()` (Step 44; item: 6.3.3 gives the effect
       of the answer to Q20.1 on this step); `InstanceB.cast_inputs_of_a()` and the deletion in
       `dumped_call_settled()` (Steps 38 and 39); the barrier at the end of phase=replay (Step 28); the tests with
       `gloo` and two ranks (Steps 30, 48 and 49).
7. **Estimated production code lines.** About 160. The procedure is cohesive, so the step stays in one piece.
8. **Required tests.** The tests run in the test process on CPU, with stand-ins that the test makes: a replacement of
   `torch.distributed.barrier()` that counts its calls; replacements of the functions of the module `device`; a
   tracker stand-in with `replay_target()`; a capture stand-in with the interface of E23.5; a subclass of
   `ExtensionPoints` that records its calls; a replacement of `end_with_exception()` that records its arguments and
   raises a `BaseException` of the test (the reason is in [step_25.md](step_25.md): 8; the procedure does not catch such an
   exception, item: 6.6). The data files come from `save_inputs()` and `save_outputs()` of Step 19, also the inputs
   files with the instance `"A"` for the replays of the inputs of A.
   1. Each status of HLS17 rows 5-15 and 27: FIDELITY_PASSED; FIDELITY_FAILED with the differences joined by `; `;
      FIDELITY_READ_FAILED and REPLAY_READ_FAILED (a missing file, and a file that `torch.load()` rejects);
      REPLAY_CAST_FAILED; FIDELITY_EXCEPTION and REPLAY_EXCEPTION, from the call and from the synchronization of RL65.1;
      REPLAY_WRITE_FAILED; REPLAYED; CALL_A_NOT_APPROPRIATE with only the first part, with only the second part, and
      with both parts. Each failure record has `reason=` and `traceback=` ([spec_update.md](../../spec_update.md)
      `harness_tests.md (new file)`: 24.2).
   2. A failure of step 2 does not run step 4, and the barriers of steps 3 and 5 still run; a failure of step 4 runs
      step 5 ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 24.2).
   3. The random-number states after the procedure are the states before it, also after an exception of the call
      ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 24.3).
   4. The order: all fidelity checks come before the first PRE_REPLAY; CALL_A_NOT_APPROPRIATE comes directly after the
      record that ends the fidelity check of its call, also after a failure status; `dumped_call_settled()` runs after
      REPLAYED, after CALL_A_NOT_APPROPRIATE, and after the synchronization of RL65.2 (and the restore of the states) of
      a failure of a replay of the inputs of A, and not after a status of a fidelity check
      ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 24.4).
   5. The paths: a fidelity check reads the files of `instance`; a replay of the inputs of A reads the inputs file of
      `"A"` and writes the file of the field `file=`.
   6. `model_execution_context()` is active only during `target(*args, **kwargs)`.
   7. Warnings (with option 1 of Q20.1, item: 6.3.3): with a stand-in for `alignment_warnings()` that returns two
      warnings, both are in the record that ends the procedure, and PRE_FIDELITY, PRE_REPLAY and CALL_A_NOT_APPROPRIATE
      have none; the next record of the call has none ([spec_update.md](../../spec_update.md)
      `harness_tests.md (new file)`: 21.6 and 24.6).
   8. An exception of the synchronization of step 3 and of step 5: `end_with_exception()` gets the exception with the
      note of item: 6.3.4. An exception of the synchronization of RL65.2, after a failure of step 2 and after a failure
      of step 4: `end_with_exception()` gets it, and the failure record exists ([spec_update.md](../../spec_update.md)
      `harness_tests.md (new file)`: 24.8, the part without a rank process).
   9. Defects: an exception of `compare_outputs()`, of `replay_target()`, of the barrier and, with option 1 of Q20.1
      (item: 6.3.3), of `alignment_warnings()` leaves `replay_phase()`, and the call has no failure status.
   10. With the empty lists of A, the rank log has no PRE_REPLAY and no CALL_A_NOT_APPROPRIATE
       ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 24.9).
   11. With `TORCH_FORCE_WEIGHTS_ONLY_LOAD=1` in `os.environ` and an inputs file that the weights-only unpickler
       rejects, the `reason=` of FIDELITY_READ_FAILED names the variable (instance_a_7_4.md: 7.4.4). The test of
       [spec_update.md](../../spec_update.md) (`harness_tests.md (new file)`: 24.7) with a rank that the test starts
       directly is in Step 48.
   12. After the procedure of a call, no object of the procedure refers to the inputs or to the result (a `weakref`
       to an input tensor is dead while the garbage collector is disabled).
9. **Verification command and reviewer checklist.**
   1. Command, with the packaging of Step 01: `python -m pytest <harness tests>/test_replay.py`.
   2. Checklist:
      1. The steps and their order agree with instance_a_7_1.md: 7.1, instance_a_7_2.md: 7.2, instance_a_7_3.md: 7.3, and step 4 agrees with the code of
         instance_a_7_2.md: 7.2.4.
      2. Only the read, the cast, the call with its synchronization, and `save_outputs()` give failure statuses.
      3. No exception object stays in a variable after its `except` clause.
      4. `device.*` is called through the module object.
      5. No check of the instance, and no pytest import.
