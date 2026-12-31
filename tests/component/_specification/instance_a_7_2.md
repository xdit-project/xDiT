# Instance A and the rank program

See [instance_a.md](instance_a.md)

## 7. phase=replay

See [instance_a_7.md](instance_a_7.md)

### 7.2 Procedure for one call

The procedure gets the call identifier, the case identifier and the kind of the replay: a fidelity check or a replay of
the inputs of A. It does the steps of [requirements_RL.md](requirements_RL.md): RL100 in this order. [instance_a_7_3.md](instance_a_7_3.md): 7.3 gives the failures and the steps after them.

1. **Step 1: the start.** In a fidelity check, the rank writes `status=PRE_FIDELITY case=<case_id> call=<call_id>`. In
   a replay of the inputs of A, it writes `status=PRE_REPLAY case=<case_id> call=<call_id> file=<basename>`.
   `<basename>` is `data_file_name(instance, rank, call_id, content_id)` of
   [Appendix A](requirements_appendix_a.md#appendix-a-names-of-files-directories-and-test-cases), with the content
   identifier `replay.pt` ([files_new_3.md](files_new_3.md): 3.1). The rank does not check the length
   of this basename: its content identifier is not longer than `outputs.pt` (files_new_3.md: 3.1.2), and
   RL60.2 checked the basename of the outputs file of the same call of B ([instance_a_5_3.md](instance_a_5_3.md): 5.3.2.1).
2. **Step 2: the read.**
   1. In a fidelity check, the rank reads the data of its own capture: `read_inputs()` and `read_outputs()` ([instance_a_7_4.md](instance_a_7_4.md): 7.4) of the paths `config_dir` joined with `data_file_name(instance, rank, call_id, content_id)`, with the content
      identifiers `inputs.pt` and `outputs.pt` ([instance_a_5_2.md](instance_a_5_2.md): 5.2.3.2).
   2. In a replay of the inputs of A, the rank reads the inputs of A: `read_inputs()` of the path `config_dir` joined
      with `data_file_name("A", rank, call_id, content_id)`, with the content identifier `inputs.pt`. Rank
      `rank` of A dumped the call without CASE_CALLS_MISMATCH, because the call is in the list of A's calls ([instance_a_6_4.md](instance_a_6_4.md): 6.4.2.1), and A deletes no data file (RL120). Then the rank calls `points.cast_inputs_of_a(read.args,
      read.kwargs)` ([instance_a_2_4.md](instance_a_2_4.md): 2.4), and the replay uses the arguments that it returns.
   3. Then `alignment_warnings()` ([instance_a_7_5.md](instance_a_7_5.md): 7.5) checks the arguments of the replay, and the rank appends its warnings
      to the list of the warnings of the call ([requirements_FD.md](requirements_FD.md): FD30.6).
   4. Reason for the paths from `data_file_name()`: the capture makes the basenames with the same function (instance_a_5_2.md: 5.2.3.2), so the rank needs no second copy of the rules of the file names, and instance_a_6_4.md: 6.4.1 does not keep the
      field `files=` of the DUMPED records of A.
3. **Step 3.** The rank synchronizes the device ([instance_a_2_8.md](instance_a_2_8.md): 2.8.3.4) and calls `torch.distributed.barrier()` with the
   default process group.
4. **Step 4: the call.** The rank gets `target = tracker.replay_target(case_id)`
   ([component_paths_5.md](component_paths_5.md): 5.7). Counting is off, so the interceptions only call the
   original and report nothing to the capture (component_paths_5.md: 5.1.3; [requirements_CP.md](requirements_CP.md): CP80.1). Then
   it does these steps (the comments refer to [instance_a_2_5.md](instance_a_2_5.md): 2.5.7, [instance_a_7_6.md](instance_a_7_6.md): 7.6, [requirements_IB.md](requirements_IB.md): IB30 and [instance_a_5_4.md](instance_a_5_4.md): 5.4):

   ```python
   saved = device.get_rng_states()                 # instance_a_7_6.md: 7.6
   failure = None
   try:
       device.set_rng_states(rng_states)
       problem = None
       issues = points.open_audit_issues(<what>)   # IB35, instance_a_2_4.md: 2.4.1
       try:
           with points.model_execution_context():  # IB30 audit wraps component call only
               elapsed = writer.start_timer()      # RL75, instance_a_2_5.md: 2.5.7
               result = target(*args, **kwargs)
           device.synchronize()                    # RL65.1
           duration = elapsed()
       except Exception as e:
           problem = <the texts of e>
       finally:
           points.close_audit_issues(issues)
       problem = issues.combine(problem)           # instance_a_2_4.md: 2.4.4.3
       if problem is not None:
           failure = (<FIDELITY_EXCEPTION or REPLAY_EXCEPTION>, problem)
       elif <a replay of the inputs of A>:
           try:
               save_outputs(path, result)          # instance_a_5_4.md: 5.4
           except Exception as e:
               failure = (REPLAY_WRITE_FAILED, <the texts of e>)
       if failure is not None:
           <write the failure record>              # instance_a_7_3.md: 7.3.3.1
           <device.synchronize(); on error call end_with_exception(err, writer)>  # RL65.2, instance_a_7_3.md: 7.3.3.2
   finally:
       device.set_rng_states(saved)                # RL100.4
   if failure is not None and <a replay of the inputs of A>:
       points.dumped_call_settled(call_id, capture.dumped_paths(call_id))  # RL120, instance_a_7_3.md: 7.3.3.3
   ```

   `args` and `kwargs` are the arguments of item: 7.2.2: of the read in a fidelity check, and of the cast in a replay of the
   inputs of A. `rng_states` is `read.rng_states` of item: 7.2.2 (item: 7.2.9). `path` is `config_dir` joined with the basename
   of item: 7.2.1. `<what>` is the text of instance_a_2_4.md: 2.4.1 for the kind of the replay. `duration` goes into the record of item: 7.2.6 or 7.2.7, or into REPLAY_WRITE_FAILED (instance_a_7_3.md: 7.3.2). The failure record and the RL65.2 synchronization come before the restore of the states (RL100, RL65.2):
   on a healthy device `finally` restores the states and then `dumped_call_settled()` deletes B's DUMPED files, while on
   a broken device `end_with_exception()` ends the rank at once before touching the device again (and [requirements_TD.md](requirements_TD.md): TD150 deletes B's
   remaining DUMPED files after B ends). `<the texts of e>` are the values of `reason=` and `traceback=` of instance_a_7_3.md: 7.3.2: `problem` and `failure` keep these texts and not the exception. Reason: the traceback of the exception refers to the frame
   of the procedure, which refers to `problem` and `failure`. [This reference cycle](_facts/stored-exception-keeps-locals.md) would
   keep the inputs, the result and the frames of the component in memory until the garbage collector of Python runs
   (item: 7.2.9).
5. **Step 5.** As item: 7.2.3.
6. **Step 6: the comparison** (fidelity check only). `differences = compare_outputs(expected, result)` ([instance_a_7_7.md](instance_a_7_7.md): 7.7),
   where `expected` is the result of `read_outputs()` of item: 7.2.2. If `differences` is empty, the rank writes
   `status=FIDELITY_PASSED case=<case_id> call=<call_id> duration=<duration>`. Otherwise, it writes
   `status=FIDELITY_FAILED case=<case_id> call=<call_id> duration=<duration> reason=<differences>`, with the items of `differences` joined
   by `; `.
7. **Step 7: the end** (replay of the inputs of A only). The rank writes
   `status=REPLAYED case=<case_id> call=<call_id> duration=<duration> file=<basename>`, with the basename of item: 7.2.1, and then calls
   `dumped_call_settled()` ([instance_a_7_1.md](instance_a_7_1.md): 7.1.2).
8. **The record that ends the procedure** is the status of item: 7.2.6 or 7.2.7, or the failure status of instance_a_7_3.md: 7.3. It
   carries the warnings of the call in the field `warnings=`, and then the list of the warnings is empty (FD30.6). The
   list is empty at item: 7.2.1, because the DUMPED record of the call, or the record that ended its fidelity check, carried
   the earlier warnings. Thus PRE_FIDELITY, PRE_REPLAY and CALL_A_NOT_APPROPRIATE have no key `warnings`
   ([files_new_2.md](files_new_2.md): 2.4), and the record that ends the procedure has it only if the call has warnings.
9. **Memory.** After the alignment check of item: 7.2.2, the procedure keeps of the result of `read_inputs()` only the
   arguments of the replay and `read.rng_states`. Thus, in a replay of the inputs of A, the tensors that the cast
   replaced are free before the call. On a failure in item: 7.2.2, the procedure clears `read`, `expected`, `args`, and
   `kwargs` and stores only exception text (never the exception object) before entering item: 7.2.3, 7.2.5. The procedure
   keeps no reference to the inputs, to the outputs of the read or to the result after it ends, also not through an
   exception object: the traceback of an exception refers to the frames with their local variables (item: 7.2.4). Thus the
   memory of one call is free before the procedure of the next call starts. [known_limitations.md](known_limitations.md): 68 gives an exception after a failed save.
