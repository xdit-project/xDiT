# Instance A and the rank program

See [instance_a.md](instance_a.md)

## 5. phase=run and the capture

See [instance_a_5.md](instance_a_5.md)

### 5.2 Capture

1. `Capture` of `capture.py` is the observer of the tracker (`CallObserver`, [component_paths_5.md](component_paths_5.md): 5.5). Its constructor is `Capture(cases, points, writer, instance, config_dir, rank)`, with the parameters of `run_phase()` ([instance_a_5_1.md](instance_a_5_1.md): 5.1), but `cases` holds only the cases without a path error. It keeps:
   1. the unseen cases set ([requirements_RL.md](requirements_RL.md): RL60): at the start, the cases without a path error, in the order of `cases`;
   2. the call-to-case map (RL60.1): the call identifier and the case identifier of each call for which
      `call_started()` wrote ABOUT_TO_START;
   3. the replay list (RL60.5): the call identifiers of the calls with DUMPED, in the order of their DUMPED records;
   4. the basenames of the data files of each call of the call-to-case map (item: 5.2.3.2), for `dumped_paths()` ([instance_a_5_8.md](instance_a_5_8.md): 5.8).
2. Only the selected calls reach the capture (component_paths_5.md: 5.5.1 and [component_paths_6.md](component_paths_6.md): 6.2). The rank writes no record
   for a call that no case selects. Reason: no requirement needs such records. RL60 writes records only for the
   selected calls, and [requirements_PM.md](requirements_PM.md): PM40.4 uses only the calls that have records.
3. **`call_started(case_id, call_id, args, kwargs)`** runs its body, except the start of the timer (item: 5.2.3.4), inside `with points.pause_audit():` ([instance_a_2_4.md](instance_a_2_4.md): 2.4,
   so B's [requirements_IB.md](requirements_IB.md): IB30 dtype audit does not see harness saves, clones or copies) and does these steps:
   1. It synchronizes the device (RL65.3, [instance_a_5_6.md](instance_a_5_6.md): 5.6.2).
   2. RL60.1: it removes the case from the unseen cases set, if the case is in it, and adds the call to the
      call-to-case map. It makes the basenames of the two data files of the call with
      `data_file_name(instance, rank, call_id, content_id)` of
      [Appendix A](requirements_appendix_a.md#appendix-a-names-of-files-directories-and-test-cases), with the content
      identifiers `inputs.pt` and `outputs.pt` ([files_new_3.md](files_new_3.md): 3.1). Then it writes
      `status=ABOUT_TO_START case=<case_id> call=<call_id> files=[[<inputs file>], [<outputs file>]]`, without the
      key `warnings` ([files_new_2.md](files_new_2.md): 2.4).
   3. RL60.2: inside `excluded()` of the writer ([instance_a_2_5.md](instance_a_2_5.md): 2.5.4.3), it gets the random-number states from `device.py`
      ([instance_a_5_3.md](instance_a_5_3.md): 5.3.1.3) **outside** the call-problem `try ... except` block (so a failure of `device.get_rng_states()`
      reaches item: 5.2.5.4 and ends the rank via `end_with_exception()`, matching [instance_a_7_3.md](instance_a_7_3.md): 7.3.5, [instance_a_7_6.md](instance_a_7_6.md): 7.6.3), then checks
      the basenames (instance_a_5_3.md: 5.3.2.1) and saves the inputs with `save_inputs()` (instance_a_5_3.md: 5.3). It catches every
      `Exception` of `check_basename_length()` and `save_inputs()` as a problem of the call ([instance_a_5_5.md](instance_a_5_5.md): 5.5.2), formats
      the problem as `(reason: str, traceback_text: str | None)` inside the `except` clause, and never stores the
      `Exception` object itself (so `e.__traceback__` cannot keep cloned device storages or input frames alive across
      RL60.3). The rank writes the UNSUPPORTED record of the problem when the call returns (RL60).
   4. It calls `points.open_audit_issues("call <call_id>")` (instance_a_2_4.md: 2.4), and returns a token with the case identifier, the call identifier, the basenames, the formatted step-2 problem
      `(reason, traceback_text)` or `None`, the list of the warnings of the call ([requirements_FD.md](requirements_FD.md): FD30.6), the `AuditIssues` of the call, and the timer of the call. It starts the timer with `start_timer()` of the writer (instance_a_2_5.md: 2.5.7) after the `pause_audit()` block, directly before it returns the token, so the time does not include its other steps (RL75).
      If a `BaseException` that is not an `Exception` leaves the call and the pipeline catches it, `call_ended()` does not run (component_paths_5.md: 5.5.6), so the call and this object stay open. The object then also gets the later audit issues of the code outside of the captured calls: the messages on stderr name this call, no message gives its total, and the record of instance_a_5_1.md: 5.1.4.1 does not have these issues. The case cannot pass, because the call stays open ([known_limitations.md](known_limitations.md): 18).
4. **`call_ended(token, result, exception)`** runs its body inside `with points.pause_audit():` (instance_a_2_4.md: 2.4; User's
   decision). It does these steps:
   1. If the call returned (`exception` is `None`), it synchronizes the device (RL60.3, RL65.1, instance_a_5_6.md: 5.6.3). An
      exception of this synchronization becomes the exception of the call. Without an exception, it reads the timer of the token directly after the synchronization. The result is `<seconds>` in item: 5.2.4.3-5.2.4.4 (RL75). CALL_EXCEPTION has no `duration=`. Then, also if the call or the synchronization raised, it calls `points.close_audit_issues()` with the `AuditIssues` of the token. Reason for the order: the time must not include the print of this method.
   2. If the call raised, or the synchronization of item: 5.2.4.1 raised, it writes CALL_EXCEPTION (instance_a_5_5.md: 5.5.3) and
      then synchronizes the device (RL65.2, instance_a_5_6.md: 5.6.4). It does not do RL60.4 and RL60.5. If the call
      raised, `call_ended()` returns, and the exception of the call goes on to the caller (component_paths_5.md: 5.2.4, 5.3.4, 5.4.3). If the synchronization of item: 5.2.4.1 raised, `call_ended()`
      raises that exception, and the interception raises it to the caller (component_paths_5.md: 5.5.5).
   3. Otherwise, if item: 5.2.3.3 found a problem or the call has an audit issue (IB35), it writes `status=UNSUPPORTED case=<case_id> call=<call_id>
      duration=<seconds> reason=<problem>`, with `traceback=` as instance_a_5_5.md: 5.5.2 says, and does not save the outputs (RL60). `combine()` of the `AuditIssues` gives both texts from the problem of item: 5.2.3.3 or `None` (instance_a_2_4.md: 2.4.4).
   4. Otherwise, RL60.4: inside `excluded()`, it saves the outputs ([instance_a_5_4.md](instance_a_5_4.md): 5.4). If the save finds a problem,
      it formats `(reason, traceback_text)` inside the `except` clause (never retaining the `Exception` object) and
      writes UNSUPPORTED with that problem and `duration=<seconds>`. Otherwise, RL60.5: it writes
      `status=DUMPED case=<case_id> call=<call_id> duration=<seconds> files=<files>`, with the value of `files=` of the ABOUT_TO_START
      record, and appends the call identifier to the replay list.

   The record of item: 5.2.4.2-5.2.4.4 comes after the `excluded()` blocks of the call, so its `duration_excluded` includes the
   saves of the call. The record carries the warnings of the call, and then the list of the warnings is empty (FD30.6).
   For a call without warnings, the record has no key `warnings` (files_new_2.md: 2.4).
5. **Exceptions inside the capture.** `call_started()` must not raise, and `call_ended()` raises only the exception of
   the synchronization of item: 5.2.4.1 (component_paths_5.md: 5.5.4-5.5.5). The capture keeps this contract
   as follows:
   1. An error of a write of the rank log ends the rank (instance_a_2_5.md: 2.5.6).
   2. An exception of `check_basename_length()` or `save_inputs()` in item: 5.2.3.3, or of `save_outputs()` in item: 5.2.4.4, is
      a problem of the call (instance_a_5_5.md: 5.5.2).
   3. An exception of the synchronization of RL65.2 or RL65.3 ends the rank (instance_a_5_6.md: 5.6.2, 5.6.4).
   4. Each other `Exception` of `call_started()` or `call_ended()` is a defect of the harness, for example a
      `ValueError` of `data_file_name()` in item: 5.2.3.2 or a failure of `device.get_rng_states()` in item: 5.2.3.3. The capture
      catches it and calls `end_with_exception(exc, writer)` ([instance_a_2_7.md](instance_a_2_7.md): 2.7.2), which ends the rank with exit code 1. The
      exception of item: 5.2.4.1, which `call_ended()` raises at the end of item: 5.2.4.2, is not such an exception.
   5. Reason for the end at once: an exception of `call_started()` breaks the contract of the tracker, and code of the
      pipeline can catch an exception of `call_ended()`, so that the call stays open without a sign of the defect. The
      record `exception=` names the defect instead ([requirements_HL.md](requirements_HL.md): HL80).
