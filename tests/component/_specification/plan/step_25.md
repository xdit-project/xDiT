# Step 25: `phase=run` capture

Plan rules: [plan.md](../plan.md). Stage overview: [stage_1_instance_a.md](stage_1_instance_a.md).

1. **Type and goal.** `code`. Implement `harness/capture.py` with `run_phase()` and `Capture`: the path checks, the
   interception records, the pipeline run, the capture of [requirements_RL.md](../requirements_RL.md): RL60, the synchronizations of RL65.1-RL65.3, and the saves
   inside `excluded()` (RL70). The step implements the complete procedure of [instance_a_5.md](../instance_a_5.md): 5 and stays in one piece.
2. **Prerequisites.** Steps 02 (`data_file_name()`, `check_basename_length()`), 10 and 11 (`resolve_paths()`), 12
   (`CallTracker`, `CallObserver`), 14 (`encode_json()`), 15 (the writer, `end_with_exception()`), 16 (`device.py`), 19 (`save_inputs()`,
   `save_outputs()`, `UnsupportedData`, the content identifiers), 24 (`ExtensionPoints`) and 23 (gate: E23.4, E23.5,
   Q25.1-Q25.3). Gate entities and questions of earlier gates: E13.1 (the keys of the records) and E13.4 (Step 13),
   E17.1 (Step 17), and Q09.2 (asked in Step 01; its answer is in [step_09.md](step_09.md): 5).
3. **Target files.**
   1. `xDiT/tests/component/harness/capture.py` (mandated: [instance_a_2_3.md](../instance_a_2_3.md): 2.3).
   2. `<harness tests>/test_capture.py` (suggested; location from Step 01).
   3. `xDiT/tests/component/harness/rank_log.py` (mandated: instance_a_2_3.md: 2.3), only for `exception_texts()`, `Problem` and `problem_fields()` of item: 6.13.
   4. `<harness tests>/test_rank_log.py`, the tests of Step 15, for the direct tests of `exception_texts()` of item: 8.15. The tests of the records of the capture are in `test_capture.py`.
4. **Authoritative references.**
   1. Requirements: [requirements_CP.md](../requirements_CP.md): CP85.6, CP140, [requirements_IA.md](../requirements_IA.md): IA20, IA30, IA80, RL60, RL65, RL70, RL75,
      [requirements_FD.md](../requirements_FD.md): FD30.6, FD40, [requirements_HL.md](../requirements_HL.md): HL80, HL140, [requirements_HLS.md](../requirements_HLS.md): HLS17.1-HLS17.4, HLS17.18, [requirements_IB.md](../requirements_IB.md): IB35.
   2. Up-to-date specification: instance_a_2_3.md: 2.3, [instance_a_2_4.md](../instance_a_2_4.md): 2.4, [instance_a_2_5.md](../instance_a_2_5.md): 2.5.4, 2.5.7, [instance_a_2_7.md](../instance_a_2_7.md): 2.7.2, [instance_a_2_8.md](../instance_a_2_8.md): 2.8.3, instance_a_5.md: 5, [instance_a_6_4.md](../instance_a_6_4.md): 6.4.3.1;
      [component_paths_4.md](../component_paths_4.md): 4.1 and [component_paths_5.md](../component_paths_5.md): 5.1, 5.5-5.6; [files_new_2.md](../files_new_2.md): 2; the locations of E23.4 and E23.5 in
      the table of Step 23; the locations of E13.4 (`warnings=`) and E17.1 (content identifiers).
   3. Handover notes: [su_harness_tests_new_file.md](../../su_harness_tests_new_file.md): 21.6, 22.1-22.4, 22.6-22.10.
   4. Facts: [stored-exception-keeps-locals.md](../_facts/stored-exception-keeps-locals.md).
   5. Design basis: none.
5. **Answers to single-step questions.**
   1. Q25.1: One line for each record, in the notation and with the JSON array of [instance_a_5_1.md](../instance_a_5_1.md): 5.1.3.
   2. Q25.2: `<type>: <message>; inputs not saved: <problem>`. `traceback=` has only the traceback of the exception of the call ([instance_a_5_5.md](../instance_a_5_5.md): 5.5.3).
   3. Q25.3: `<type>: <message>`, the first text of `exception_texts()` (instance_a_5_5.md: 5.5.2).
6. **Scope and key invariants.**
   1. **`run_phase()`** has the interface of the location of E23.5 and does the steps of instance_a_5_1.md: 5.1 in
      this order:
      1. It calls `resolve_paths(runner.model, cases)`. For each case of `cases` with an entry in
         `PathResolution.errors`, in the order of `cases`, it writes `status=UNRESOLVABLE_PATH case=<case_id>
         reason=<reason>` (instance_a_5_1.md: 5.1.1; CP140).
      2. It makes the capture with the cases without a path error and with `points`, and then
         `CallTracker(resolution, capture)` (instance_a_5_1.md: 5.1.2).
      3. For each record of `tracker.interception_records()`, in its order, it writes `call_rule=<rule>
         mechanism=<mechanism> element=<element> cases=<list of case identifiers>`, without `case=`. The rank with
         `LOCAL_RANK` 0 also prints each record to stdout, in the form of the answer to Q25.1 (instance_a_5_1.md: 5.1.3;
         component_paths_5.md: 5.6).
      4. It calls `runner.run(input_args)` once, inside `with points.model_execution_context():` and `with
         tracker.counting():`. The two contexts wrap this call only. The call also runs when each case has a path
         error. `run_phase()` ignores the return value (instance_a_5_1.md: 5.1.4). It calls `points.open_audit_issues("outside of the captured calls")` before the two contexts. After them, in a `finally`, it calls `points.close_audit_issues()` and writes the record `audit_issues=<text> traceback=<text>` if `combine(None)` of the `AuditIssues` is not `None` (instance_a_5_1.md: 5.1.4.1).
      5. It returns the capture, the tracker and the `set[str]` of the case identifiers of the UNRESOLVABLE_PATH
         records. It removes no interception (instance_a_5_1.md: 5.1.5).
      6. It catches no exception of item: 6.1.1-6.1.4. Such an exception, also an exception that leaves
         `runner.run()`, ends the rank through the top level of Step 28 (instance_a_5_1.md: 5.1.6, instance_a_5_5.md: 5.5.5).
   2. **State of `Capture`** ([instance_a_5_2.md](../instance_a_5_2.md): 5.2.1): the unseen cases set, at the start the cases without a path error in the
      order of `cases`; the call-to-case map; the replay list; and the basenames of the data files of each call of the
      map. `Capture` gives this state through the interface of the location of E23.5.
   3. **`call_started(case_id, call_id, args, kwargs)`** runs its body, except the start of the timer (item: 6.3.6), inside `with points.pause_audit():` and does
      these steps (instance_a_5_2.md: 5.2.3):
      1. RL65.3: it calls `device.synchronize()`. If the call raises, the capture adds the note `before the call
         <call_id> of the case <case_id> (RL65.3)` with `add_note()` and calls `end_with_exception(exc, writer)`. The
         call then has no ABOUT_TO_START record ([instance_a_5_6.md](../instance_a_5_6.md): 5.6.2).
      2. RL60.1, in this order: it removes the case from the unseen cases set, if the case is in it; it adds the call
         to the call-to-case map; it makes the two basenames with `data_file_name(instance, rank, call_id,
         content_id)`, with the content identifiers of the inputs file and of the outputs file; then it writes
         `status=ABOUT_TO_START case=<case_id> call=<call_id> files=[[<inputs file>], [<outputs file>]]`. The map
         has the call before the record exists (instance_a_5_2.md: 5.2.3.2, instance_a_6_4.md: 6.4.3.1).
      3. RL60.2, inside `writer.excluded()`: it gets the random-number states with `device.get_rng_states()`, outside
         the `try` of the problems of the call. Then it calls `check_basename_length()` for both basenames, and
         `save_inputs(path, args, kwargs, rng_states)`, where `path` is `config_dir` joined with the basename of the
         inputs file (instance_a_5_2.md: 5.2.3.3, [instance_a_5_3.md](../instance_a_5_3.md): 5.3.2.1, [instance_a_5_8.md](../instance_a_5_8.md): 5.8.1.4).
      4. A problem of RL60.2 is `(reason: str, traceback_text: str | None)`. The capture makes it inside the `except`
         clause and keeps no exception object (instance_a_5_2.md: 5.2.3.3). The rules of instance_a_5_5.md: 5.5.2 give its content:
         1. The capture catches the `ValueError` of `check_basename_length()` around this call only. The reason is
            the message, and the problem has no traceback text.
         2. An `UnsupportedData` of `save_inputs()` is a problem of the data: the reason is its reason, and the
            problem has no traceback text (instance_a_5_5.md: 5.5.2).
         3. Each other `Exception` of `save_inputs()`, for example an `OSError` or an out-of-memory error, gives a
            reason with the type and the message of the exception (the answer to Q25.3) and the formatted traceback
            (the location of E23.4).
      5. `save_inputs()` returns the warnings of the call. A save that raises returns no warnings (instance_a_5_3.md: 5.3).
      6. It calls `points.open_audit_issues("call <call_id>")`, and returns a token with the case identifier, the call identifier, the basenames, the problem of RL60.2 or
         `None`, the list of the warnings of the call, the `AuditIssues` of the call, and the timer of the call, which it starts with `writer.start_timer()` after the `pause_audit()` block, directly before it returns the token (instance_a_5_2.md: 5.2.3.4). The token agrees with the answer to
         Q09.2 in step_09.md: 5 (can `call_started()` return `None` as its token).
   4. **`call_ended(token, result, exception)`** runs its body inside `with points.pause_audit():`. It does these
      steps (instance_a_5_2.md: 5.2.4):
      1. If `exception` is `None`, it calls `device.synchronize()` (RL65.1). An exception of this call becomes the
         exception of the call. Without an exception, it reads the timer directly after the synchronization. The result is `<seconds>` of item: 6.4.3-6.4.4 (RL75). Then, also if the call or the synchronization raised, it calls `points.close_audit_issues()` with the `AuditIssues` of the token.
      2. If the call raised, or the synchronization of item: 6.4.1 raised: it writes `status=CALL_EXCEPTION
         case=<case_id> call=<call_id> reason=<type>: <message> traceback=<text>`. If RL60.2 found a problem, the
         reason also names it, as the answer to Q25.2 says, and no UNSUPPORTED record exists for the call (instance_a_5_5.md: 5.5.3). `combine()` of the `AuditIssues` adds the text of the audit issues at the end of the reason and keeps the traceback of the exception (instance_a_2_4.md: 2.4.4.3). Then it calls `device.synchronize()` (RL65.2); if this call raises, the capture calls
         `end_with_exception(exc, writer)` (instance_a_5_6.md: 5.6.4). It does not do RL60.4 and RL60.5. If the call raised,
         `call_ended()` returns. If the synchronization of item: 6.4.1 raised, `call_ended()` raises that exception at
         the end of this item.
      3. Otherwise, if `combine()` of the `AuditIssues` with the problem of RL60.2 or `None` gives a problem, that is, if RL60.2 found a problem or the call has an audit issue: it writes `status=UNSUPPORTED case=<case_id> call=<call_id>
         duration=<seconds> reason=<reason>`, with `traceback=` only if this problem has a traceback text. It saves no outputs.
      4. Otherwise, RL60.4, inside `writer.excluded()`: it calls `save_outputs(path, result)`. If the save raises an
         `Exception`, the capture makes the problem as item: 6.3.4.2 or 6.3.4.3 says and writes UNSUPPORTED with it and `duration=<seconds>`.
         Otherwise, RL60.5: it writes `status=DUMPED case=<case_id> call=<call_id> duration=<seconds> files=<files>`, with the value of
         `files=` of the ABOUT_TO_START record, and appends the call identifier to the replay list.
      5. The record of item: 6.4.2-6.4.4 comes after the `excluded()` blocks of the call. It carries the warnings of
         the call, in the form of E13.4, and then the list of the warnings is empty (instance_a_5_2.md: 5.2.4; FD30.6).
   5. **Exceptions inside the capture** (instance_a_5_2.md: 5.2.5). `call_started()` does not raise, and `call_ended()` raises
      only the exception of item: 6.4.1. The capture catches each other `Exception` of the two methods, for example a
      `ValueError` of `data_file_name()` or an exception of `device.get_rng_states()`, and calls
      `end_with_exception(exc, writer)`. The exception that `call_ended()` raises at the end of item: 6.4.2 is not such
      an exception. An error of a write of the rank log ends the rank in the writer (instance_a_2_5.md: 2.5.6).
   6. **Nested calls.** Each open call of a selected case gets its own `call_ended()`, so its own CALL_EXCEPTION
      record and its own synchronization of RL65.2 (instance_a_5_5.md: 5.5.4).
   7. **`device.py`.** The capture calls `device.synchronize()` and `device.get_rng_states()` through the module
      object `device`, and it does not test `is_cpu_mode()` at the call (instance_a_2_8.md: 2.8.3).
   8. **`duration_excluded`.** Only the saves of item: 6.3.3, 6.4.4 run inside `excluded()`. The records, the path
      checks, the installation of the interceptions, the interception records and the synchronizations run outside
      ([instance_a_5_7.md](../instance_a_5_7.md): 5.7).
   9. **After the run.** `dumped_paths(call_id) -> tuple[str, ...]` returns `config_dir` joined with each basename of
      the field `files=` of the DUMPED record of the call. The capture does not call `dumped_call_settled()` (instance_a_5_8.md: 5.8).
   10. `capture.py` imports no pytest. Its dependencies are those of its row in instance_a_2_3.md: 2.3.
   11. This step does not implement: the warnings of FD30.5 in `save_inputs()` (Step 44; the capture carries the
       warnings that `save_inputs()` returns); the top level and the exit codes (Step 28); the tests of the capture in
       a rank process with a runner that fails (Steps 47 and 48).
   12. State until Step 44 ([step_19.md](step_19.md): 6.5): `save_inputs()` returns an empty list, and for inputs with views of
       one storage with different dtypes `torch.save()` raises (exception: step_19.md: 6.5.2), so the call gets UNSUPPORTED with `traceback=`
       (item: 6.3.4.3; instance_a_5_3.md: 5.3.5.1, instance_a_5_5.md: 5.5.2).
   13. **`exception_texts()`.** The step moves the code that makes the two texts from `end_with_exception()` of `rank_log.py` into
       `exception_texts()`, with the contract of instance_a_2_7.md: 2.7.2.1. `end_with_exception()` calls it, and its
       interface and its behavior do not change. The capture uses the same function. `Problem` and `problem_fields()` of `rank_log.py` (instance_a_2_7.md: 2.7.2.1) make the fields of the records from the two texts, also for the capture.
7. **Estimated production code lines.** About 160. The procedure is cohesive, so the step stays in one piece.
8. **Required tests.** The tests run in the test process on CPU, with stand-ins that the test makes: a runner object
   with `model` (a small tree of `torch.nn.Module` objects; HL20 permits this for the tests of the harness) and
   `run(input_args)`; a subclass of `ExtensionPoints` that records its calls; replacements of `device.synchronize()`,
   `device.get_rng_states()` and `end_with_exception()`. The replacement of `end_with_exception()` records its
   arguments and raises a `BaseException` of the test. Reason: `end_with_exception()` ends the process through
   `end_rank()` and `os._exit()` and does not return (instance_a_2_7.md: 2.7.1-2.7.2), so the code after its
   call must not run in the test, and the capture does not catch a `BaseException` that is not an `Exception` (item: 6.5). `resolve_paths()`, `CallTracker`, the writer and the saves are the code of the earlier steps.
   1. A call of a selected case: ABOUT_TO_START and DUMPED with the same `files=`; both files exist; the replay list,
      the call-to-case map and `dumped_paths()` have the call (su_harness_tests_new_file.md: 22.7).
   2. The UNRESOLVABLE_PATH records are in the order of `cases`; the returned set has their cases; then the CP85.6
      records come in the order of `interception_records()`, without `case=`; only rank 0 prints them, one line for each record in the form of the answer to Q25.1, with the case identifiers in their order; a call that no
      case selects has no record (su_harness_tests_new_file.md: 22.9).
   3. `runner.run()` runs once also when each case has a path error. `model_execution_context()` is entered once,
      around `runner.run()` only. `pause_audit()` is entered around the body of `call_started()`, except the start of the timer, and around the body of `call_ended()`.
   4. The call-to-case map has the call when the writer gets the ABOUT_TO_START record (item: 6.3.2).
   5. Nested calls with an exception: one CALL_EXCEPTION for each open call, each with its synchronization of RL65.2,
      and the caller of the outer call gets the exception (su_harness_tests_new_file.md: 22.1).
   6. A problem of RL60.2 and then an exception of the call: one CALL_EXCEPTION with the reason of the answer to Q25.2, and no
      UNSUPPORTED. The problem is an exception of the save with a traceback of its own, and `traceback=` has only the traceback of the exception of the call (su_harness_tests_new_file.md: 22.2).
   7. An exception of the synchronization of RL65.1: CALL_EXCEPTION, no outputs file, the synchronization of RL65.2 runs
      after the record, and the caller of the component gets the exception (su_harness_tests_new_file.md: 22.3).
   8. An exception of the synchronization of RL65.2: `end_with_exception()` gets it. An exception of the synchronization
      of RL65.3: no ABOUT_TO_START, and `end_with_exception()` gets the exception with the note of item: 6.3.1
      (su_harness_tests_new_file.md: 22.6, the part without a rank process).
   9. UNSUPPORTED: a basename longer than 255 bytes (the reason is the message of the `ValueError`, no `traceback=`, the
      component still runs, no outputs file); an `UnsupportedData` of `save_inputs()` (no `traceback=`); an inputs file
      that exists already (the reason of the answer to Q25.3, and `traceback=` present); outputs with a mapping key that is not a `str`, and with an object
      that [requirements_TM.md](../requirements_TM.md): TM40 does not permit; an outputs file that exists already (su_harness_tests_new_file.md: 22.4, 22.8, and su_harness_tests_new_file.md: 21.4 for the record of one value that FD30.3 does not permit;
      the tests of each condition of the data are in Steps 18, 19 and 44).
   10. `duration_excluded` grows by the time of the saves and not by the time of the synchronizations
       (su_harness_tests_new_file.md: 22.10).
   11. Warnings: with a stand-in for `save_inputs()` that returns two warnings, both are in the record that ends the
       call, and ABOUT_TO_START has none (su_harness_tests_new_file.md: 21.6, 22.7).
   12. Defects: an exception of `data_file_name()` and an exception of `device.get_rng_states()` reach
       `end_with_exception()`; the exception of RL65.1 does not.
   13. The token holds only texts for a problem of RL60.2, and no exception object.
   14. An exception that the stand-in pipeline does not handle leaves `run_phase()` after the CALL_EXCEPTION record
       (su_harness_tests_new_file.md: 22.5, the part without a rank process).
   15. `exception_texts()`: an exception whose `str()` raises (only the type), and an exception for which `traceback.format_exception()` raises
       (the reduced form of instance_a_2_7.md: 2.7.2.1, with the stack and the notes, and `None` if this form also raises; [format-exception-failures.md](../_facts/format-exception-failures.md)). For the second one, `traceback=` of the records CALL_EXCEPTION and UNSUPPORTED of the capture has the
       stack. The tests of `end_with_exception()` of Step 15 pass without a change.
   16. Audit issues, with a subclass of `ExtensionPoints` that keeps the open `AuditIssues` and whose test code adds an issue to them during the pipeline run:
       1. an issue in a call: UNSUPPORTED with the text and the traceback of the issue, no outputs file, the call is not in the replay list, and the pipeline gets the result of the call;
       2. an issue and a problem of RL60.2: one UNSUPPORTED that names both, with the traceback of the problem;
       3. an issue and an exception of the call, with and without a problem of RL60.2: CALL_EXCEPTION with the reason of instance_a_5_5.md: 5.5.3 and the traceback of the exception;
       4. nested captured calls with an issue in the inner call: the text of the issue is in the records of both calls;
       5. an issue outside of the captured calls: the record `audit_issues=` after the run, without `case=` and `status=`, and each call gets DUMPED. The record also exists when an exception leaves the pipeline run. Without an issue, the record does not exist;
       6. each opened `AuditIssues` is closed one time, also for a call that raises and for a failed synchronization of RL65.1, and `open_audit_issues()` gets the texts of instance_a_2_4.md: 2.4.1.
   17. `duration=` (RL75), with a controlled clock: DUMPED has it, and so has UNSUPPORTED for a problem of the inputs, of the outputs and of the audit; ABOUT_TO_START and CALL_EXCEPTION do not. It includes the time of the call and of the synchronization of RL65.1, and not the time of the saves of the call, of `open_audit_issues()`, of the end of the `pause_audit()` block of `call_started()` or of `close_audit_issues()`. For nested calls, the value of the outer call does not include the saves of the inner call.
9. **Verification command and reviewer checklist.**
   1. Command, with the packaging of Step 01: `python -m pytest <harness tests>/test_capture.py <harness tests>/test_rank_log.py`.
   2. Checklist:
      1. The order of the steps agrees with instance_a_5_1.md: 5.1, instance_a_5_2.md: 5.2.3-5.2.4.
      2. The `try` of the problems of the call wraps only `check_basename_length()` and the saves; `get_rng_states()`
         is outside it.
      3. No exception object stays in a token or in the capture.
      4. `device.*` is called through the module object.
      5. The texts of Q25.1-Q25.3 agree with the answers in item: 5.
      6. No pytest import.
      7. The capture and `run_phase()` have no text of an audit issue of their own: each one comes from `combine()`.
