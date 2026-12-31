# Instance A and the rank program

See [instance_a.md](instance_a.md)

## 5. phase=run and the capture

See [instance_a_5.md](instance_a_5.md)

### 5.1 Steps of the phase

`run_phase(runner, input_args, cases, points, writer, instance, config_dir, rank) -> tuple[Capture, CallTracker, set[str]]` of `capture.py` does these steps in this order. `cases`, `instance` and `config_dir` are fields of the rank input ([instance_a_2_2.md](instance_a_2_2.md): 2.2.3), `points` is the object of the extension points ([instance_a_2_4.md](instance_a_2_4.md): 2.4), `writer` is the writer of the rank log ([instance_a_2_5.md](instance_a_2_5.md): 2.5), and `rank` is `int(LOCAL_RANK)`.

1. **Path checks** ([requirements_RL.md](requirements_RL.md): RL60). `run_phase()` calls `resolve_paths(runner.model, cases)` of `call_tracking.py`
   ([component_paths_4.md](component_paths_4.md): 4.1). `cases` is the field `cases` of the rank input: the
   selected cases in the order of `components` (instance_a_2_2.md: 2.2.3). For each case of `cases` that has an entry in
   `PathResolution.errors`, in the order of `cases`, the rank writes
   `status=UNRESOLVABLE_PATH case=<case_id> reason=<reason>` ([requirements_CP.md](requirements_CP.md): CP140, [requirements_HLS.md](requirements_HLS.md): HLS17.18). Such a case gets no interception
   and no NOT_REACHED (RL60), because it is not in the unseen cases set ([instance_a_5_2.md](instance_a_5_2.md): 5.2.1.1).
2. **Capture and tracker.** The rank makes the capture (instance_a_5_2.md: 5.2) with the cases without a path error and `points`
   (instance_a_2_4.md: 2.4). Then it makes `CallTracker(resolution, capture)`, which installs the interceptions
   ([component_paths_5.md](component_paths_5.md): 5.1.1).
3. **Interception records** (CP85.6). For each record of `tracker.interception_records()`, in its order, the rank
   writes `call_rule=<rule> mechanism=<mechanism> element=<element> cases=<list of case identifiers>`, without `case=`
   (component_paths_5.md: 5.6). The rank with `LOCAL_RANK` 0 also prints each record to stdout
   (component_paths_5.md: 5.6.2), as one line in this notation with the case identifiers as a JSON array, which `encode_json()` makes ([files_new_1.md](files_new_1.md): 1.2). Example:
   `call_rule=object mechanism=hooks element=pipe.transformer cases=["pipe.transformer", "pipe.transformer.blocks[0]"]`.
4. **Pipeline run** ([requirements_IA.md](requirements_IA.md): IA30). The rank calls `runner.run(input_args)` once, inside `with points.model_execution_context():`
   (instance_a_2_4.md: 2.4) and `with tracker.counting():`, with the `input_args` of phase=loading ([instance_a_4.md](instance_a_4.md): 4.2).
   Both contexts wrap this call only (component_paths_5.md: 5.1.3), so path resolution, hook installation, and the
   post-run barrier run outside B's dtype audit ([requirements_IB.md](requirements_IB.md): IB30). If every case is in `PathResolution.errors`, `run_phase()` still
   calls `runner.run(input_args)` in version 1 so ranks cannot diverge around collectives. The rank ignores the return
   value `(output, timings)` ([runner.py:122-133](../../../xfuser/runner.py#L122-L133)). `main()` of the xDiT runner
   gives this value only to `save()` ([runner.py:211-212](../../../xfuser/runner.py#L211-L212)), and the rank calls no
   saver ([instance_a_2_1.md](instance_a_2_1.md): 2.1.3.6).
   1. **Audit issues outside of the captured calls** (IB35.5). Before the two contexts, the rank calls `issues = points.open_audit_issues("outside of the captured calls")`. After them, in a `finally`, it calls `points.close_audit_issues(issues)`, and if the result of `issues.combine(None)` (instance_a_2_4.md: 2.4.4) is not `None`, it writes the record `audit_issues=<text> traceback=<text>` with the two texts of the result, without `case=` and without `status=`. If the second text is `None`, the record has no `traceback=`. Reason for the `finally`: the rank writes the record also when an exception leaves the pipeline run. An end of the rank at once inside the pipeline run, for example for RL65.2, skips the `finally` ([instance_a_2_7.md](instance_a_2_7.md): 2.7.1), so the rank log then has no record of the issues. They are only on stderr, and [requirements_PM.md](requirements_PM.md): PM85 gives a warning for the crash. In A, there are never issues, so A never writes the record.
5. **After the run.** The capture keeps its state for phase=after_run and phase=replay ([instance_a_5_8.md](instance_a_5_8.md): 5.8). The tracker stays
   until the rank ends: [instance_a_7.md](instance_a_7.md): 7 uses `replay_target()`, and the interceptions stay installed (component_paths_5.md: 5.1.4). `run_phase()` returns the capture, the tracker, and the `set[str]` of case identifiers of the
   UNRESOLVABLE_PATH records of item: 5.1.1. `main()` gives the capture to [instance_a_6.md](instance_a_6.md): 6, instance_a_7.md: 7, the `set[str]` of case
   identifiers to instance_a_6.md: 6, and the tracker to instance_a_7.md: 7.
6. **Errors.** An exception of item: 5.1.1-5.1.3 ends the rank as instance_a_2_7.md: 2.7 says. This is a crash (IA80; component_paths_4.md: 4.1.6 and component_paths_5.md: 5.1.5). [instance_a_5_5.md](instance_a_5_5.md): 5.5.5 describes an exception that leaves `runner.run()`. If B cannot start or stop the dtype audit, the exception also ends the rank (IB35.6, instance_a_2_4.md: 2.4.2). An audit issue does not end it.
