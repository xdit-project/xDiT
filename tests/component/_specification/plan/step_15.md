# Step 15: Rank-log writer and process exit helpers

Plan rules: [plan.md](../plan.md). Stage overview: [stage_1_instance_a.md](stage_1_instance_a.md).

1. **Type and goal.** `code`. Implement `harness/rank_log.py`: `RankLogWriter`, `record_line()`, `format_timestamp()`, `end_rank()` and
   `end_with_exception()`.
2. **Prerequisites.** Step 01 (gate: E01.1 and E01.2, for the test file and the verification command), Step 02
   (`rank_log_name()` of `names.py`), Step 13 (gate: E13.1, E13.3, Q15.1-Q15.3), Step 14 (strict JSON helper).
3. **Target files.**
   1. `xDiT/tests/component/harness/rank_log.py` (mandated: [instance_a_2_3.md](../instance_a_2_3.md): 2.3).
   2. `<harness tests>/test_rank_log.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: RL10 ([requirements_RL.md](../requirements_RL.md)), RL20, RL30, RL70, RL75, HLS30 ([requirements_HLS.md](../requirements_HLS.md)), HL80 ([requirements_HL.md](../requirements_HL.md)), HL160;
      [requirements_appendix_a.md](../requirements_appendix_a.md) (`rank_log_name()`).
   2. Up-to-date specification: instance_a_2_3.md: 2.3, [instance_a_2_5.md](../instance_a_2_5.md): 2.5, [instance_a_2_7.md](../instance_a_2_7.md): 2.7, [files_new_1.md](../files_new_1.md): 1, [files_new_2.md](../files_new_2.md): 2.
   3. Facts: [format-exception-failures.md](../_facts/format-exception-failures.md) (a test for Q15.3), [failed-flush-partial-line.md](../_facts/failed-flush-partial-line.md), [open-errors-not-oserror.md](../_facts/open-errors-not-oserror.md).
   4. Gate locations: the table of Step 13 for E13.1 and E13.3.
   5. Design basis: none.
5. **Answers to single-step questions.**
   1. Q15.1: The constructor is `RankLogWriter(config_dir: str, instance: str, rank: int)`. It makes the path and opens
      the file. `end_rank()` uses the property `closed` and the method `close()`, which work as those of a Python file
      (instance_a_2_5.md: 2.5.1.3). `main()` (Step 28) catches `OSError` and `ValueError` of the constructor
      (instance_a_2_5.md: 2.5.1.2).
   2. Q15.2: For a name that is not one of the six phase names, `start_phase()` raises `ValueError` to the caller before
      it changes the phase, the counter or the file. The error path of item: 6.1.8 does not apply (instance_a_2_5.md: 2.5.2).
   3. Q15.3: If `traceback.format_exception()` raises, `traceback=` and stderr get the reduced form of the traceback. If this form also raises, `end_with_exception()` writes the record `exception=<type>: <message>` without the key `traceback`, and prints
      `<type>: <message>` to stderr (instance_a_2_7.md: 2.7.2.1).
6. **Scope and key invariants.**
   1. `RankLogWriter` (instance_a_2_5.md: 2.5):
      1. Creation: `open(path, "x", encoding="utf-8")`, where `path` is `config_dir` joined with
         `rank_log_name(instance, rank)` (instance_a_2_5.md: 2.5.1). An error of `open()`, also for a file that exists, goes
         to the caller, and the writer writes nothing into the file (instance_a_2_5.md: 2.5.1.1-2.5.1.2). Step 28 prints
         the reason and returns `1`. The constructor follows Q15.1.
      2. `start_phase(name)` validates `name` against the six phase names (`initialization`, `loading`, `run`,
         `after_run`, `replay`, `cleanup`), updates the current phase of the writer before the write, and writes
         the record `phase=<name>` (instance_a_2_5.md: 2.5.2; RL20). An unknown name follows Q15.2.
      3. `write(fields)` copies `fields`, does not change the dictionary of the caller, and rejects the reserved
         keys `timestamp`, `since_start` and `duration_excluded` through the error path of item: 6.1.8 (instance_a_2_5.md: 2.5.2).
      4. `write_started(world_size)` writes the first record, with `timestamp` in the format of `format_timestamp()` and `since_start=0.0`. For each later record, the writer adds `since_start` (instance_a_2_5.md: 2.5.2; user decision of E13.1). For each record, it adds `duration_excluded` in phase=run, encodes the
         record as one line with the helper of Step 14, writes the line with its `\n`, and calls `flush()`
         (instance_a_2_5.md: 2.5.2.1-2.5.2.3; RL10). It does not call `os.fsync()` (instance_a_2_5.md: 2.5.3). The step makes the line
         of a record (`since_start`, the encoding and the `\n`) in the public function `record_line()` (instance_a_2_5.md: 2.5.2).
         Rationale: if the location of E36.4 (Step 36) says that this function also makes
         the lines of the append helper of Step 37, Step 37 calls it, and this module needs no change
         (plan.md: 3.4.1).
      5. The writer does not read field values to find the phase. The file stays open until the rank ends. The
         writer never reads, changes or deletes a line (instance_a_2_5.md: 2.5.2; RL10).
      6. `duration_excluded` (RL70; instance_a_2_5.md: 2.5.4): an integer counter, measured with
         `time.monotonic_ns()` and written in seconds as a `float`. `start_phase("run")` sets it to `0`, and its record has `duration_excluded=0.0`.
         Each later record of phase=run has the current value. The records of the other phases have no such field.
         The context manager `excluded()` checks `current_phase == "run"` on entry and adds the duration of its
         block in a `finally` clause. Only the outermost of nested blocks adds its duration. Outside phase=run,
         `excluded()` adds nothing. `start_timer()` (RL75; instance_a_2_5.md: 2.5.7) returns a function that gives the seconds since the start, minus the growth of this counter.
      7. The writer does not check the rules of HLS30 (instance_a_2_5.md: 2.5.5).
      8. Errors (instance_a_2_5.md: 2.5.6): if the validation, the encoding (also a circular reference or a reserved key),
         `write()` or `flush()` raises an `Exception`, the writer tries to print the reason and then the call stack to stderr, ignores an
         error of stderr (for example `BrokenPipeError`), and calls `end_rank(1, self)` in a `finally` clause,
         without a further record.
   2. `end_rank(code: int, writer: RankLogWriter | None = None)` closes `writer` if it is not `None` and open,
      flushes `sys.stdout` and `sys.stderr`, and calls `os._exit(code)`. It never raises: it ignores the errors of
      the close and of the flushes, so that `os._exit()` always runs (instance_a_2_7.md: 2.7.1).
   3. `end_with_exception(exception: BaseException, writer: RankLogWriter | None = None)` never raises (instance_a_2_7.md: 2.7.2):
      1. Inside independent `try ... except BaseException:` blocks, it formats the exception as
         `f"{type(e).__name__}: {e}"`, with the fallback `type(e).__name__` if `str(e)` raises; formats the
         traceback as `"".join(traceback.format_exception(e))`, which keeps the notes of `add_note()`; prints the
         traceback to stderr and ignores an error of stderr; and, if `writer` is not `None` and open, writes the
         record `exception=<type>: <message> traceback=<text>`, without `case=` and without `status=` (HL80,
         HLS30). A failure of the format of the traceback follows Q15.3.
      2. In a `finally:` block, it calls `end_rank(1, writer)` without a condition.
   4. The module imports the helper of Step 14, `names.py` and the standard library only: no torch, no xfuser and
      no pytest (instance_a_2_3.md: 2.3, 2.3.3).
   5. Not in this step:
      1. the reader of the rank logs, the record model, and the helper that appends records after a rank ended
         (Step 37; the writer opens with the mode `"x"` and serves only the rank);
      2. the field `warnings=`: the callers of `write()` give it in the form of E13.4 (Steps 25-27);
      3. a function that gives the texts of an exception also to `capture.py` and `replay.py`: E23.4 (Step 23)
         asks whether one exists and where. If its location is `rank_log.py`, Step 25 adds it there, and the
         interface of `end_with_exception()` stays (plan.md: 3.4.1);
      4. `main()` and its `if __name__ == "__main__":` block (Step 28).
7. **Estimated production code lines.** About 105.
8. **Required tests.** The tests of the ends observe the exit code of a child process, or replace `os._exit`.
   1. Writer: the creation fails for a file that exists and leaves its content unchanged; each record is one line
      with `\n` that the standard JSON decoder reads; the first record has as `timestamp` the value of `time.time_ns()` in UTC, with all nine digits, and `since_start=0.0`; each later record has `since_start`, the time since the first one, and no `timestamp`; the six
      names of `start_phase()` and the answer to Q15.2; `duration_excluded` is `0.0` in the record `phase=run`,
      grows by an `excluded()` block (nested blocks count one time, a block that raises counts), and is absent in
      the records of the other phases, also in `phase=after_run`; `excluded()` outside phase=run adds nothing;
      `write()` does not change the dictionary of the caller; a second reader of the file sees a record directly
      after `write_started()` and after `write()` return; the function of `start_timer()` gives the time since the start in a phase other than run, and in phase=run this time without the `excluded()` blocks after the start; with a clock value above 2^53 ns, a difference of 1 ns gives exactly `1e-09` in `since_start`, in `duration_excluded` and in the time of a timer ([nanosecond-time-values.md](../_facts/nanosecond-time-values.md)).
   2. Error path of item: 6.1.8: a record before `write_started()`, a second `write_started()`, a reserved key, a non-finite `float`, a key that is not a `str`, a value type
      outside the permitted set, a circular reference, and a file object whose `write()` or `flush()` raises. Each
      ends with exit code 1 and without a further record, also when stderr is broken.
   3. `end_rank()`: the writer is closed, the exit code is the given code, and an error of the close or of a flush
      still reaches `os._exit()`.
   4. `end_with_exception()`: the record has `exception` and `traceback`, and no `case` and no `status`; the
      traceback text has the note of `add_note()`; an exception whose `__str__()` raises gives `exception=` with
      the type name; `SystemExit(0)` gives exit code 1 (instance_a_2_7.md: 2.7.3.2);
      `writer` `None`, a closed writer, a writer whose write fails inside `end_with_exception()`, and a broken
      stderr still give exit code 1; the answer to Q15.3.
   5. Imports, in a fresh interpreter: after `import harness.rank_log`, `sys.modules` has no `torch`, no `xfuser`
      and no `pytest` module. The test uses `probe_imports()` of `harness/testing/import_probe.py` ([harness_tests.md](../harness_tests.md): 2.5).
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_rank_log.py`, started as Step 01 defines.
   2. Checklist:
      1. the records follow the definitions at the locations of E13.1 and E13.3;
      2. the writer has no HLS30 check and no `os.fsync()` call;
      3. each failure path reaches `os._exit()`;
      4. `end_with_exception()` has the fallback for `str(e)` and independent `try` blocks;
      5. the module has no reader and no append function;
      6. no torch, xfuser or pytest import.
