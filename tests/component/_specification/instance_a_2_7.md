# Instance A and the rank program

See [instance_a.md](instance_a.md)

## 2. The rank program

See instance_a.md

### 2.7 End of the rank, exceptions and exit codes

1. **End of the rank.** Every end of the rank goes through `end_rank(code: int, writer: RankLogWriter | None = None)`
   of `rank_log.py`. It closes `writer` if it is not `None` and open, flushes `sys.stdout` and `sys.stderr`, and calls
   `os._exit(code)`. `end_rank()` never raises: it ignores errors of the close and of the flushes, so that `os._exit()`
   always runs. `instance_rank.py` wraps its entrypoint in `if __name__ == "__main__":` (so importing
   `harness.instance_rank` in harness tests does not execute `main()`). The block makes a `RankLogHolder`, a dataclass of
   `instance_rank.py` with the one field `writer: RankLogWriter | None = None`, and calls `main(holder)`. `main()` sets
   `holder.writer` directly after it creates the writer, and the block passes `holder.writer` into `end_rank()` and
   `end_with_exception()`. Reason: the block needs the writer also when `main()` raises. `main()` returns its exit code for intended ends:
   rank-input/environment/log-open validation errors ([instance_a_2_2.md](instance_a_2_2.md): 2.2.4, [instance_a_2_5.md](instance_a_2_5.md): 2.5.1, returning `1` after printing to
   stderr), instance-level UNSUPPORTED ([instance_a_3_4.md](instance_a_3_4.md): 3.4, returning `1`), and normal completion after `finished=true`
   ([instance_a_8.md](instance_a_8.md): 8, returning `0`). Other ends call `end_rank(1, writer)` (instance_a_2_5.md: 2.5.6) or `end_with_exception(exc,
   writer)` directly ([requirements_RL.md](requirements_RL.md): RL65 and capture defects).
   1. Reason for `os._exit()`: it skips Python interpreter shutdown, exit handlers and finalizers. While the process
      group is live and other ranks wait in a collective, normal interpreter shutdown can block (assumption, not
      verified by a run), turning a crash into a hang. Calling `os._exit(0)` after `finished=true` also avoids GPU/ROCm
      atexit destructor hangs before the `since_last_record` timeout. Note that `os._exit()` does not flush C/C++
      `stdio` buffers beyond Python's `sys.stdout`/`sys.stderr` flushes.
2. **Exceptions.** The `if __name__ == "__main__":` block catches every `BaseException` that leaves `main()`, also
   `SystemExit` and `KeyboardInterrupt`, and calls `end_with_exception(exception: BaseException, writer: RankLogWriter
   | None = None)` of `rank_log.py`. `end_with_exception()` never raises:
   1. inside independent `try ... except BaseException:` blocks, it gets the two texts of `exception`, prints the traceback to stderr (ignoring stderr
      errors such as `BrokenPipeError`), and, if `writer` is not `None` and open, writes the record
      `exception=<type>: <message> traceback=<text>`, without `case=` and without `status=` ([requirements_HL.md](requirements_HL.md): HL80, [requirements_HLS.md](requirements_HLS.md): HLS30). If the
      second text is `None`, the record has no `traceback=`, and stderr gets `<type>: <message>`.
      The function `exception_texts(exception: BaseException) -> tuple[str, str | None]` of `rank_log.py` gives the two texts and never raises. The first is `f"{type(e).__name__}: {e}"`, or
      `type(e).__name__` if `str(e)` raises. The second is `"".join(traceback.format_exception(e))` (which preserves Python 3.11+ `__notes__`, [instance_a_5_6.md](instance_a_5_6.md): 5.6.2.1, [instance_a_7_3.md](instance_a_7_3.md): 7.3.4). `format_exception()` can raise although the stack is intact, for example if the class of the exception overrides `__cause__` with a property that raises ([format-exception-failures.md](_facts/format-exception-failures.md)). The second text then has a first line that says so and names the type of this error, the stack from `traceback.format_tb()`, `<type>: <message>`, and the notes if they can be read. Everything else is missing, for example the causes, the contexts and the exceptions of an `ExceptionGroup`. Reason: the stack is the most important information for debugging (HL80). The format of the traceback fails, and the second text is `None`, only if this reduced form also raises, for example for lack of memory.
      The function `problem_fields(problem: Problem, text_key: str = "reason") -> dict[str, object]` of `rank_log.py` makes the fields of a record from the two texts. `Problem` is the type `tuple[str, str | None]` of `rank_log.py`. The field `traceback` is absent if the second text is `None`. The records `exception=` and `audit_issues=` and the status records of `capture.py` and `replay.py` get their fields from it, so one place has the rule for an absent traceback.
      `capture.py`, `replay.py` and `instance_b.py` (for the audit issues of [instance_a_2_4.md](instance_a_2_4.md): 2.4.4) also use `exception_texts()`, so these rules apply to each `reason=<type>: <message>`, to the text of an audit issue and to each `traceback=` of a rank log;
   2. in a `finally:` block, it unconditionally calls `end_rank(1, writer)`.

   The ends at once of RL65.2 ([instance_a_5.md](instance_a_5.md): 5, [instance_a_7.md](instance_a_7.md): 7), RL65.3 (instance_a_5.md: 5), RL65.4 (instance_a_7.md: 7), and capture defects ([instance_a_5_2.md](instance_a_5_2.md): 5.2.5) all call `end_with_exception(exc, writer)` with the rank's `writer`. Reason: one exception-safe
   implementation for all these ends without hidden global state, and the rank log names the exception that ended the
   rank (HL80).
3. **Exit codes.** The exit code is 0 only after `finished=true`. Every other end of the rank has the exit code 1.
   Examples:
   1. the instance-level UNSUPPORTED (RL40, instance_a_3_4.md: 3.4);
   2. an exception that ends the rank, also `SystemExit(0)`. For example, the flag `--help` makes argparse print the
      help and raise `SystemExit(0)`. The launcher parses the flags first and stops on `--help` (HL120), so only a
      rank that gets its flags without the launcher, for example in a test of the harness, sees it;
   3. the ends at once of RL65.2 (instance_a_5.md: 5, instance_a_7.md: 7), RL65.3 (instance_a_5.md: 5) and RL65.4 (instance_a_7.md: 7), and the end for a
      defect of the harness in the capture (instance_a_5_2.md: 5.2.5);
   4. an error of the rank input (instance_a_2_2.md: 2.2.4) or of the rank log (instance_a_2_5.md: 2.5.1, 2.5.6).
4. When a rank exits with a nonzero code, torchrun stops the other ranks (RL40). The launcher sees only the exit code
   of torchrun ([processes.md](processes.md)). The instance ends as a crash ([requirements_IA.md](requirements_IA.md): IA80, [requirements_TD.md](requirements_TD.md): TD120.2), unless a rank log has the
   instance-level UNSUPPORTED (TD120.1) or all N rank logs have `finished=true` (TD120.3).
5. **Exceptions of a call.** FIDELITY_EXCEPTION and REPLAY_EXCEPTION (RL100, instance_a_7.md: 7) stay inside the rank: the rank
   records the status and continues with the next call. CALL_EXCEPTION does not: after the record, RL60 raises the
   same exception again, so that the pipeline handles it as it does without the harness (instance_a_5.md: 5). If the pipeline
   does not handle it, the exception leaves `runner.run()` and ends the rank through item: 2.7.2, as a crash (IA80). The
   call keeps its CALL_EXCEPTION, which is settled (HLS16), so TD120.2.2 appends nothing to it.
