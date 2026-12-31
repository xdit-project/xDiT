# Instance A and the rank program

See [instance_a.md](instance_a.md)

## 2. The rank program

See [instance_a.md](instance_a.md)

### 2.5 Writer of the rank log

1. **Creation** ([requirements_RL.md](requirements_RL.md): RL10). Before starting torchrun, the launcher checks that no rank log of the instance
   (`<instance>_rank_*.jsonl`) already exists in `config_dir` and exits with a nonzero code if any exists (RL10,
   [requirements_TD.md](requirements_TD.md): TD140; [processes.md](processes.md) ). As defense in depth (for parallel sessions and direct rank
   invocations), the rank creates its rank log with `open(path, "x", encoding="utf-8")`, where `path` is `config_dir`
   joined with `rank_log_name(instance, rank)` of
   [Appendix A](requirements_appendix_a.md#appendix-a-names-of-files-directories-and-test-cases) and `rank` is
   `int(LOCAL_RANK)`.
   1. The mode `"x"` fails if the file exists, which RL10 makes an error. The rank then writes nothing into the file,
      prints the reason to stderr and returns `1` ([instance_a_2_7.md](instance_a_2_7.md): 2.7). Reason: the file belongs to another writer, and
      without the launcher's pre-launch check a pre-existing rank log containing `finished=true` or an instance-level
      `status=UNSUPPORTED` would trigger TD120.3 or TD120.1 instead of TD120.2. The user is responsible for parallel
      sessions ([requirements_FD.md](requirements_FD.md): FD10).
   2. Every other error of `open()` has the same effect. `main()` catches `OSError` and `ValueError`, because `open()` raises
      `ValueError` for a path with a NUL character ([open-errors-not-oserror.md](_facts/open-errors-not-oserror.md)).
   3. The constructor is `RankLogWriter(config_dir: str, instance: str, rank: int)`. It makes `path` and opens the file, so a
      writer always starts with an open file. An error of `open()` goes to the caller. The property `closed` and the method
      `close()` work as those of a Python file: `close()` of a closed writer does nothing, and `close()` can raise.
      `end_rank()` (instance_a_2_7.md: 2.7.1) uses both.
2. **Records.** The writer has three methods that write a record. `write_started(world_size: int)` writes the first record of the rank log, `started=true world_size=<W> timestamp=<T> since_start=0.0` (RL10, RL30). It reads `time.time_ns()` for `timestamp=` and `time.monotonic_ns()` as the zero point of `since_start=` directly one after the other. The rank calls it once, directly after the constructor. A call of another method that writes a record before it, and a second call of it, are errors of item: 2.5.6. `start_phase(name)` validates `name` against the six
   phase names (`initialization`, `loading`, `run`, `after_run`, `replay`, `cleanup`), updates the writer's current
   phase **before** writing (so `phase=run` gets `duration_excluded=0.0` and `phase=after_run` omits it), and writes
   the record `phase=<name>` (RL20). For another name, it raises `ValueError` to the caller before it changes the phase, the
   counter or the file. item: 2.5.6 does not apply to this error. Reason: the top level of the rank then writes `exception=`
   with the traceback. `write(fields)` copies `fields` without mutating the caller's dictionary, rejects
   caller-supplied reserved keys (`timestamp`, `since_start`, `duration_excluded`) via item: 2.5.6, and writes a record from the fields.
   The writer does not read field values to infer the phase. For each record, the writer:
   1. adds `since_start`: `0.0` in the first record, and in each later one the difference of `time.monotonic_ns()` from the zero point, divided by 1e9 (RL10);
   2. in phase=run, adds `duration_excluded` (item: 2.5.4);
   3. encodes the record as one line with strict JSON (`allow_nan=False`, [requirements_HL.md](requirements_HL.md): HL160; [files_new_1.md](files_new_1.md): 1, [files_new_2.md](files_new_2.md): 2), writes the line
      with its `\n`, and calls `flush()` (RL10).

   `rank_log.py` has these public functions. Reason for their place: only `rank_log.py` then knows the form of a line and of the time fields.

   ```python
   def record_line(fields: dict[str, object], since_start: float) -> str: ...
   def format_timestamp(time_ns: int) -> str: ...
   def parse_timestamp(value: object) -> int: ...
   def record_time(start_ns: int, record: Mapping[str, object]) -> datetime: ...
   ```

   4. `record_line()` makes the line of a record: it adds `since_start`, encodes the record and adds the `\n`. It raises `ValueError` if `fields` has the key `since_start`, and it does not change `fields`. For a caller of `write()`, this error follows item: 2.5.6.
   5. `format_timestamp()` makes the text of `timestamp=` from the nanoseconds since the epoch: UTC, `YYYY-MM-DDThh:mm:ss.nnnnnnnnnZ` (RL10). `parse_timestamp()` is its inverse. It raises `ValueError` for each value that `format_timestamp()` cannot make.
   6. `record_time()` returns the absolute time of a record, `start_ns` plus its `since_start` (RL10), with the time zone UTC. `start_ns` is the value of `parse_timestamp()` for the rank log of the record. It raises `ValueError` if `since_start` is missing or is not a finite `float`, or if the time is outside the range of `datetime`. A `datetime` holds microseconds, which is sufficient for its use, the deadlines.

   The file stays open until the rank ends. The writer never reads, changes or deletes a line (RL10).
3. **No `os.fsync()`.** Reason: the launcher and the pytest part read the file through the same kernel, which shows
   them the flushed data at once. `fsync()` helps only when the machine crashes, and the harness does not handle a
   crash of the machine.
4. **`duration_excluded`** (RL70). The writer measures the counter with `time.monotonic_ns()` and keeps it as an integer. A record gets it in seconds, as a `float`: the counter divided by 1e9. Reason for the integers: a `float` of `time.monotonic()` loses resolution when the uptime of the machine grows.
   1. `start_phase("run")` sets the counter to `0`, and its record has `duration_excluded=0.0`.
   2. Each later record of phase=run has the current value. The records of the other phases have no such field.
   3. The context manager `excluded()` of the writer checks `current_phase == "run"` on entry and adds the duration of
      its block to the counter in a `finally` clause, so also when the block raises. Nested blocks count once: only the
      outermost block adds its duration. Outside phase=run, `excluded()` adds nothing. [instance_a_5_7.md](instance_a_5_7.md): 5.7 tells which code
      runs inside `excluded()`.
5. The writer does not check the rules of [requirements_HLS.md](requirements_HLS.md): HLS30. Reason: such a check could raise inside `call_started()`, which must
   not raise ([component_paths_5.md](component_paths_5.md): 5.5). The tests of the harness check the records.
6. **Errors.** The writer uses strict JSON (`allow_nan=False`, HL160, no float-string decoding) and
   accepts only exact built-in field value types (`type(v) in (str, int, float, bool, type(None), list, tuple, dict)`)
   with finite `float` values (`math.isfinite`) and exact `str` keys on all `dict` objects (top-level and nested). If
   validation, encoding (including circular references or reserved keys), `write()`, or `flush()` raises any
   `Exception`, the writer attempts to print the reason and then the call stack to stderr (ignoring any stderr error such as
   `BrokenPipeError`) and unconditionally calls `end_rank(1, self)` (instance_a_2_7.md: 2.7) in a `finally` clause, without a
   further record. The top level of instance_a_2_7.md: 2.7 prints the traceback of an exception before it writes the record
   `exception=`, so this end does not lose the traceback. The instance ends as a crash (TD120.2). Reasons: a rank log
   that lost a record misleads the launcher and the pytest part, and the writer runs inside `call_started()`, which
   must not raise (component_paths_5.md: 5.5). Reason for the call stack: `os._exit()` ends the process without a traceback, so only the stack shows which code called the writer.
7. **`start_timer() -> Callable[[], float]`** (RL75). The method of the writer starts a timer and returns a function. The function returns the seconds since the start as a `float`, minus the growth of `duration_excluded` since the start. The timer uses `time.monotonic_ns()`, as item: 2.5.4. Outside phase=run the counter does not grow, so the capture and the replay use the same method. Reason for its place: the writer has the counter, so its callers do not need to know the subtraction. The caller must not start the timer or call the function inside `excluded()`.
