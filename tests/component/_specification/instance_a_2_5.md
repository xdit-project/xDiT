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
2. **Records.** The writer has two methods that write a record. `start_phase(name)` validates `name` against the six
   phase names (`initialization`, `loading`, `run`, `after_run`, `replay`, `cleanup`), updates the writer's current
   phase **before** writing (so `phase=run` gets `duration_excluded=0.0` and `phase=after_run` omits it), and writes
   the record `phase=<name>` (RL20). For another name, it raises `ValueError` to the caller before it changes the phase, the
   counter or the file. item: 2.5.6 does not apply to this error. Reason: the top level of the rank then writes `exception=`
   with the traceback. `write(fields)` copies `fields` without mutating the caller's dictionary, rejects
   caller-supplied reserved keys (`timestamp`, `duration_excluded`) via item: 2.5.6, and writes a record from the fields.
   The writer does not read field values to infer the phase. For each record, the writer:
   1. adds the timestamp in UTC, in the ISO 8601 format `YYYY-MM-DDThh:mm:ssZ` (RL10; 1-second resolution is kept), under the key `timestamp`;
   2. in phase=run, adds `duration_excluded` (item: 2.5.4);
   3. encodes the record as one line with strict JSON (`allow_nan=False`, [requirements_HL.md](requirements_HL.md): HL160; [files_new_1.md](files_new_1.md): 1, [files_new_2.md](files_new_2.md): 2), writes the line
      with its `\n`, and calls `flush()` (RL10).

   The public function `record_line(fields: dict[str, object]) -> str` of `rank_log.py` makes the line of a record: it adds the timestamp, encodes the record and adds the `\n`. It raises `ValueError` if `fields` has the key `timestamp`, and it does not change `fields`. For a caller of `write()`, this error follows item: 2.5.6. The public function `record_time(record: Mapping[str, object]) -> datetime` returns the time of the key `timestamp` of a record, with the time zone UTC. It raises `ValueError` if the key is missing or if its value does not have this format. Reason for its place: only `rank_log.py` then knows the format of the timestamp.

   The file stays open until the rank ends. The writer never reads, changes or deletes a line (RL10).
3. **No `os.fsync()`.** Reason: the launcher and the pytest part read the file through the same kernel, which shows
   them the flushed data at once. `fsync()` helps only when the machine crashes, and the harness does not handle a
   crash of the machine.
4. **`duration_excluded`** (RL70). The writer keeps the counter in seconds, as a `float` measured with
   `time.monotonic()`.
   1. `start_phase("run")` sets the counter to `0.0`, and its record has `duration_excluded=0.0`.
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
