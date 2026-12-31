# JSON text, rank-log records and data files of the harness

See [files_new.md](files_new.md)

## 5. Record model of the rank logs

`harness/rank_log_model.py` ([instance_a_2_3.md](instance_a_2_3.md): 2.3) makes the state of a rank log from its records. The launcher and the pytest part use it. It is the only code with the classes of [requirements_HLS.md](requirements_HLS.md): HLS16 and with the rule for N of the pytest part.

1. **Classes of the call statuses.** `call_class(instance: str, status: str) -> CallClass` returns `CallClass.OPEN`, `CallClass.SETTLED` or `CallClass.PENDING` for the last status of a call in the instance `"A"` or `"B"` (HLS16). Each status that is neither open nor settled in the instance is pending (HLS16.3), also a name that HLS17 does not have. The other columns of HLS17 are not in this module, because only the check of the transitions uses them.
2. **Types.**

   ```python
   @dataclass(frozen=True)
   class StatusRecord:
       status: str
       time: datetime
       position: int                    # index of the record among the records of the rank log
       reason: str | None
       files: list[list[str]] | None
       file: str | None
       warnings: list[str]              # [] if the key is absent

   @dataclass
   class CallLog:
       case_id: str
       call_id: str
       call_class: CallClass            # the class of the last status
       statuses: list[StatusRecord]     # in file order, never empty

   @dataclass
   class CaseLog:
       statuses: list[StatusRecord]     # the case-level statuses, in file order
       calls: dict[str, CallLog]        # by call identifier, in the order of the first record
       pass_positions: list[int]        # the `position` of each record `pass=true`

       @property
       def passed(self) -> bool: ...    # `pass_positions` is not empty

   @dataclass
   class RankLog:
       path: Path                       # also if the file does not exist
       started: bool                    # the first valid record with `started` has the value `true`
       world_size: int | None           # the value of the same record, None if the key is absent
       finished: bool
       phase: str | None                # the last phase, and the time of its record
       phase_time: datetime | None
       duration_excluded: float         # the latest value, 0.0 without a value
       last_time: datetime | None       # the time of the last record
       cases: dict[str, CaseLog]        # each case with at least one valid record
       instance_statuses: list[StatusRecord]
       audit_issues: str | None
       invalid_records: list[dict[str, object]]    # item: 5.3.1

       @property
       def open_calls(self) -> list[CallLog]: ...
   ```

   1. A call is found by its case and its call identifier, `cases[case_id].calls[call_id]`. Reason: HLS30 says "that call of that case". A record with a wrong case thus gives a separate call. The check of the transitions finds it only if the wrong case breaks a sequence of statuses. No code compares the cases of one call identifier, because each rank takes the case of a call from one map ([instance_a_5_2.md](instance_a_5_2.md): 5.2.3.2).
   2. `position` and `pass_positions` give the order between the case-level records, the call-level records and the pass records of one case, which HLS17 also restricts.
   3. The deadline of an open call runs from `statuses[-1].time` ([requirements_TD.md](requirements_TD.md): TD100.3).
   4. `time`, `phase_time` and `last_time` are absolute times: `record_time()` ([instance_a_2_5.md](instance_a_2_5.md): 2.5.2) calculates them from the `timestamp` of the first record of the rank log and the `since_start` of the record. The model has no field for `duration=`, because the harness does not read it ([requirements_RL.md](requirements_RL.md): RL75).
3. **Faults in a rank log.** The model reports a fault to its caller and never hides it. It raises only the exceptions of [files_new_4.md](files_new_4.md): 4.1.2, item: 5.4.2, because the launcher must also process the rank logs of an instance that has a fault.
   1. `invalid_records` holds these records. Such a record has no effect on the other fields of the model, except that its time counts for `last_time`:
      1. a record that breaks a rule of HLS30;
      2. a record in which a field that the model uses has another type than [files_new_2.md](files_new_2.md): 2.5 gives, for example `"false"` for `pass`. The type of the decoded Python value counts: `duration_excluded` must be a `float`, and `files` must have two lists with one `str` each;
      3. a record in which `pass` or `finished` is `false`, or in which `world_size` is not a positive `int`, for example `true`, `1.0`, `0` or `null`;
      4. a DUMPED record without `files`, and a PRE_REPLAY or REPLAYED record without `file`;
      5. each later record with the key `started`, after the first valid one.
   2. A sequence of statuses that HLS17 does not permit stays in the lists as it is. Only the check of the transitions examines it.
4. **Functions.**
   1. `read_rank_log(config_dir: str | os.PathLike[str], instance: str, rank: int) -> RankLog` reads one rank log. If the file does not exist, it returns a `RankLog` without records. Other exceptions of `read_records()` leave the function. It does not compare `world_size` with the N of the launcher. The launcher does this for each record with `started=true`, also in `invalid_records` (RL10).
   2. `read_rank_logs(config_dir: str | os.PathLike[str], instance: str) -> list[RankLog]` reads the rank logs of an instance for the pytest part, in the order of the ranks. It has the rule for N of [requirements_HL.md](requirements_HL.md): HL120: N is the `world_size` of the log of rank 0. Without this value, the result is `[]`, which means that the instance has no records. But if the log of rank 0 then has invalid records (item: 5.3.1), the function raises `ValueError` with the path and these records, because an empty result would hide them. The function never lists the directory.
   3. The launcher calls `read_rank_log()` for each rank 0 to N-1, with its own N.
