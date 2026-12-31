# JSON text, rank-log records and data files of the harness

See [files_new.md](files_new.md)

## 2. Records of the rank logs

1. **Writers.** This section applies to each record of a rank log: the records of the rank ([requirements_RL.md](requirements_RL.md): RL10), the records that the launcher appends (RL10, [requirements_TD.md](requirements_TD.md): TD120), and the pass record that the pytest part appends ([requirements_PI.md](requirements_PI.md): PI30).
2. **General rule.** Each record is one line: one JSON object in the text form of [files_new_1.md](files_new_1.md): 1.3, and then `\n`. The key of a field is its name in the notation `name=value` ([index.md](index.md): 5.3), and the value has the JSON type of item: 2.5. The order of the keys has no meaning. A rank log can also have lines that are not records, because a process ended while it wrote them: [files_new_4.md](files_new_4.md): 4.2.
3. **Absent fields.** A field that does not apply to a record is absent. It is never `null`. An empty value that applies stays, for example `runner_factory=""` ([instance_a_2_2.md](instance_a_2_2.md): 2.2.6) and an empty list `flags`. The code that makes the record follows this rule; the writer of the rank does not check it.
4. **`warnings=`.** Only a status record of a call can have the field, and only if the call has at least one warning that no earlier record has ([requirements_FD.md](requirements_FD.md): FD30.6). Otherwise the key is absent, not an empty list. The records that the launcher and the pytest part append never have it. A reader treats an absent key as a list without items.
5. **Fields.**

   | Key | JSON type and value | Records |
   |---|---|---|
   | `timestamp` | string, `YYYY-MM-DDThh:mm:ss.nnnnnnnnnZ` in UTC | The records with `started` (RL10). |
   | `since_start` | number, a finite `float`, in seconds; `0.0` in the records with `started` | Each record (RL10). |
   | `duration_excluded` | number, a finite `float`, in seconds | Each record of the rank in phase=run, also `phase=run` and `exception=` (RL70, [instance_a_2_5.md](instance_a_2_5.md): 2.5.4). Never in a record of the launcher or of the pytest part. |
   | `started` | boolean | `true` in the first record of the rank (RL30). `false` in the record that the launcher appends to a rank log without `started=true` (RL10). |
   | `world_size` | number, an integer | The records with `started`. |
   | `runner_factory` | string, can be empty | `runner_factory=<value>` ([instance_a_2_6.md](instance_a_2_6.md): 2.6.2). |
   | `phase` | string, one of the six phase names of instance_a_2_5.md: 2.5.2 | The start of each phase (RL20). |
   | `flags` | array of strings | `flags=<list of str>` ([instance_a_3_2.md](instance_a_3_2.md): 3.2.1). |
   | `finished` | boolean, always `true` | The last record of the rank (RL130). |
   | `exception` | string, `<type>: <message>`, or only `<type>` if `str()` of the exception raises | An exception ends the rank ([instance_a_2_7.md](instance_a_2_7.md): 2.7.2.1). |
   | `audit_issues` | string, the first text of `AuditIssues.combine()` ([instance_a_2_4.md](instance_a_2_4.md): 2.4.4.3) | The audit issues of B outside of the captured calls ([instance_a_5_1.md](instance_a_5_1.md): 5.1.4.1). The record has no `case`, no `call` and no `status`. |
   | `traceback` | string, the formatted traceback | The records of item: 2.7. |
   | `status` | string, a status name of [requirements_HLS.md](requirements_HLS.md): HLS15 | Each status record (HLS30). |
   | `reason` | string | The status records of item: 2.6. |
   | `case` | string, the case identifier | Each status record of a case or of a call (HLS30), and the pass record. |
   | `call` | string, the call identifier | Each status record of a call (HLS30). |
   | `duration` | number, a finite `float`, in seconds | DUMPED, UNSUPPORTED of a call, FIDELITY_PASSED, FIDELITY_FAILED, REPLAYED and REPLAY_WRITE_FAILED (RL75). Never in another record. |
   | `files` | array of two arrays of strings: the basenames of the inputs file, and the basenames of the outputs file, with one basename each | ABOUT_TO_START and DUMPED ([instance_a_5_2.md](instance_a_5_2.md): 5.2.3.2, 5.2.4.4). |
   | `file` | string, one basename | PRE_REPLAY and REPLAYED ([instance_a_7_2.md](instance_a_7_2.md): 7.2.1, 7.2.7). |
   | `warnings` | array of strings with at least one item | See item: 2.4. |
   | `call_rule`, `mechanism`, `element` | string | The interception records ([component_paths_5.md](component_paths_5.md): 5.6.1). |
   | `cases` | array of strings, the case identifiers | The interception records. They have no key `case` (HLS30). |
   | `pass` | boolean, always `true` | The record `case=<case_id> pass=true` (PI30). |

   Reason for booleans: a string `"false"` is true in a Python condition.
6. **Statuses with `reason=`:**
   1. UNSUPPORTED of the instance, of a case and of a call;
   2. CRASHED and HANGED of the instance (TD120.2.1);
   3. UNRESOLVABLE_PATH, CALL_EXCEPTION, FIDELITY_FAILED and CALL_A_NOT_APPROPRIATE;
   4. the failure statuses of [instance_a_7_3.md](instance_a_7_3.md): 7.3.1;
   5. CASE_CALLS_MISMATCH, only in the record of the current call of the rank ([instance_a_6_3.md](instance_a_6_3.md): 6.3.1-6.3.2).

   The records of the other statuses, and CRASHED and HANGED of a call (TD120.2.2), have no `reason=`.
7. **Records with `traceback=`,** except when the format of the traceback fails, also in its reduced form (instance_a_2_7.md: 2.7.2.1):
   1. `exception=`;
   2. CALL_EXCEPTION ([instance_a_5_5.md](instance_a_5_5.md): 5.5.3);
   3. UNSUPPORTED of a call, only for an exception that is not a problem of the data, or for a call that has only audit issues (instance_a_5_5.md: 5.5.2);
   4. the failure statuses of instance_a_7_3.md: 7.3.1 (instance_a_7_3.md: 7.3.2);
   5. `audit_issues=`.
