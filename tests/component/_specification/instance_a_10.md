# Instance A and the rank program

See [instance_a.md](instance_a.md)

## 10. Statuses that a rank writes

A rank writes the statuses of these rows of [requirements_HLS.md](requirements_HLS.md): HLS17. [statuses.md](statuses.md) describes all statuses.

| HLS17 row | Status | Section |
|---|---|---|
| 1 | ABOUT_TO_START | 5.2.3.2 |
| 2 | DUMPED | 5.2.4.4 |
| 3 | UNSUPPORTED of a call | 5.2.4.3, 5.2.4.4 and 5.5.1 |
| 4 | CALL_EXCEPTION | 5.2.4.2 and 5.5.3 |
| 5 | PRE_FIDELITY | 7.2.1 |
| 6 | FIDELITY_PASSED | 7.2.6 |
| 7 | FIDELITY_FAILED | 7.2.6 |
| 8 | FIDELITY_READ_FAILED | 7.3.1 |
| 9 | FIDELITY_EXCEPTION | 7.3.1 |
| 10 | PRE_REPLAY | 7.2.1 |
| 11 | REPLAY_READ_FAILED | 7.3.1 |
| 12 | REPLAY_CAST_FAILED | 7.3.1 |
| 13 | REPLAY_EXCEPTION | 7.3.1 |
| 14 | REPLAY_WRITE_FAILED | 7.3.1 |
| 15 | REPLAYED | 7.2.7 |
| 18 | UNRESOLVABLE_PATH | 5.1.1 |
| 19 | NOT_REACHED | 6.1.1 |
| 20 | CASE_CALLS_MISMATCH | 6.3 |
| 23 | UNSUPPORTED of the instance | 3.4.4 |
| 26 | CALL_A_NOT_FOUND | 6.1.7 |
| 27 | CALL_A_NOT_APPROPRIATE | 7.1.1.1 |

1. Only B writes the statuses of HLS17.10-HLS17.15, HLS17.26-HLS17.27, because only B has a list of A's calls, calls for CALL_A_NOT_APPROPRIATE and
   calls for CALL_A_NOT_FOUND ([instance_a_6_1.md](instance_a_6_1.md): 6.1.6, [instance_a_7_1.md](instance_a_7_1.md): 7.1.4). The shared rank program has no check of the instance for them
   ([instance_a_2_4.md](instance_a_2_4.md): 2.4.1).
2. The launcher writes the statuses of HLS17.16-HLS17.17, HLS17.21-HLS17.22, HLS17.24-HLS17.25 ([processes.md](processes.md)).
3. The record `exception=` of [instance_a_2_7.md](instance_a_2_7.md): 2.7.2 and the record `audit_issues=` of [instance_a_5_1.md](instance_a_5_1.md): 5.1.4.1 have no status (HLS30).
