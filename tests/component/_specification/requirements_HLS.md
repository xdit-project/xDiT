# Requirements and use cases of the component test harness
See [requirements.md](requirements.md)

## Requirements

### High-level requirements
See [requirements_HL.md](requirements_HL.md)

#### Statuses

**HLS10.** A component path in the list of components to test for a configuration ([requirements_TD.md](requirements_TD.md): TD10) identifies a single component, for which a test case is created, and the component must be executed (called by the model) at least once during a model/pipeline execution. Statuses are written in CAPITAL_LETTERS and carry information necessary for proper conversion of behavior observed during an attempt to run instances into pytest outcomes, while giving a user enough information for debugging.

**HLS15.** Statuses are the nodes of exactly one directed acyclic graph. The graph describes how the knowledge about a call, a case, or an instance grows. HLS17 is the normative list of the statuses and of the permitted transitions. A status has one of three scopes:
1. a component call on a rank: ABOUT_TO_START, DUMPED, UNSUPPORTED, CALL_EXCEPTION, CASE_CALLS_MISMATCH, CALL_A_NOT_FOUND (in B only), CALL_A_NOT_APPROPRIATE (in B only), PRE_FIDELITY, FIDELITY_PASSED, FIDELITY_FAILED, FIDELITY_READ_FAILED, FIDELITY_EXCEPTION, PRE_REPLAY, REPLAY_READ_FAILED, REPLAY_CAST_FAILED, REPLAY_EXCEPTION, REPLAY_WRITE_FAILED, REPLAYED, and CRASHED or HANGED if the instance ended while the call was open (HLS16);
2. a case on a rank: UNRESOLVABLE_PATH, NOT_REACHED, FAILED_TO_START, UNSUPPORTED;
3. an instance, as one rank log shows it: UNSUPPORTED, CRASHED, HANGED. An instance-level status says only that the event happened. It never attributes the event to a case or a call, and it never gives a pytest outcome by itself. It is the reason for the case statuses that the launcher derives from it (TD120).

**TODO for an agent:** ALWAYS verify consistency of HLS15 with the other parts of the document!

**HLS16.** The last status of a call in a rank log puts the call into exactly one class:
1. *open*: ABOUT_TO_START, PRE_FIDELITY, PRE_REPLAY. The component can be executing.
2. *settled*: no step of the call is due. In A and in B: UNSUPPORTED, CALL_EXCEPTION, CASE_CALLS_MISMATCH, CRASHED, HANGED. In A only: FIDELITY_PASSED, FIDELITY_FAILED, FIDELITY_READ_FAILED, FIDELITY_EXCEPTION. In B only: CALL_A_NOT_FOUND, CALL_A_NOT_APPROPRIATE, REPLAY_READ_FAILED, REPLAY_CAST_FAILED, REPLAY_EXCEPTION, REPLAY_WRITE_FAILED, REPLAYED.
3. *pending*: every other last status, that is DUMPED in A and in B, and FIDELITY_PASSED, FIDELITY_FAILED, FIDELITY_READ_FAILED or FIDELITY_EXCEPTION in B. A step of the call is due and has not started.

*Rationale for separate failure statuses of the fidelity check and of the replay of A's inputs:* in B, the replay of A's inputs follows the fidelity check also when the fidelity check fails ([requirements_RL.md](requirements_RL.md): RL90). One status for the failures of both stages would make a cycle in the graph (HLS15), and its class would depend on the previous status.

**HLS17.** The table below is the normative list of the statuses and of the permitted transitions. "Previous" is the last status of the same call, or the records of the same case, before the new record. "Class" is the HLS16 class.

| # | Status | Scope | Writer | Written when | Previous | Class | Contribution to the outcome of the case |
|---|---|---|---|---|---|---|---|
| 1 | ABOUT_TO_START | call | rank | phase=run, the hook fires (RL60.1) | none | open | Cannot be the last status after TD120. If it is, the case cannot pass |
| 2 | DUMPED | call | rank | phase=run, inputs and outputs are saved (RL60.5) | ABOUT_TO_START | pending | Counts for TD115 and [requirements_PM.md](requirements_PM.md): PM20. As the last status: the case cannot pass; row 21, or a CRASHED or HANGED call of the same case on the rank (rows 16 and 17), gives the reason |
| 3 | UNSUPPORTED | call | rank | The rank cannot dump the inputs of the call (RL60.2, before the call) or its outputs (RL60.4, after the call). In B, also when the call has an audit issue ([requirements_IB.md](requirements_IB.md): IB35). The rank writes the record when the call returns. If the call raises an exception, row 4 applies instead | ABOUT_TO_START | settled | The case cannot pass |
| 4 | CALL_EXCEPTION | call | rank | phase=run, the call raised an exception (RL60, RL65.1) | ABOUT_TO_START | settled | The case cannot pass |
| 5 | PRE_FIDELITY | call | rank | Fidelity stage (RL100 step 1) | DUMPED | open | As row 1 |
| 6 | FIDELITY_PASSED | call | rank | RL100.6 | PRE_FIDELITY | A: settled, B: pending | As the last status in A: does not cause a failure from A. As the last status in B: the case cannot pass, because the replay of A's inputs is missing; row 21, or a CRASHED or HANGED call of the same case on the rank (rows 16 and 17), gives the reason |
| 7 | FIDELITY_FAILED | call | rank | RL100.6 | PRE_FIDELITY | A: settled, B: pending | If the fidelity check override flag of the instance is not set ([requirements_IA.md](requirements_IA.md): IA50): the case cannot pass (IA60), in A and in B, also when REPLAYED follows in B. If the flag is set: this status does not cause a failure by itself, and the case fixture issues a PM80 warning; as the last status in B, it contributes as row 6 |
| 8 | FIDELITY_READ_FAILED | call | rank | Fidelity stage, the rank cannot read the data of the call (RL100 step 2) | PRE_FIDELITY | A: settled, B: pending | The case cannot pass, also when the fidelity check override flag of the instance is set (IA50) |
| 9 | FIDELITY_EXCEPTION | call | rank | Fidelity stage, the call raised an exception (RL100.4, RL65.1), or in B the call has an audit issue or the rank cannot start or stop the audit (IB35) | PRE_FIDELITY | A: settled, B: pending | As row 8 |
| 10 | PRE_REPLAY | call | rank of B | Replay of A's inputs (RL100 step 1) | FIDELITY_PASSED, FIDELITY_FAILED, FIDELITY_READ_FAILED, FIDELITY_EXCEPTION | open | As row 1 |
| 11 | REPLAY_READ_FAILED | call | rank of B | Replay of A's inputs, the rank cannot read the data of the call (RL100 step 2) | PRE_REPLAY | settled | The case cannot pass |
| 12 | REPLAY_CAST_FAILED | call | rank of B | Replay of A's inputs, the cast of the inputs to the reference dtype raised an exception (RL100 step 2) | PRE_REPLAY | settled | The case cannot pass |
| 13 | REPLAY_EXCEPTION | call | rank of B | Replay of A's inputs, the call raised an exception (RL100.4, RL65.1), or the call has an audit issue or the rank cannot start or stop the audit (IB35) | PRE_REPLAY | settled | The case cannot pass |
| 14 | REPLAY_WRITE_FAILED | call | rank of B | Replay of A's inputs, the rank cannot save the outputs of the call (RL100.4) | PRE_REPLAY | settled | The case cannot pass |
| 15 | REPLAYED | call | rank of B | RL100.7 | PRE_REPLAY | settled | As the last status in B: does not cause a failure from B, if the call has FIDELITY_PASSED, or has FIDELITY_FAILED and the fidelity check override flag of B is set (PM40) |
| 16 | CRASHED | call | launcher | TD120.2.2, the instance crashed | ABOUT_TO_START, PRE_FIDELITY, PRE_REPLAY | settled | The case cannot pass |
| 17 | HANGED | call | launcher | TD120.2.2, the launcher killed the instance for a missed deadline | as row 16 | settled | The case cannot pass |
| 18 | UNRESOLVABLE_PATH | case | rank | Start of phase=run, path resolution (RL60, [requirements_CP.md](requirements_CP.md): CP15, CP80.5, CP120, CP140) | none | - | The case has no call on this rank, so the case cannot pass |
| 19 | NOT_REACHED | case | rank | The pipeline run ended and the case had no call (RL80) | none | - | As row 18 |
| 20 | CASE_CALLS_MISMATCH | call | rank | phase=after_run, list comparison (RL80) | DUMPED | settled | The case cannot pass |
| 21 | FAILED_TO_START | case | launcher | TD120.2.3 | no record, or call records | - | The case cannot pass |
| 22 | UNSUPPORTED | case | launcher, in all rank logs | TD120.1 | none | - | The case cannot pass |
| 23 | UNSUPPORTED | instance | rank | phase=initialization (RL40) | - | - | None directly. Cause of row 22 |
| 24 | CRASHED | instance | launcher, in all rank logs | TD120.2.1 | - | - | None directly. Reason for rows 16 and 21 |
| 25 | HANGED | instance | launcher, in all rank logs | TD120.2.1 | - | - | None directly. Reason for rows 17 and 21 |
| 26 | CALL_A_NOT_FOUND | call | rank of B | phase=after_run, the call has DUMPED in A, but has no record in B (RL80) | none; the case has no case-level status | settled | The case cannot pass |
| 27 | CALL_A_NOT_APPROPRIATE | call | rank of B | phase=replay, when the fidelity check of the call ends: the call is in the final replay list of B, but not in the list of A's calls, because on some rank of A it has no DUMPED record or has a CASE_CALLS_MISMATCH record (RL80, RL100) | FIDELITY_PASSED, FIDELITY_FAILED, FIDELITY_READ_FAILED, FIDELITY_EXCEPTION | settled | The case cannot pass (IB10.6) |

The last column says only what a status contributes. PM10-PM50 give the outcome of a case from all ranks of A and B and from the tolerance checks. "The case cannot pass" means failed (PM50), or error where PM20 applies. A record sequence that the table does not permit is a harness defect, and PM50 makes such a case fail.

**HLS20.** This document follows a convention: if a certain status X has _A or _B suffix, that only means that status X applies to a rank of instance A or B correspondingly. There are no distinct statuses X_A or X_B, there's only a status X and a rank of instance A or B on which it appears. It's always known to which instance a rank belongs, so instance specific statuses aren't generally needed. The A in CALL_A_NOT_FOUND (HLS17.26) and in CALL_A_NOT_APPROPRIATE (HLS17.27) is not this suffix and not an instance marker: both statuses appear only in the logs of B. CALL_A_NOT_FOUND says that a rank of B did not make a call that the rank of A dumped. CALL_A_NOT_APPROPRIATE says that a call of the final replay list of B cannot be replayed with A's inputs because on some rank of A it has no DUMPED record or has a CASE_CALLS_MISMATCH record.

**HLS30.** Status is written to the rank's log file immediately when it happens as `status=X` record (the record should have other fields providing additional information). In the rank's log, a `status=` record has one of three scopes. With `case=` and `call=`, the status applies to that call of that case. With `case=` and without `call=`, it applies to the case. Without `case=`, it applies to the instance (HLS15.3). A `call=` field without a `case=` field is an error. It's an error to have a `case=` field without `status=` or `pass=` fields ([requirements_PI.md](requirements_PI.md): PI30), or `case=` and `call=` fields without `status=`.

**HLS40.** When the harness processes data obtained from instances A and B, it loads individual case data
from each of the instances and by aggregating statuses from all ranks decides how it's going
to handle case testing. During that, rank statuses might trigger standard pytest
states: error (an exception is thrown from setup/teardown or fixture code),
failure (an exception is thrown from a test function), test skip or test pass. If an exception
is raised, its message contain all important information to explain the reason for that.

