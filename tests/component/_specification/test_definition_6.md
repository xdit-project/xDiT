# Test definition

See [test_definition.md](test_definition.md)

## 6. Deadlines

1. The default deadlines ([requirements_TD.md](requirements_TD.md): TD100):

   | Deadline | Field of `harness.Deadlines` | A | B |
   |---|---|---|---|
   | `phase=loading` ([requirements_RL.md](requirements_RL.md): RL50) | `loading` | 5 minutes | 10 minutes |
   | `phase=run` (RL60) | `run` | 10 minutes | 20 minutes |
   | `phase=after_run` (RL80) | `after_run` | 2 minutes | 2 minutes |
   | `phase=cleanup` (RL125) | `cleanup` | 2 minutes | 2 minutes |
   | Each call, from its starting status to its ending status (TD100.3) | `call` | 2 minutes | 4 minutes |
   | The time since the last record of the rank log, while no other deadline applies (TD100.4) | `since_last_record` | 5 minutes | 10 minutes |

2. `harness.Deadlines` is a frozen dataclass with the keyword-only fields of the table. Each field is a positive
   `datetime.timedelta`, or `None` (the default) for the default deadline of the instance.
3. The parameter `deadlines` of the configuration call gives the deadlines of A. `reference.deadlines` gives the
   deadlines of B. B does not take the values of A, because the defaults of B are different (TD100.2).
4. Checks during collection: the types, and positive values. In custom overrides, do not set `since_last_record`
   smaller than `call`, because during `phase=replay` ranks waiting at barriers after a failure status or at the end of
   `phase=replay` wait under `since_last_record` while peer ranks can still execute a call under `call`
   ([instance_a_7.md](instance_a_7.md): 7).
5. [processes.md](processes.md) describes how the launcher enforces the deadlines (TD110, RL70). The call
   deadlines include the file operations of the call. This is a limitation of version 1 (TD100.3).
