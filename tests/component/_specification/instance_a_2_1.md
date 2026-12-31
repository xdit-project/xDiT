# Instance A and the rank program

See [instance_a.md](instance_a.md)

## 2. The rank program

See instance_a.md

### 2.1 Overview

1. The launcher starts the ranks of an instance with torchrun. Each rank runs the module `harness.instance_rank` with
   one command-line argument, the rank input ([instance_a_2_2.md](instance_a_2_2.md): 2.2). [processes_new.md](processes_new.md): 1 describes the command. The
   rank input holds the runner flags: the command-line flags of the instance without the torchrun options
   ([index.md](index.md): 3.2.10).
2. A rank goes through these phases in this order. All ranks take part in each phase ([requirements_RL.md](requirements_RL.md): RL10). A rank that ends early
   ends the instance ([instance_a_2_7.md](instance_a_2_7.md): 2.7.4). Each phase starts with the record `phase=<name>` (RL20).

   | Phase | Requirements | What the rank does | Section | Deadline |
   |---|---|---|---|---|
   | before the first `phase=` record | RL10, RL30 | creates its rank log, writes `started=true` and, with a custom runner factory, `runner_factory=<value>`, and makes the object of the extension points | 2.6 | `since_last_record` |
   | initialization | RL40, [requirements_TD.md](requirements_TD.md): TD50, TD200, [requirements_HL.md](requirements_HL.md): HL120, [requirements_IB.md](requirements_IB.md): IB80 | runs `process_setup()`, parses the runner flags, runs the pre-build support check, builds the xDiT runner, runs the post-build support check | 3 | `since_last_record` |
   | loading | RL50, HL20, IB20 | loads the model, checks rank/world size, decides CPU mode, runs `after_load()` | 4 | `loading` |
   | run | RL60, RL65, RL70, RL75 | runs the pipeline once and captures the calls of the cases; then waits in the barrier of [instance_a_6.md](instance_a_6.md): 6 | 5, 6 | `run`, and `call` for each call |
   | after_run | RL80 | gives NOT_REACHED, compares the replay lists, and waits in the barrier of [instance_a_6_1.md](instance_a_6_1.md): 6.1.8 before phase=replay | 6 | `after_run` |
   | replay | RL75, RL90, RL100 | runs the fidelity checks, and in B the replays of the inputs of A; then waits in the barrier of [instance_a_8.md](instance_a_8.md): 8.1 | 7, 8 | `call` for each call, and `since_last_record` between the calls and in the barrier |
   | cleanup | RL125 | releases the resources of the xDiT runner | 8 | `cleanup` |
   | after `finished=true` | RL130 | exits | 8 | `since_last_record` |

   A name in the last column is a field of `harness.Deadlines` ([test_definition_6.md](test_definition_6.md): 6),
   which gives the deadlines of TD100.1-TD100.4. A phase deadline ends at the next `phase=` record or at
   `finished=true` (TD100).
3. **Differences from `main()` of the xDiT runner** ([runner.py:196-214](../../../xfuser/runner.py#L196-L214)). In the
   shared runner lifecycle, the rank calls the same functions of the xDiT runner in the same order, with these
   differences:
   1. It parses the runner flags of the rank input, not `sys.argv` ([instance_a_3_2.md](instance_a_3_2.md): 3.2), and can substitute a fake runner via
      `XDITTEST_RUNNER_FACTORY` (instance_a_2_2.md: 2.2.6).
   2. It writes the runner flags into its rank log before the parse (instance_a_3_2.md: 3.2).
   3. It runs the pre-build support check after the parse, builds the runner in phase=initialization, runs the
      post-build support check, and ends with the instance-level UNSUPPORTED if either check finds a reason ([instance_a_3_3.md](instance_a_3_3.md): 3.3, [instance_a_3_4.md](instance_a_3_4.md): 3.4).
   4. It loads the model in phase=loading, verifies `torch.distributed` rank and world size, decides CPU mode, and
      runs the extension points of B (`process_setup()`, `after_load()`, `model_execution_context()`, and the RL80/RL100
      hooks; [instance_a_2_4.md](instance_a_2_4.md): 2.4, [instance_a_4.md](instance_a_4.md): 4).
   5. It never calls `profile()`. A configuration with `profile` is UNSUPPORTED (TD200, instance_a_3_4.md: 3.4).
   6. It calls `run()` once in phase=run ([instance_a_5.md](instance_a_5.md): 5) and calls no saver (`save()`,
      [runner.py:166-193](../../../xfuser/runner.py#L166-L193)). Thus the harness needs no `--output-directory`
      ([test_definition_3_1.md](test_definition_3_1.md): 3.1.6.3).
   7. The barrier of instance_a_6.md: 6, phase=after_run (with its ending barrier), phase=replay and the barrier of instance_a_8.md: 8.1
      come between `run()` and `cleanup()`.
   8. It ends the process with `os._exit()` (instance_a_2_7.md: 2.7).

   Like `main()` ([runner.py:217-219](../../../xfuser/runner.py#L217-L219)), the rank runs inside
   `torch.inference_mode()` ([instance_a_2_6.md](instance_a_2_6.md): 2.6.1.4).
