# Instance A and the rank program

See [instance_a.md](instance_a.md)

## 2. The rank program

See instance_a.md

### 2.6 Start, records and end

1. **Order.** `main()` of `instance_rank.py` does these steps:
   1. It validates `sys.argv`, reads the rank input with `RankInput.from_json()`, validates `LOCAL_RANK` and
      `LOCAL_WORLD_SIZE`, and reads `XDITTEST_RUNNER_FACTORY` as `os.environ.get("XDITTEST_RUNNER_FACTORY")` ([instance_a_2_2.md](instance_a_2_2.md): 2.2).
   2. It creates its rank log ([instance_a_2_5.md](instance_a_2_5.md): 2.5) and writes `started=true world_size=<W> timestamp=<T> since_start=0.0` with `write_started()` (instance_a_2_5.md: 2.5.2), where W is
      `int(LOCAL_WORLD_SIZE)` ([requirements_RL.md](requirements_RL.md): RL30).
   3. If `XDITTEST_RUNNER_FACTORY` is present in `os.environ`, it writes `runner_factory=<value>`, and rank 0
      (`int(LOCAL_RANK) == 0`) prints a warning to stderr (instance_a_2_2.md: 2.2.6.4). Then, with or without this variable, `main()` makes the object of
      the extension points ([instance_a_2_4.md](instance_a_2_4.md): 2.4.1). Reason for this place: the rank log exists, so
      an exception of the constructor, for example for an invalid `reference` in B, gets the record `exception=`
      ([instance_a_2_7.md](instance_a_2_7.md): 2.7.2).
   4. It runs phase=initialization ([instance_a_3.md](instance_a_3.md): 3). `process_setup()` is the first step of this phase. Directly after
      `process_setup()`, the rank enters `torch.inference_mode()`, as `main()` of the xDiT runner runs inside it
      ([runner.py:217-219](../../../xfuser/runner.py#L217-L219)). The block stays until the rank ends, so the pipeline
      run, the replays with the reads and the casts of RL100.2, and the cleanup run inside it (RL90). Reason: `run()` of the model also runs under
      `torch.inference_mode()`
      ([base_model.py:1434-1435](../../../xfuser/model_executor/models/runner_models/base_model.py#L1434-L1435)), so
      the replays run in the autograd mode in which `run()` starts the pipeline. Code inside `run()` can still change
      the mode around a call, and the rank does not restore such a change in the replay.
   5. It runs phase=loading, phase=run, phase=after_run, phase=replay and phase=cleanup ([instance_a_4.md](instance_a_4.md): 4, [instance_a_5.md](instance_a_5.md): 5, [instance_a_6.md](instance_a_6.md): 6, [instance_a_7.md](instance_a_7.md): 7, [instance_a_8.md](instance_a_8.md): 8).
   6. It writes `finished=true` (RL130), and `main()` returns 0 (instance_a_2_7.md: 2.7, instance_a_8.md: 8).
2. **Records of instance_a.md: 2, instance_a_3.md: 3, instance_a_4.md: 4, instance_a_8.md: 8.** [files_new_2.md](files_new_2.md): 2 defines the encoding, the keys and the JSON types of the fields.

   | Record | When | Requirement |
   |---|---|---|
   | `started=true world_size=<W> timestamp=<T> since_start=0.0` | The first record. | RL10, RL30 |
   | `runner_factory=<value>` | After `started=true`, only with `XDITTEST_RUNNER_FACTORY` (instance_a_2_2.md: 2.2.6). | [requirements_HL.md](requirements_HL.md): HL80 |
   | `phase=<name>` | The start of each phase, written by `start_phase()` (instance_a_2_5.md: 2.5). | RL20 |
   | `flags=<list of str>` | Before the parse ([instance_a_3_2.md](instance_a_3_2.md): 3.2). | HL80 |
   | `status=UNSUPPORTED reason=<reasons>` | After the pre-build or post-build support check, if it found a reason ([instance_a_3_4.md](instance_a_3_4.md): 3.4). | RL40, [requirements_TD.md](requirements_TD.md): TD200, [requirements_IB.md](requirements_IB.md): IB80 |
   | `exception=<type>: <message> traceback=<text>` | An exception ends the rank (instance_a_2_7.md: 2.7). The value is only `<type>` if `str()` of the exception raises, and `traceback=` is absent if its format failed (instance_a_2_7.md: 2.7.2.1). | HL80, [requirements_IA.md](requirements_IA.md): IA80 |
   | `finished=true` | After phase=cleanup (instance_a_8.md: 8). | RL130 |
