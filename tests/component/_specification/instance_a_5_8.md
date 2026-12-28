# Instance A and the rank program

See [instance_a.md](instance_a.md)

## 5. phase=run and the capture

See [instance_a_5.md](instance_a_5.md)

### 5.8 State after the run

1. After `runner.run()` returns, the capture gives phase=after_run and phase=replay:
   1. `unseen_cases: list[str]`: the unseen cases set, in the order of `cases` ([requirements_RL.md](requirements_RL.md): RL80);
   2. `call_to_case: dict[str, str]`: the call-to-case map, from the call identifier to the case identifier (RL60.1);
   3. `replay_list: list[str]`: the replay list (RL60.5, RL80);
   4. `dumped_paths(call_id) -> tuple[str, ...]`: a flat tuple of the absolute path strings of the files in the field
      `files=` of the DUMPED record of the call, that is `config_dir` ([instance_a_2_2.md](instance_a_2_2.md): 2.2.3) joined with each basename.
      `dumped_call_settled()` gets them ([instance_a_2_4.md](instance_a_2_4.md): 2.4).
2. No DUMPED call settles in phase=run ([requirements_HLS.md](requirements_HLS.md): HLS17.5, HLS17.20), so the rank does not call `dumped_call_settled()` in
   this phase.
3. Failed writes unlink newly created partial files ([instance_a_5_3.md](instance_a_5_3.md): 5.3.8, [instance_a_5_4.md](instance_a_5_4.md): 5.4.2). Any remaining files of a call without
   DUMPED (for example an inputs file whose call later raised CALL_EXCEPTION or failed RL60.4) stay until a fresh run
   deletes the configuration directory ([requirements_PI.md](requirements_PI.md): PI60.2.3). RL120 and [requirements_TD.md](requirements_TD.md): TD150 delete only the files of the DUMPED calls of B.
