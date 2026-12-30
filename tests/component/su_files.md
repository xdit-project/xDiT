# Handover for the specification update

See [spec_update.md](spec_update.md)

## files.md

Coverage: [requirements_FD.md](_specification/requirements_FD.md): FD10-FD40, [requirements_TD.md](_specification/requirements_TD.md): TD75, [requirements_RL.md](_specification/requirements_RL.md): RL10 (file names), [requirements_HLS.md](_specification/requirements_HLS.md): HLS30, [requirements_HL.md](_specification/requirements_HL.md): HL80, HL160, [requirements_PI.md](_specification/requirements_PI.md): PI20.2, PI30 (the records
and the deletion), PI60.2.3 (the deletion of the configuration directory), [requirements_TM.md](_specification/requirements_TM.md): TM60 and TM70 (the file and the record
format), [requirements_UC.md](_specification/requirements_UC.md): UC6.

1. [files.md](_specification/files.md): 1: `_data/`, `_metrics/` and `_locks/` next to the test module. PI20 and FD10: `--xdit_data_dir` and
   `--xdit_metrics_dir`, relative to `os.getcwd()`. There is no lock: FD10 says that no code prevents parallel
   sessions.
2. files.md: 2, 6: the requirements do not mention a marker file. Ask the user whether it stays.
3. files.md: 2-4: state files. Use the rank logs (RL10, HLS30). The data file names follow TD75, FD40 and Appendix A.
4. files.md: 5: fresh run and reuse run. Use PI60.2 and PI60.3.
5. (Empty.)
6. files.md: 8: the files that stay follow PI30, RL120 and TD150.
7. files.md: 9: one metrics file for each case at `<xdit_metrics_dir>/<configuration_name>/<F(case_id)>.jsonl`, with
   one record for each run of the test function that computed a metric value (TM60, TM70, PI20.2.2).
8. Use the terms of [index.md](_specification/index.md): 3 ("call identifier", "rerun", "rank log").
9. (Empty.)
10. (Empty.)
11. (Empty.)
12. (Empty.)
13. (Empty.)
14. (Empty.)
15. (Empty.)
16. (Empty.)
17. (Empty.)
18. (Empty.)
19. (Empty.)
20. (Empty.)
21. (Empty.)
