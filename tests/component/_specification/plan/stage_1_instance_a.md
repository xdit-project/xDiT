# Stage 1: path to milestone M1

Plan rules: [plan.md](../plan.md). Step tracker: [tracker.md](tracker.md). This stage holds Steps 13-31; each step is in its own file `step_NN.md`. The stage builds the rank program of instance A for
the best case: the rank input, the rank-log writer, the device helpers, the data files, the runner adapter, a minimal
fake runner, the phases and the rank entrypoint. It reaches milestone M1 (Step 31): on the configuration
`wan2_2.default.gfx950` with 5 steps and 8 GPUs, with torchrun started directly, without the launcher and without
pytest, each rank of A dumps the calls of the cases, reads them back, replays them, and writes a fidelity status and
`finished=true`. Stage 3 adds the parts that the best case does not need (the support checks, FD30.4 and FD30.5).
