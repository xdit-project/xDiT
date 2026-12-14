# Stage 4: launcher

Plan rules: [plan.md](../plan.md). Step tracker: [tracker.md](tracker.md). This stage holds Steps 52-61; each step is in its own file `step_NN.md`. The stage builds the launcher of an instance: the
PTY runner with its supervisor, the checks and the environment before torchrun starts, the enforcement of the
deadlines, and the processing of the rank logs after the instance ends. The stage reaches milestone M3: the launcher
runs instance A and then instance B of `wan2_2.default.gfx950` on the real model. The stage uses the rank program of
Stages 1-3 only in the tests of Steps 59 and 60 and in M3. The pytest code that starts the launcher is in Step 76.
