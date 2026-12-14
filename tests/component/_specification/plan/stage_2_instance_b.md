# Stage 2: path to milestone M2 (instance B)

Plan rules: [plan.md](../plan.md). Step tracker: [tracker.md](tracker.md). This stage holds Steps 32-41; each step is in its own file `step_NN.md`. The stage adds the work of B to the rank program:
the layer-3 settings of B, `InstanceB` with its process setup, its weight cast, its RL80 and RL120 hooks and its cast
of the inputs of A, and the shared reader of the rank logs. The stage ends with milestone M2: B runs on Wan2.2 after a
complete run of A, with torchrun started directly. The stage does not implement the IB80 support checks (Step 43),
the handling of FD30.5 and the warnings of FD30.4 (Step 44), the dtype audit of IB30 (Step 45), and the launcher
(Stage 4).
