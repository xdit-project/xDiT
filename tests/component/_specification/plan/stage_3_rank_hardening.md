# Stage 3: hardening of the rank program

Plan rules: [plan.md](../plan.md). Step tracker: [tracker.md](tracker.md). This stage holds Steps 42-51; each step is in its own file `step_NN.md`. Stages 1 and 2 give the best-case path of the rank
program of A and B. Stage 3 adds the parts that this path leaves out: the support checks with the instance-level
UNSUPPORTED (RL40, TD200, IB80), the memory sharing that the data files cannot keep and the alignment warnings (FD30.5,
FD30.4), and the dtype audit of B (IB30). Then it tests the failure paths of the rank program on several ranks with the
fake runner (HL140), tests the data files on a GPU, and makes the xDiT changes that a spike, a milestone or a step
showed to be necessary (HL90). Step 42 is the specification gate of the support checks, and Step 46 is the specification
gate of the tests of the harness: its shared entities also serve the tests of Stage 4
([stage_4_launcher.md](stage_4_launcher.md)), Stage 6
([stage_6_statuses_checks_metrics.md](stage_6_statuses_checks_metrics.md)), Stage 7
([stage_7_pytest_integration.md](stage_7_pytest_integration.md)) and Stage 8
([stage_8_wan22_and_closure.md](stage_8_wan22_and_closure.md)). The launcher is not a part of this stage: each test that
needs ranks starts torchrun directly, as the tests of Steps 30 and 40 do.
