# Stage 7: pytest integration

Plan rules: [plan.md](../plan.md). Step tracker: [tracker.md](tracker.md). This stage holds Steps 73-79; each step is in its own file `step_NN.md`. Step 73 is the gate for the single-step questions of
the stage; the shared entities of the stage are in Step 62
([step_62.md](step_62.md)). Steps 74-77 build the pytest part of the harness: the
plugin with the options and the session fixture, the console output and the case selection, the configuration
fixture that runs the launchers of A and B, and the case fixture with `test_c`. Steps 78 and 79 test the whole pytest
part with `pytester` and the fake runner on CPU. At the end of the stage, one pytest session runs A and B of each
selected configuration through the launcher with live output and gives each case its outcome from the rank logs.
