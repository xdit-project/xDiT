# Stage 6: statuses, checks, metrics

Plan rules: [plan.md](../plan.md). Step tracker: [tracker.md](tracker.md). This stage holds Steps 65-72; each step is in its own file `step_NN.md`. The stage delivers the code of the pytest part that
needs no fixture: the aggregate of the rank logs of one configuration with the HLS17 validator, the outcome resolver
(PM10-PM50, PM70-PM90), the metric computation (TM10-TM35), the metrics file writer (TM60, TM70), the check runner of
the test function (PM60) and the pass caching (PI30). The fixtures of Stage 7 call this code.
