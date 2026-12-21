# Instance A and the rank program

See [instance_a.md](instance_a.md)

## 5. phase=run and the capture

The rank writes `phase=run` with `start_phase("run")` ([requirements_RL.md](requirements_RL.md): RL20). The deadlines are `run` ([requirements_TD.md](requirements_TD.md): TD100.1, TD100.2) and `call`
for each call (TD100.3). Then `run_phase()` of `harness/capture.py` does the steps of [instance_a_5_1.md](instance_a_5_1.md): 5.1.

### 5.1 Steps of the phase

See [instance_a_5_1.md](instance_a_5_1.md)

### 5.2 Capture

See [instance_a_5_2.md](instance_a_5_2.md)

### 5.3 Save of the inputs

See [instance_a_5_3.md](instance_a_5_3.md)

### 5.4 Save of the outputs

See [instance_a_5_4.md](instance_a_5_4.md)

### 5.5 UNSUPPORTED and CALL_EXCEPTION

See [instance_a_5_5.md](instance_a_5_5.md)

### 5.6 Synchronizations of the device (RL65)

See [instance_a_5_6.md](instance_a_5_6.md)

### 5.7 `duration_excluded` (RL70)

See [instance_a_5_7.md](instance_a_5_7.md)

### 5.8 State after the run

See [instance_a_5_8.md](instance_a_5_8.md)
