# Instance A and the rank program

The rank program is the program that each rank of A and of B runs. This document describes the rank program and
instance A. B runs the same program, with its own steps at the extension points of [instance_a_2_4.md](instance_a_2_4.md): 2.4.
[instance_b_new.md](instance_b_new.md) describes the settings of B and the steps that only B needs.

## 1. Profile of A

See [instance_a_1.md](instance_a_1.md)

## 2. The rank program

### 2.1 Overview

See [instance_a_2_1.md](instance_a_2_1.md)

### 2.2 Rank input and environment

See [instance_a_2_2.md](instance_a_2_2.md)

### 2.3 Modules

See [instance_a_2_3.md](instance_a_2_3.md)

### 2.4 Extension points

See [instance_a_2_4.md](instance_a_2_4.md)

### 2.5 Writer of the rank log

See [instance_a_2_5.md](instance_a_2_5.md)

### 2.6 Start, records and end

See [instance_a_2_6.md](instance_a_2_6.md)

### 2.7 End of the rank, exceptions and exit codes

See [instance_a_2_7.md](instance_a_2_7.md)

### 2.8 Device and CPU mode

See [instance_a_2_8.md](instance_a_2_8.md)

## 3. phase=initialization

See [instance_a_3.md](instance_a_3.md)

### 3.1 Process setup

See [instance_a_3_1.md](instance_a_3_1.md)

### 3.2 Flags and parse

See [instance_a_3_2.md](instance_a_3_2.md)

### 3.3 Build of the runner

See [instance_a_3_3.md](instance_a_3_3.md)

### 3.4 Support check

See [instance_a_3_4.md](instance_a_3_4.md)

## 4. phase=loading

See [instance_a_4.md](instance_a_4.md)

## 5. phase=run and the capture

See [instance_a_5.md](instance_a_5.md)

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

### 5.6 Synchronizations of the device ([requirements_RL.md](requirements_RL.md): RL65)

See [instance_a_5_6.md](instance_a_5_6.md)

### 5.7 `duration_excluded` (RL70)

See [instance_a_5_7.md](instance_a_5_7.md)

### 5.8 State after the run

See [instance_a_5_8.md](instance_a_5_8.md)

## 6. phase=after_run

See [instance_a_6.md](instance_a_6.md)

### 6.1 Steps of the phase

See [instance_a_6_1.md](instance_a_6_1.md)

### 6.2 Comparison of the replay lists

See [instance_a_6_2.md](instance_a_6_2.md)

### 6.3 CASE_CALLS_MISMATCH records

See [instance_a_6_3.md](instance_a_6_3.md)

### 6.4 Variant of B

See [instance_a_6_4.md](instance_a_6_4.md)

### 6.5 Limitations

See [instance_a_6_5.md](instance_a_6_5.md)

## 7. phase=replay

See [instance_a_7.md](instance_a_7.md)

### 7.1 Steps of the phase

See [instance_a_7_1.md](instance_a_7_1.md)

### 7.2 Procedure for one call

See [instance_a_7_2.md](instance_a_7_2.md)

### 7.3 Failures and the lock step

See [instance_a_7_3.md](instance_a_7_3.md)

### 7.4 Reads of the data files

See [instance_a_7_4.md](instance_a_7_4.md)

### 7.5 Alignment check ([requirements_FD.md](requirements_FD.md): FD30.4)

See [instance_a_7_5.md](instance_a_7_5.md)

### 7.6 Random-number states

See [instance_a_7_6.md](instance_a_7_6.md)

### 7.7 Comparison of the outputs

See [instance_a_7_7.md](instance_a_7_7.md)

### 7.8 Limitations

See [instance_a_7_8.md](instance_a_7_8.md)

## 8. phase=cleanup and the end of the rank

See [instance_a_8.md](instance_a_8.md)

## 9. The outputs that the test compares

See [instance_a_9.md](instance_a_9.md)

## 10. Statuses that a rank writes

See [instance_a_10.md](instance_a_10.md)
