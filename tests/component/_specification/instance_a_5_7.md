# Instance A and the rank program

See [instance_a.md](instance_a.md)

## 5. phase=run and the capture

See [instance_a_5.md](instance_a_5.md)

### 5.7 `duration_excluded` ([requirements_RL.md](requirements_RL.md): RL70)

1. Only the saves run inside `excluded()` ([instance_a_2_5.md](instance_a_2_5.md): 2.5.4.3): the checks, the clones and the write of [instance_a_5_3.md](instance_a_5_3.md): 5.3, with
   the random-number states, and the walk and the write of [instance_a_5_4.md](instance_a_5_4.md): 5.4. Besides the synchronizations of [instance_a_5_6.md](instance_a_5_6.md): 5.6,
   all torch calls of the capture run inside these blocks.
2. These steps run outside `excluded()`:
   1. the records;
   2. the path checks, the installation of the interceptions and the interception records of [instance_a_5_1.md](instance_a_5_1.md): 5.1, which take
      little time compared to the pipeline;
   3. the synchronizations of instance_a_5_6.md: 5.6, because they wait for the device work of the pipeline (RL65, rationale).
3. Effects:
   1. The counter grows only when a block ends (instance_a_2_5.md: 2.5.4.3). Thus the deadline `run` still applies to a rank
      that hangs inside a block.
   2. ABOUT_TO_START comes before the save of the inputs (RL60), so the launcher sees the duration of this save only
      in the next record of the rank. Until then, it counts the save toward the deadline `run`. A long save near the
      end of this deadline can thus give HANGED. RL70 accepts such imprecise timing of the dumps in progress as a
      limitation of version 1.
