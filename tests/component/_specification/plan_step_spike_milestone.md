# xDiT component test harness: implementation plan

This file only clarifies item 3.5, see the full [plan.md](plan.md) for anything else.

### 3.5 Spikes and milestones

Read [plant_step_spike_milestone.md](plant_step_spike_milestone.md) only if you're implementing `spike` or `milestone` step.

1. Each run on the real model uses `/opt/brr/brr run --gpus 8 -- ...`.
2. Each run command has a plain timeout. Before Step 61 no launcher enforces the deadlines; in Steps 61 and 83 the
   timeout bounds the launcher under test and the pytest process.
3. Record reusable results in the facts database ([_facts/](_facts/)) according to [_facts/_rules.md](_facts/_rules.md). An agent may add a new fact file, its optional code appendix, its section in one existing [_facts/topics/](_facts/topics/) page and its cue in `_facts/index.md`. It may also revise what it added in the same conversation. These additions and revisions need no approval and are exempt from document protection and the step's modification plan. All other changes to the facts database go through the modification gate.
4. If a run shows that xDiT source code must change, the agent stops and asks the user (HL90). Step 51 holds the
   approved changes.
5. Milestones:
   1. **M1 (Step 31):** each rank of A dumps the calls, reads them back, replays them, and writes a fidelity status
      and `finished=true`.
   2. **M2 (Step 41):** each rank of B does the same, and also replays the inputs of A to REPLAYED.
   3. **M3 (Step 61):** the launcher runs A, then B.
   4. **M4 (Step 83):** the full pytest run of `test_c_wan22_i2v.py`.