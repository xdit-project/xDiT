# Step 04: Spike B on Wan2.2

Plan rules: [plan.md](../plan.md). Stage overview: [stage_0_foundation_and_discovery.md](stage_0_foundation_and_discovery.md).

1. **Type and goal.** `spike`. This spike validates on the real model that the reference instance of IB10 can
   exist for the configuration: xDiT builds and runs with the vendor packages blocked (IB10.4), with the default
   attention backends (IB80) and with fp32 weights (IB10.1, IB20), and the dump of A can be replayed in it. It
   gives facts to the gate steps 23, 32, 42 and 46.
2. **Prerequisites.** Step 01: E01.4 is defined, and Q04.1-Q04.6 are answered. Step 03: its facts are recorded,
   and its dumps exist.
3. **What runs.**
   1. The script of Step 03, extended. The size limit of Step 03.3.1 applies to the script of both steps
      together.
   2. The configuration of Step 03.3.2, with these changes: the vendor packages are blocked, the attention
      backends are the defaults of B ([test_definition.md](../test_definition.md), sections 4.2 and 4.3), and
      the weights are fp32.
   3. The script builds and runs xDiT in this form, and it replays the dump of A that Step 03 wrote. The answers
      of item 8 fix the details.
4. **Permission and command rules.** The rules of Step 03.4 apply, with the limit of Q04.6.
5. **Questions to answer.** The spike is complete when it answers each question. A negative answer is also a
   result.
   1. Does B build and run? If it does not: which import, which check or which call fails?
   2. How much memory does each rank need? The memory that the fp32 weights need on each rank is not measured: an
      estimate of about 112 GB for the fp32 transformer weights of each rank is not verified.
   3. What do the casts give: the dtypes of the weights after the load and after the cast (IB20), and the result
      of the cast of the inputs of A (IB18)?
   4. Does the replay of the dump of A run in B, and what does it give?
6. **What to record and where.**
   1. Record the answers of item 5 as Step 03.6 says, with the answers to Q04.1-Q04.6 that the run used.
   2. These gate steps use the facts: Step 23 uses the load dtype and the cast of the weights (IB20) for E23.1.
      Step 32 uses the blocked packages for E32.2, the settings of B for E32.1, and the places of the weights for
      E32.7. Step 42 uses the result of the build and the run of B with the vendor packages blocked. Step 46 uses
      the facts for Q51.1.
   3. The memory of the ranks and the result of the build and the run are also evidence for M2 (Step 41).
7. **What to do on failure.** The rules of Step 03.7 apply. If B cannot build or run without a change of
   xDiT, stop and ask the user (HL90; [plan.md](../plan.md), section 3.5.4).
8. **Answers to single-step questions.**
   1. Q04.1: not answered (asked in Step 01).
   2. Q04.2: not answered (asked in Step 01).
   3. Q04.3: not answered (asked in Step 01).
   4. Q04.4: not answered (asked in Step 01).
   5. Q04.5: not answered (asked in Step 01).
   6. Q04.6: not answered (asked in Step 01).
