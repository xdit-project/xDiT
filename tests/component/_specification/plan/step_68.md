# Step 68: Status-permutation tests

Plan rules: [plan.md](../plan.md). Stage overview: [stage_6_statuses_checks_metrics.md](stage_6_statuses_checks_metrics.md).

1. **Type and goal.** `test`. The step adds the tests of HL140 ([requirements_HL.md](../requirements_HL.md)) for the permutations of the logged statuses: for
   each permutation, the result of the outcome resolver is the expected one.
2. **Prerequisites.** Steps 37, 66 and 67. Gates: Step 46 (E46.2, E46.3), Step 62 (E62.10, for item: 6.3.8) and
   Step 65 (E65.1, E65.7; Q68.1).
3. **Target files.**
   1. `<harness tests>/test_status_permutations.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: HL120, HL140, HLS15-HLS17 ([requirements_HLS.md](../requirements_HLS.md)), HLS30, IA50 ([requirements_IA.md](../requirements_IA.md)), IA60, IB10.6 ([requirements_IB.md](../requirements_IB.md)),
      TD120 ([requirements_TD.md](../requirements_TD.md)), RL125 ([requirements_RL.md](../requirements_RL.md)), PI30 ([requirements_PI.md](../requirements_PI.md)), PM10-PM50 ([requirements_PM.md](../requirements_PM.md)), PM80-PM95.
   2. Up-to-date specification: [instance_a_10.md](../instance_a_10.md): 10.
   3. Handover notes: [su_harness_tests_new_file.md](../../su_harness_tests_new_file.md): 2, 20.
   4. Testing skill: it does not apply ([index.md](../index.md): 1.4).
   5. Entities: E46.2 and E46.3 (Step 46, [step_46.md](step_46.md)); E62.10 (Step
      62); E65.1 and E65.7 (Step 65).
5. **Answers to single-step questions.**
   1. Q68.1: not answered (asked in Step 65).
6. **Scope and key invariants.**
   1. **Oracle.** The expected result of each permutation, the limits of the space and the way a test makes the
      rank logs come from the definition that the location table of Step 46 records for E46.3. A test does not
      compute its expected result with code of Steps 66 and 67 or with a copy of their logic.
   2. **Level.** The tests put rank logs in the record format of gate Step 13 into a temporary configuration
      directory and call the aggregate of Step 66 and the resolver of Step 67. Step 77 connects each resolver result
      to a pytest outcome, and Steps 78 and 79 test that connection. The definition at the location of E46.3 says
      if a part of the permutations runs through a pytest session and which of Steps 78 and 79 holds that part
      (Q68.1); that part is not in this step.
   3. **Space of the permutations**, from the sources. HL140 names the permutations that "could appear in rank log
      files", so the space is what HLS17 and TD120 permit, with a sample of what they do not permit:
      1. the status sequences of one call on one rank that HLS17 permits (rows 1-17, 20, 26 and 27), in A and in B,
         each with each status of the sequence as the last status;
      2. the case-level statuses (rows 18, 19, 21 and 22), in A and in B;
      3. the instance-level statuses (rows 23-25) with the records that TD120 derives from them, and the
         instance-level CRASHED and HANGED of phase=cleanup without a derived record (RL125);
      4. the place of a sequence across the ranks: on one rank, with each rank in turn, while the other ranks have
         the passing sequence (HL140: "random rank"); on all ranks; a rank log that does not exist; an instance
         without records (HL120);
      5. the place across the instances: a call that only A has, and a call that only B has (IB10.6, PM40.4);
      6. the fidelity check override flags of A and of B, for each sequence with FIDELITY_FAILED (IA50, IA60, PM80);
      7. the `pass=true` records: none, all ranks, some ranks, in a fresh run and in a rerun (PI30, PM30.2, PM40.3);
      8. a nonzero exit of the launcher of A and of the launcher of B (PM10.1), only if the resolver holds
         this rule (E62.10; [step_67.md](step_67.md): 6.3.1). If the configuration fixture holds it, the tests of Steps 76 and 79
         cover it;
      9. `warnings=` texts on the records (PM90), and the record `audit_issues=` on one or more ranks of B (PM95);
      10. sequences that HLS17 does not permit (PM40.1). Step 66 tests each such transition; this step needs only
          the check that a violation reaches the failure reasons.

      The limits (the number of ranks, calls and cases, and the combination of the items) are those of E46.3. If
      the definition of E46.3 leaves out an item of this list, the agent tells the user before it writes the tests.
   4. The tests assert the decision, the texts (E65.1) and the list of the failure reasons, not only the kind of
      the decision.
   5. The tests run on CPU and start no process (HL140).
7. **Estimated production code lines.** 0 (test code only).
8. **Required tests.** The tests of item: 6.3, within the limits of E46.3.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_status_permutations.py`, started as the packaging of Step 01
      defines.
   2. Checklist: the expected results come from the oracle of E46.3; the sequences come from HLS17 and not from the
      data of Step 66; each item of item: 6.3 has tests or a recorded limit of E46.3; no test imports torch or starts a
      process.
