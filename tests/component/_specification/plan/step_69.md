# Step 69: Metric computation, NaN and Inf guards, and the TM20 difference

Plan rules: [plan.md](../plan.md). Stage overview: [stage_6_statuses_checks_metrics.md](stage_6_statuses_checks_metrics.md).

1. **Type and goal.** `code`. The step adds the comparison of the outputs of one call on one rank: the check of the
   output names (TM20 ([requirements_TM.md](../requirements_TM.md))), the structure (TM35), the metrics in float64 (TM10, TM30), the NaN and Inf guards (HL150 ([requirements_HL.md](../requirements_HL.md)),
   TM35) and the tolerance checks.
2. **Prerequisites.** Step 63 (`harness.Tolerance`). Gate: Step 65 (E65.1, E65.2, E65.6, E65.7; Q69.1).
3. **Target files.**
   1. `xDiT/tests/component/harness/checks.py` (suggested).
   2. `<harness tests>/test_checks_metrics.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: HL150, TM10, TM20, TM30, TM35, TM40, TM50, PM40.5 ([requirements_PM.md](../requirements_PM.md)),
      PM40.6, PM50, PM60.
   2. Up-to-date specification: [test_definition.md](../test_definition.md) sections 5.1 and 5.2;
      [instance_a.md](../instance_a.md) sections 5.4.1, 7.4.2 and 9.
   3. Facts: [save-compare-type-pitfalls.md](../_facts/save-compare-type-pitfalls.md).
   4. Handover notes: [spec_update.md](../../spec_update.md) (`checks.md`: 6, 9, 10, 11, 12; `files.md`: 9).
   5. Entities: E65.1, E65.2, E65.6 and E65.7 (Step 65).
5. **Answers to single-step questions.**
   1. Q69.1: not answered (asked in Step 65).
6. **Scope and key invariants.**
   1. **Inputs.** Two mappings from the output names of TM40 to the leaves, as `read_outputs()` returns them for
      A and for B ([instance_a.md](../instance_a.md) sections 7.4.2 and 9), and the mapping from the output names to
      the `harness.Tolerance` values of the case ([test_definition.md](../test_definition.md) section 5.1.1). The
      step reads no file.
   2. **Names** (TM20). For A and for B: the outputs without a configured name and the configured names without
      an output. The check covers each output, also an output that is not a tensor
      ([test_definition.md](../test_definition.md) section 5.1.2; [spec_update.md](../../spec_update.md)
      `checks.md`: 6).
   3. **Structure** (TM35). The sets of the output names of A and of B are equal. The structure is the set of the
      names; the mappings keep no container types ([spec_update.md](../../spec_update.md) `checks.md`: 12).
   4. **Leaves** ([test_definition.md](../test_definition.md) section 5.1.6). For each name that A, B and the
      configuration have:
      1. a tensor or a `float`: both values go to float64 on the CPU (TM30); the step checks A and B for NaN and
         Inf, each on its own (TM35, HL150); it computes the maximum absolute deviation, the relative L2 deviation
         relative to B (0 for 0/0, Inf for another zero denominator; TM10.2) and the cosine similarity, which has no
         check (TM10); a `float` is a 0-dimensional floating-point tensor (TM10);
      2. the tolerance checks: a metric passes only if `metric < tolerance`. The code uses this comparison and no
         negated one, so a NaN metric fails. A tolerance of 0 never passes, and the step does not reject it
         ([test_definition.md](../test_definition.md) section 5.1.4; [spec_update.md](../../spec_update.md)
         `checks.md`: 10). `abs` is the tolerance of the maximum absolute deviation and `rel` that of the relative L2
         deviation ([test_definition.md](../test_definition.md) section 5.1.3);
      3. an `int`, a `bool`, a `str` or `None`: the values must be equal, and the `Tolerance` of the output is not
         used (TM10; [test_definition.md](../test_definition.md) section 5.1.6.2).
   5. A mismatch of the names or of the structure does not stop the comparison of the other outputs (PM50, PM60).
      The outputs that the configuration does not name follow the answer of Q69.1.
   6. The edge cases follow E65.6. The metric names follow E65.2, the texts E65.1, and the result type E65.7.
   7. **Limits of the step.** The step uses no `pytest-check`, reads no file and writes no metrics file: Step 71
      does. One `Tolerance` applies to all ranks and calls, and the caller calls this step for each rank and call
      ([test_definition.md](../test_definition.md) section 5.1.5).
7. **Estimated production code lines.** About 130.
8. **Required tests.** The expected metric values are literal numbers that a person computed, not the output of a
   second implementation of the formulas.
   1. The three metrics for small tensors; the relative L2 deviation for 0/0 (0) and for a zero norm of B with a
      difference (Inf); a `float` leaf as a 0-dimensional tensor.
   2. The comparison with the tolerance: a metric equal to its tolerance fails; a tolerance of 0 with a metric of 0
      fails; a NaN metric fails.
   3. A NaN and an Inf in A only and in B only.
   4. `int`, `bool`, `str` and `None` leaves: equal and not equal.
   5. TM20: an output without a name and a name without an output, for a tensor output and for another output, in
      A and in B; different name sets of A and B while the common outputs are still compared.
   6. One test for each point of E65.6.1 and for the answer of Q69.1.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_checks_metrics.py`, started as the packaging of Step 01
      defines.
   2. Checklist: `metric < tolerance` everywhere and no negated comparison; float64 on the CPU; no tolerance of 0 is
      rejected; the names of the metrics follow E65.2; each edge case of E65.6 follows its definition; the module
      reads no file.
