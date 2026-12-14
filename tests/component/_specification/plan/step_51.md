# Step 51: xDiT changes (conditional, HL90)

Plan rules: [plan.md](../plan.md). Stage overview: [stage_3_rank_hardening.md](stage_3_rank_hardening.md).

1. **Type and goal.** `code`. Make the changes of the xDiT source code that a spike, a milestone or a step showed
   to be necessary for the configurations of [index.md](../index.md) section 2.2.3 (HL90). If no need exists, the
   step is closed with the result "not needed".
2. **Prerequisites.** Step 46 (gate: only the answer to Q51.1). Step 32 (gate: the answer to Q34.1 in Step 34).
   The records of Steps 03, 04, 31 and 41 in the facts database. For each change, the approval of the user (item
   6.3).
3. **Target files.**
   1. The files of `xDiT/xfuser/` that an approved change names. No file is known before the user decides.
   2. The tests of the change, in the test trees of xDiT that
      [SKILL.md](../../../../.github/skills/testing/SKILL.md) gives.
   3. The place that documents the change. [index.md](../index.md) section 2.2.4 points to
      [xdit_changes.md](../xdit_changes.md), which [plan.md](../plan.md) section 1.3 lists as outdated. The agent
      asks the user where the change is documented, and each edit of a document needs the approval of the user.
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) HL90, HL70, IB10.1.
   2. Up-to-date specification: [index.md](../index.md) sections 2.1, 2.2.3, 2.2.4 and 2.2.5.
   3. Handover notes: [spec_update.md](../../spec_update.md) (`instance_b.md`: 9, 15; `xdit_changes.md`: 6).
   4. Repository guidance: [AGENTS.md](../../../../AGENTS.md) of xDiT, with
      [SKILL.md](../../../../.github/skills/testing/SKILL.md) for a code change and
      `.github/skills/documentation/SKILL.md` for a change of documentation.
   5. Design basis: none.
5. **Answers to single-step questions.**
   1. Q51.1: not answered (asked in Step 46).
6. **Scope and key invariants.**
   1. Version 1 changes xDiT only where the configurations of [index.md](../index.md) section 2.2.3 need a change
      (HL90; [index.md](../index.md) section 2.2.4). The harness runs other models as they are and does not fix
      them ([index.md](../index.md) section 2.2.5). Where possible, a change is a refactor that makes a component
      testable, not a hack around hidden coupling (HL90).
   2. Candidates. The list decides nothing; the user decides each candidate (Q51.1):
      1. xDiT sets the global `torch.backends.cuda.matmul.allow_tf32 = True` during a forward pass of one component
         and restores it afterwards. In B, this breaks the full fp32 matrix precision of IB10.1 for that component
         ([spec_update.md](../../spec_update.md) `instance_b.md`: 15, an open question for the user). Q34.1
         (Step 32) asks the user what B does. This step holds the change only if that answer needs a change of
         xDiT;
      2. B keeps `gemm_config` and the advanced precision targets while it sets `gemm_quantization` to `none`
         ([spec_update.md](../../spec_update.md) `instance_b.md`: 9);
      3. a fact of Step 03 or of Step 31: the interception, the dump or the replay of a component of the
         configurations needs a change of xDiT;
      4. a fact of Step 04 or of Step 41: B does not build or does not run with the vendor packages blocked and the
         default backends, or its casts or its memory need a change of xDiT;
      5. a need that a code step or a test step reported to the user.
   3. For each candidate, the agent reports to the user: the evidence, the smallest change that solves the problem,
      the alternative without a change of xDiT (a limitation that Step 84 documents, HL70), and all effects of the
      change on the requirements, the specification, the plan and the code that exists. The agent changes xDiT only
      after the user approves that change.
   4. Not a candidate: the steps of `main()` of `xfuser/cli.py` stay in `main()` in version 1, and the launcher
      copies their order ([spec_update.md](../../spec_update.md) `xdit_changes.md`: 6).
   5. If the user approves no change, the step is closed with "not needed", and the result names each candidate and
      the decision of the user for it.
   6. A need that shows after this step is closed, for example in Step 61 or in Step 83, follows
      [plan.md](../plan.md) section 3.5.4: the agent stops and asks the user.
   7. Not in this step: a change of the harness that takes the place of a change of xDiT; it belongs to the step
      that owns the code, after the decision of the user.
7. **Estimated production code lines.** 0 if the step is closed with "not needed". Otherwise the agent gives the
   estimate with each change that it proposes; a change above about 150 lines ([plan.md](../plan.md) section 2.7)
   is a reason to ask the user for a split.
8. **Required tests.**
   1. For each approved change: the tests that [SKILL.md](../../../../.github/skills/testing/SKILL.md) requires for
      the changed code, at the lowest stable API boundary that proves the behavior.
   2. The check that showed the need runs again and passes. If that check is a spike or a milestone on the real
      model, [plan.md](../plan.md) section 3.5.1 applies: the agent asks the user for the permission for
      `/opt/brr/brr run --gpus 8 -- ...` each time.
   3. The tests of the harness that the change can affect pass.
9. **Verification command and reviewer checklist.**
   1. Command: the selectors of [SKILL.md](../../../../.github/skills/testing/SKILL.md) for the changed code, for
      example `python -m pytest tests/unit -m "not accelerator"` in `xDiT/`, and the command of the check of item
      8.2.
   2. Checklist:
      1. each change has an approval of the user and serves a configuration of [index.md](../index.md) section
         2.2.3;
      2. no change is larger than the approved one;
      3. the documentation of the change is at the place that the user named;
      4. if the step is closed with "not needed", the result lists each candidate with the decision of the user.
