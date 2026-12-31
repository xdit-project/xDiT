# Step 84: Limitations document ([requirements_HL.md](../requirements_HL.md): HL70) and documentation of the content identifiers ([requirements_TD.md](../requirements_TD.md): TD75.4)

Plan rules: [plan.md](../plan.md). Stage overview: [stage_8_wan22_and_closure.md](stage_8_wan22_and_closure.md).

1. **Type and goal.** `doc`. The step writes the document of the limitations of version 1 and of the accepted
   deviations (HL70), and it makes sure that the content identifiers of the data files are documented (TD75.4).
2. **Prerequisites.** Step 83. Gates: Step 17 (E17.1), Step 32 (only E32.4.2.4 and E32.5), Step 42 (E42.6),
   Step 52 (only E52.8.1.2) and Step 80 (Q84.1-Q84.4). The step reads the answers of Q34.1, Q51.1, Q56.2
   and Q74.1 in the steps that hold them (Steps 34, 51, 56 and 74).
3. **Target files.** The files of the answers of Q84.1, Q84.3 and Q84.4. Each modification of a document needs
   the explicit approval of the user ([AGENTS.md](../../AGENTS.md)).
4. **Authoritative references.**
   1. Requirements: HL70, TD75.4.
   2. Up-to-date specification: [index.md](../index.md): 2.1.3, 2.3; [files_new_3.md](../files_new_3.md): 3.1; [instance_a_2_3.md](../instance_a_2_3.md): 2.3, [instance_a_3_3.md](../instance_a_3_3.md): 3.3.4, [instance_a_6_5.md](../instance_a_6_5.md): 6.5, [instance_a_7_8.md](../instance_a_7_8.md): 7.8; [component_paths_5.md](../component_paths_5.md): 5.2.6;
      [known_limitations.md](../known_limitations.md) and [future_work/index_new.md](../future_work/index_new.md), the limitations and deviations that are already documented.
   3. Handover notes: [su_index.md](../../su_index.md): 2-3; [su_instance_b.md](../../su_instance_b.md): 6;
      [su_processes.md](../../su_processes.md): 20-21; [su_unsupported.md](../../su_unsupported.md): 11; [su_future_work_index.md](../../su_future_work_index.md): 7;
      [su_harness_tests_new_file.md](../../su_harness_tests_new_file.md): 1.
   4. Design basis: [prototype_changes.md](../prototype_changes.md): 3.
   5. Entities: E17.1 (Step 17), E32.4 and E32.5 (Step 32), E42.6 (Step 42), E52.8 (Step 52).
   6. Rules for documents: AGENTS.md, [_specification/AGENTS.md](../AGENTS.md).
5. **Answers to single-step questions.**
   1. Q84.1: not answered (asked in Step 80).
   2. Q84.2: not answered (asked in Step 80).
   3. Q84.3: not answered (asked in Step 80).
   4. Q84.4: not answered (asked in Step 80).
6. **Scope and key invariants.**
   1. **Limitations.** "A wrong report is acceptable as a documented limitation", and "A deviation from some
      requirements that a working test needs is permitted with a due documentation" (HL70). The document has an entry
      for each of these:
      1. the limitations of version 1 that index.md: 2.3 names: index.md: 2.3.1-2.3.11, and the
         requirements of index.md: 2.3.12 (HL15, HL50, TD100.3, [requirements_CP.md](../requirements_CP.md): CP80.5, [requirements_IB.md](../requirements_IB.md): IB15, IB30, [requirements_RL.md](../requirements_RL.md): RL10, RL70, RL75, RL80, RL100, [requirements_FD.md](../requirements_FD.md): FD30.3, FD30.5 and
         FD30.7);
      2. the limitations that the requirements state in other places: the paragraph "Limitation of version 1" of
         RL65, and pytest 7.0 or later ([requirements_PI.md](../requirements_PI.md): PI50);
      3. the limitations sections of the up-to-date specification: instance_a_6_5.md: 6.5, instance_a_7_8.md: 7.8, and component_paths_5.md: 5.2.6;
      4. the limitations that [spec_update.md](../../spec_update.md) asks to document: the 10-minute timeout of the
         NCCL process group (su_processes.md: 20), in the document that the location of E52.8 names, and the default
         port 29500 of `xdit`, with which two instances on one node at the same time collide (su_processes.md: 21);
      5. the limitations of the prototype that stay (prototype_changes.md: 3);
      6. each limitation that item 6 of a step of this plan names as a limitation that Step 84 documents. The step
         texts name these: a configuration whose unsupported setting comes only from the inside of a `gemm_config`
         file, or that xDiT itself rejects, can end as a crash and not as UNSUPPORTED (Step 43;
         instance_a_3_3.md: 3.3.4.3; su_unsupported.md: 11); in the replay, tensors of different dtypes or of different storages do not share memory (Step 44;
         FD30.5); the warnings of the dtype audit are not recorded, and only B produces them (Step 45; IB30;
         su_instance_b.md: 6). The entry for the audit refers to the rule at
         the location of E42.6;
      7. each wrong report and each deviation from a requirement that a step, a spike or a milestone found and that
         the user accepted: the facts that Steps 03, 04, 31, 41, 61 and 83 recorded; each candidate of Step 51 that
         the user closed as a limitation (Q51.1); and each answer of the user to a gate step that accepts a
         limitation. The step texts name these points: E32.4.2.4 (IB18 with the reference
         dtype `float16`; known_limitations.md: 70), Q34.1 (IB10.1 for the model VDN-H3; future_work/index_new.md: 4), E32.5 (IB10, IB40 and HL120 for an option inside a value; future_work/index_new.md: 7), Q56.2 (if its answer makes a point a responsibility of the user) and Q74.1 (if its answer
         gives the pytest version only documentation);
      8. the responsibilities of the user, if the answer of Q84.2 includes them.
   2. An entry states the limitation and refers to the requirement or the section that defines it. It holds no
      second definition of a rule. The document describes the current state only.
   3. **Content identifiers** (TD75.4: "consistent and documented"). The content identifiers are in
      `harness/data_files.py` (instance_a_2_3.md: 2.3). The step compares them with the
      definition of files_new_3.md: 3.1: the same strings, and for each
      identifier the content of its file. A second place of
      documentation follows the answer of Q84.3.
   4. **Document items without another owner.** The items of Q84.4, if its answer gives them to this step.
   5. **Limits of the step.** The step changes no code. If the code and a document disagree, the agent tells the
      user and asks which of the two changes (AGENTS.md).
7. **Estimated production code lines.** 0.
8. **Required tests.** None as code: a test that reads the text of a document tests source text, not behavior. The
   checks of item: 9 replace it.
9. **Verification command and reviewer checklist.**
   1. Command: none.
   2. Checklist: each item of item: 6.1.1-6.1.7 has an entry or a recorded decision of the user to leave it out; each
      entry cites its source; each content identifier of `harness/data_files.py` is in the documentation with the
      same string; each edit of a document has the approval of the user; the references follow the format of
      _specification/AGENTS.md.
