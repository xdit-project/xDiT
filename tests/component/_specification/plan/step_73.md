# Step 73: Specification gate: single-step questions of the pytest integration

Plan rules: [plan.md](../plan.md). Stage overview: [stage_7_pytest_integration.md](stage_7_pytest_integration.md).

1. **Type and goal.** `gate`. The step contains no coding. It gets the answers to the single-step questions of Steps
   74-79.
2. **Prerequisites.** Step 62 (Q74.2 and Q76.2 build on E62.2, E62.9 and E62.10). The step needs no code step.
3. **Shared entities.** This step defines none. Steps 74-79 use these entities of other gate steps:
   1. Step 62: E62.1-E62.10;
   2. Step 01: E01.1, E01.2, E01.3, E01.5;
   3. Step 17: E17.8;
   4. Step 32: E32.1, E32.3, E32.5, E32.6;
   5. Step 36: E36.3, E36.5;
   6. Step 46: E46.1, E46.2, E46.3, E46.4, E46.5;
   7. Step 52: E52.1, E52.2, E52.3, E52.4, E52.6, E52.7;
   8. Step 65: E65.1, E65.3, E65.7, E65.8, E65.10.

   If the agent that runs this step finds a point that more than one step uses and that no location table covers, it
   shows the point to the user as an entity for Step 62 and stops (item: 5.3).
4. **Single-step questions.**
   1. Step 74:
      1. **Q74.1.** What does the harness do about the pytest version: a check in the plugin (with which message and
         which minimum), a declared dependency, or only documentation (Step 84)? Evidence: PI50 says "The harness
         needs pytest 7.0 or later" and names no check. `console_writer()` uses the internal pytest function
         `CaptureManager.global_and_fixture_disabled()`, and the prototype ran only with pytest 9.0.3
         ([pytest_integration.md](../pytest_integration.md) section 6.2).
      2. **Q74.2.** What does the session fixture do when the path of a configuration directory in
         `--xdit_data_dir` exists and is a symbolic link or is not a directory? Evidence: PI60.2.3 says only "it
         deletes the directories ... with all their content". FD10 resolves the symbolic links of the two roots, not
         of their entries.
   2. Step 75: none.
   3. Step 76:
      1. **Q76.1.** What is the exact text of the header line before each launcher? Evidence: the design basis fixes
         only what the line names: the configuration name, the instance and the selected cases
         ([pytest_integration.md](../pytest_integration.md) section 3.7;
         [prototype_changes.md](../prototype_changes.md) section 2.10). The line of the prototype
         ([harness.py:99](../../_prototypes/pytest_integration/harness.py#L99-L99)) names the module, the script
         and the cases. No higher source speaks of the line.
      2. **Q76.2.** What are the exception type and the exact message of the check of a second start? Evidence: TD70
         and [test_definition_7.md](../test_definition_7.md): 7.4.5 say only that the check "stops" the
         configuration. The design basis gives the content: the configuration started a second time in this session,
         because pytest ran its cases in two parts, for example with `--ff`
         ([pytest_integration.md](../pytest_integration.md) section 3.2). TD85 also names `--nf`, `pytest-xdist` and
         random-order plugins, and it names an added parametrization of the test function as one more cause.
   4. Step 77: none.
   5. Step 78: none.
   6. Step 79: none. E46.1 holds the open points of the fault injection, also the selection of the "random
      rank" of HL140 (E46.1.1.5).
5. **Procedure.**
   1. The agent that runs this step reads the location tables of the gate steps of item: 3 and shows the user the
      entities of item: 3 that have no location. This list does not block the step: each of Steps 74-79 waits only
      for the entities that its prerequisites name ([plan_step_gate.md](../plan_step_gate.md): 3.3.5).
   2. The agent asks the user each question of item: 4 and writes each answer into item 5 of the step that uses it.
   3. If an answer shows that more than one step uses it, the answer goes into the specification first
      (plan.md: 3.2.4): the agent shows the point to the user as an entity for Step 62, and the
      step that needs it is blocked until the specification defines it.
   4. Each edit of a plan document or of a specification document goes through the modification gate of the user
      (plan.md: 3.2.8).
6. **Location table.**

   | Entity | Defined in (file, section) |
   |---|---|
   | (none; the tables of the gate steps of item: 3 apply) | |

7. **Pass criteria.** [step_74.md](step_74.md): 5, [step_76.md](step_76.md): 5 holds an answer for each question of item: 4. Steps 75, 77, 78 and 79
   have no question, so they do not wait for this step.
