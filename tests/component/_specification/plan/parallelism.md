# xDiT component test harness: parallelism and critical path

1. **Critical path.** To M1: Steps 01-31; each of Steps 01-30 is a direct or indirect prerequisite of
   Step 31. To M2: Steps 32-41. M3 (Step 61) does not need Steps 44, 45 and 48-50. M4 (Step 83) does not need
   these steps and Steps 68 and 82.
2. **Gate steps before M2:** Steps 01, 13, 17, 23, 32 and 36. Step 17 uses the facts of Step 03, Step 23 those of
   Steps 03 and 04, and Step 32 those of Step 04. All six can run before the code that they cover
   ([plan.md](../plan.md): 3.3.6).
3. **Independent work:**
   1. Gate steps: Step 52 has no prerequisite; Step 62 needs Steps 01 and 36; Step 65 needs Steps 13, 36 and 62;
      Step 73 needs Step 62.
   2. Step 53 (`terminal.py`) needs only Steps 01 and 02. Step 54 needs Steps 52 and 53.
   3. Stage 5 needs no code step of Stages 1-4: Step 63 needs Steps 01, 02, 32, 52 and 62; Step 64 needs Steps 01,
      02, 06, 08, 62 and 63.
   4. Steps 66 and 67 need Step 37 and the gate Steps 36, 62 and 65, and not the launcher.
   5. **Parallel steps before M1.** Two steps are parallel if neither is a direct or indirect prerequisite of the other, and they do not plan to modify the same file. [tracker.md](tracker.md) and [_facts/](../_facts/) do not count as such files. The steps of one wave are parallel to each other. A wave starts when Steps 01-09 and all earlier waves are done.
      1. Wave 1: Steps 10 and 13. Step 13 has no prerequisite, so it can also start earlier.
      2. Wave 2: Steps 11, 14, 16 and 17.
      3. Wave 3: Steps 12, 15, 18 and 23.
      4. Wave 4: Steps 19, 21 and 24.
      5. Wave 5: Steps 20, 22 and 25.
      6. Wave 6: Steps 26 and 27.
      7. Reasons for limits that the prerequisites in tracker.md do not show:
         1. The gate Steps 13, 17 and 23 are not parallel to each other, because each two of them name a common candidate file for their definitions: [files_new.md](../files_new.md) for Steps 13 and 17 ([step_13.md](step_13.md): 3.1.3, [step_17.md](step_17.md): 3.1.3), [instance_a_2_6.md](../instance_a_2_6.md) for Steps 13 and 23 (step_13.md: 3.1.3, [step_23.md](step_23.md): 3.3.3), and [instance_a_2_3.md](../instance_a_2_3.md) for Steps 17 and 23 (step_17.md: 3.6.3, step_23.md: 3.4.3).
         2. Step 23 comes before Steps 21 and 22, because its definitions can change the interface of `build_runner()` or `load_model()` (step_23.md: 3.1.2.3). Step 21 implements these functions, and the smoke test of Step 22 calls them.
         3. The code of Step 29 does not need Step 28; only a run of the milestone driver does. If the answer to Q29.8 (step_23.md: 4.6.8, open) requires a test that runs the code of the driver with the fake runner, Step 29 comes after Step 28, because such a run needs the rank program of Step 28.
4. **Key synchronization points:**
   1. Step 37 (rank-log reader and record model) is a prerequisite of Steps 38, 40, 48, 56, 57, 66, 68, 72, 74 and
      76, and of Step 55 if the location of E32.5 gives the check of N to the launcher of B.
   2. `data_files.py`: Step 18 is a prerequisite of Steps 19, 20, 39 and 44; Step 19 of Steps 20, 25, 27, 44, 50,
      71 and 82; Step 20 of Steps 27, 44, 50, 71 and 82.
   3. Step 58 (launcher) is a prerequisite of Steps 59-61, 76, 78 and 79.
   4. Step 77 (pytest wiring) is a prerequisite of Steps 78, 79, 81 and 83.
