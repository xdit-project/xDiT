# Step 46: Specification gate: harness test contract

Plan rules: [plan.md](../plan.md). Stage overview: [stage_3_rank_hardening.md](stage_3_rank_hardening.md).

1. **Type and goal.** `gate`. The step contains no coding. It makes sure that the specification defines what the
   tests of the harness share: the control of the faults of the fake runner, the list of the tests, the oracle of
   the status-permutation tests, the content of the fake runner, and the selection of the tests that need a GPU. It
   gets the answers to the single-step questions of Steps 47-51.
2. **Prerequisites.** Step 01 (E01.1 and E01.2, with E01.2.1.6: E46.2 and E46.5 build on them). Step 17 (E17.3: Q48.1
   builds on it; E17.8 and Q22.1: E46.1 and E46.4 refer to them). Step 32 (E32.7 and Q34.1: E46.4 and Q51.1 refer to
   them). Step 36 (Q40.1: E46.4 refers to it). Step 42 (E42.5: Q49.1 builds on it). The facts that Steps 03 and 04
   recorded, and the facts of Steps 31 and 41 when they exist (Q51.1). The step needs no code step, so it can run ahead
   of the code ([plan.md](../plan.md) section 3.3.6).
3. **Shared entities.**
   1. **E46.1: the control of the faults of the fake runner.**
      1. Undefined:
         1. the channel: one or more environment variables, a file, or both; the names; the format;
         2. the address of a fault: the instance (A or B), the rank, the phase, and the call (a call identifier, or
            the n-th execution of a component in the process), and how a fault applies only to the pipeline run,
            only to the fidelity check, or only to the replay of the inputs of A;
         3. the list of the faults. The tests of Steps 48, 49, 59 and 79 need at least: a component whose replay
            gives another result; a component that raises in the run, in a pipeline that does not handle the
            exception; a component that raises or hangs in a replay; a rank that ends early and a rank that waits,
            each in phase=initialization, in phase=loading, in phase=run inside a call and inside nested calls, in
            phase=after_run, in phase=replay inside a fidelity check and, in B, inside a replay of the inputs of
            A, and in phase=cleanup; a rank that does not exit after `finished=true`; a rank that ends
            `runner.run()` later than the other ranks; a rank that ends phase=after_run before the other ranks; a
            call that one rank does not make; a call that one rank of A does not dump; an output or an input that
            makes a call UNSUPPORTED on one rank; an exception in each phase; a runner that does not initialize
            `torch.distributed`, or initializes it with other rank numbers or another world size; a crash and a
            hang in `cleanup()`, also in the order in which one rank passes the barrier at the end of
            phase=replay first while another rank logs its last status of phase=replay last; code of the
            pipeline that catches an exception that is not an `Exception` and leaves a call open; a constructor
            of the runner that changes `config`
            ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 2, 12, 14, 15, 22, 23, 24;
            [instance_a.md](../instance_a.md) sections 3.3.4.2, 4.3 and 8.4.2);
         4. which functions the module of the fake runner factory can replace in the rank process, besides the
            synchronization of `device.py`. Evidence: no code of the runner runs in phase=after_run and in
            phase=replay outside the component calls, so an exception or a delay in these phases, and an exception
            of `cast_inputs_of_a()`, need a replacement or another mechanism. The sources permit the replacement
            only for the synchronization of `device.py`
            ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 22.6);
         5. "random rank" (HL140): how a test selects the rank with the fault (for example each rank as a
            parameter of the test, or a random rank with a seed that the test logs), and how a failed test can run
            again with the same rank;
         6. how the control reaches the ranks through the launcher and through pytest in the tests of Steps 59 and
            79.
      2. Fixed by the sources:
         1. The tests of the harness can build components themselves (HL20). `XDITTEST_RUNNER_FACTORY` names the
            factory, and it reaches the ranks through pytest, the launcher and torchrun without a change
            ([instance_a.md](../instance_a.md) sections 2.2.6 and 2.2.6.3; [spec_update.md](../../spec_update.md)
            `processes.md`: 16).
         2. The flags of a configuration with a fake runner are flags of the xDiT runner, because the launcher
            parses them with the parser of `xdit` ([instance_a.md](../instance_a.md) section 2.2.6.1.4). Thus a
            flag that the parser of xDiT does not know cannot carry the control.
         3. The tests replace the synchronization of `device.py`, because in CPU mode it does nothing. The replacement
            happens in the rank process, for example in the module of the fake runner factory, which the rank imports in
            phase=initialization. `capture.py` and `replay.py` call the functions of `device.py` through the module, so
            the replacement works for RL65.1-RL65.4 ([spec_update.md](../../spec_update.md)
            `harness_tests.md (new file)`: 22.6; [instance_a.md](../instance_a.md) section 2.8.3).
         4. JSON that the harness owns is strict JSON (HL160).
         5. E17.8 (Step 17) owns the master address, the master port and the environment of the ranks that a test
            starts. This entity does not ask them again.
      3. Candidate owning file: [harness_tests.md](../harness_tests.md) ([spec_update.md](../../spec_update.md)
         `harness_tests.md (new file)`: 1 says that it describes the fake runner) (candidate; the user decides).
      4. Used by: Steps 47, 48, 49, 59, 79. The entity E62.7 (Step 62) names this entity and asks nothing about it.
      5. User decisions: none.
   2. **E46.2: the list of the tests of the harness.**
      1. Undefined:
         1. the list of the tests in [harness_tests.md](../harness_tests.md). [spec_update.md](../../spec_update.md)
            (`harness_tests.md (new file)`: 1) says: "The file lists the tests of the harness itself and the fake
            runner that they need (user decision, 2026-12-01).";
         2. the step of this plan that holds the test of each item 2-24 of that section. The table below is the
            assignment that this plan uses. A row names a step only if the text of that step holds a test of the
            item, or the part of it that the parentheses give. The gate session checks each row against the text
            of the named steps and shows the user each item that no step tests;
         3. the "explicit list of tests for the behavior across ranks"
            ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 3);
         4. the names of the tests that need a GPU, and the reason for each
            ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 16; see E46.5);
         5. if a test in the test process, with stand-ins, is enough for the items 22.3, 24.3 and 24.6. The table
            gives them only to Step 25, to Step 27, and to Step 27 or Step 44, and these tests start no rank.
            Evidence: item 22.3 says "The test replaces the synchronization as item 22.6 says", and item 22.6
            says "The replacement must happen in the rank process"; item 24 is headed "Tests of phase=replay with
            a fake runner, `gloo` and 2 ranks". If the answer asks for a rank process for item 22.3, Step 48 holds
            that test (Step 48.8.3.4), and Step 47 builds the fault of RL65.1 for it (Step 47.6.4). For
            the items 24.3 and 24.6, no step of this plan holds a test in a rank process.

         | Item of `harness_tests.md (new file)` | Steps of this stage | Steps of other stages |
         |---|---|---|
         | 2 | 48, 49 (the records of the ranks) | 59 (the launcher), 68 (the permutations), 79 (the pytest outcomes) |
         | 3 (no test of its own; item 1.3) | 48, 49 (2 ranks) | 30, 40 (best case, 2 ranks), 59, 78, 79 |
         | 4, 5 | 47 (the content that Step 22 does not hold) | 22, 40 (the content of the fake runner) |
         | 11 | 47 (the tests of Step 22 run again) | 21 (the factory), 22 (the contract) |
         | 8 | - | 64, 78 |
         | 9.1 | - | 06 |
         | 9.2 | - | 10, 11 |
         | 9.3 | - | 09, 10 (the undo, the path errors of a classmethod and of a bound method stored on another object than its `__self__`, and the alias of a bound method on its `__self__`), 12 (counting off, and the alias of a bound method on its `__self__`) |
         | 9.4 | - | 12 |
         | 9.5 | - | 02 (round trips, limit of 255 bytes), 78 (`-k`) |
         | 10 | - | 07 |
         | 12 | 43 (UNSUPPORTED end on one rank), 48, 49 (IB30) | 28, 30, 55, 60 (existing rank log, `$` round trip) |
         | 13 | - | 55, 60 |
         | 14 | 49 (the records of a rank) | 07, 57 (the rule, without ranks), 59 |
         | 15 | 47 (the faults; no test of the item) | 57 (the rules, without ranks), 59, 67 (PM85), 79 |
         | 16 | 50, and each test step (CPU) | 82 |
         | 17 | 43 | 14 (`rank_input`), 24 (`support`), 28 (`instance_rank`), 34 (`instance_b`) |
         | 18 | - | 55, 60 |
         | 19 | 43, 48, 49 | 33 (the builder side), 60 |
         | 20 | - | 67, 68, 79 |
         | 21.1 | - | 20 |
         | 21.2 | 44 | - |
         | 21.3 | 44 (CPU) | 82 (512 bytes, GPU) |
         | 21.4 | 48 (one value in a rank) | 18 (each kind, in the walk), 19 (`save_inputs()`), 25 (the call status) |
         | 21.5 | 44 (the alignment check) | 39 (the cast) |
         | 21.6 | 44 (the function), 48 (the records) | 25, 27, 66, 67, 79 (PM90) |
         | 22.1-22.4, 22.7-22.10 | - (22.3: see item 1.5) | 25 |
         | 22.5 | 48 (the end of the rank) | 25 (without a rank process) |
         | 22.6 | 47 (the replacement in a rank process), 48 (the end of the rank) | 25 (without a rank process) |
         | 22.11 | 44 | - |
         | 23 | 48 (A), 49 (B) | 26 (without ranks), 59 (the deadlines) |
         | 24.1 | 48, 49 (the lock step) | 59, 79 |
         | 24.2 | 48, 49 (ranks) | 27 |
         | 24.3 | - (see item 1.5) | 27 |
         | 24.4 | 49 (the order of the records and the deletions) | 27 |
         | 24.5 | 50 (a device tensor) | 20 |
         | 24.6 | 44 (only with option 2 of Q20.1; see item 1.5) | 27 (only with option 1 of Q20.1) |
         | 24.7 | 48 (a rank that the test starts) | 20, 27 |
         | 24.8 | 48 (ranks) | 27 |
         | 24.9 | 48 | 27, 30 |

      2. Fixed by the sources:
         1. The items 2-24 of [spec_update.md](../../spec_update.md) (`harness_tests.md (new file)`) are the pending
            content of the file.
         2. The harness has a test set (HL140). HL140 names the two most important tests: a random rank fails a
            fidelity check, crashes or hangs, and the pytest outcomes of all cases of the configuration are
            correct; each permutation of logged statuses gives the correct pytest outcomes.
         3. The location of the tests is E01.2.
         4. The file ignores the CI layout check of [AGENTS.md](../../AGENTS.md)
            ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 6).
         5. How a test selects the rank with the fault is E46.1.1.5, not a point of this entity.
      3. Candidate owning file: [harness_tests.md](../harness_tests.md), which [index.md](../index.md) links in
         sections 2.2.9 and 6 (candidate; the user decides).
      4. Used by: Steps 47-50, 59, 60, 68, 78, 79, 82, 85.
      5. User decisions: [harness_tests.md](../harness_tests.md) lists the tests of the harness and the fake runner
         ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 1).
   3. **E46.3: the oracle of the status-permutation tests.**
      1. Undefined:
         1. the space of the permutations and its limits: the statuses for each call and rank, the number of ranks,
            calls and cases, the fidelity check override flags, and the result of the launcher;
         2. how a test makes the rank logs of a permutation;
         3. the form of the expected outcomes. Evidence: an oracle that computes the outcome with the rules of
            PM10-PM50 repeats the logic of the implementation;
         4. the level of the tests: do the status permutations run only at the level of the outcome resolver
            (Step 68), or does a part run through a pytest session, and which step (78 or 79) holds that part.
      2. Fixed by the sources:
         1. "whichever permutation of logged statues for cases and calls could appear in rank log files, they are
            correctly reflected by pytest outcomes" (HL140).
         2. HLS17 is the normative list of the statuses and of the permitted transitions.
         3. Q68.1 (Step 65) refers to item 1.4 of this entity and asks nothing else.
      3. Candidate owning file: `harness_tests.md` (candidate; the user decides).
      4. Used by: Step 68. Steps 78 and 79 use it only if its location gives them a part of the permutations (item
         1.4).
      5. User decisions: none.
   4. **E46.4: the content of the fake runner beyond the contract of the runner.**
      1. Undefined: three questions of other gate steps hold a part of the content, and this entity does not ask
         them again: Q22.1 (Step 17: the components of the minimal fake runner, and if Step 22 or Step 47 holds
         the topology of item 2.2), Q40.1 (Step 36: the floating-point parameter and the floating-point input that
         the test of B needs), and E32.7 (Step 32: what a fake runner holds so that the weight cast of IB20 finds
         its components). This entity asks only:
         1. which kinds of elements the runner model object of the fake runner has, so that each interception
            mechanism of CP85.1-CP85.3 runs in a rank process;
         2. how B in the reference dtype gives outputs that differ from the outputs of A by a known amount (the
            metric checks of Steps 71 and 78 need a difference), and which operation of a component gives a
            warning of IB30 in B (Step 49);
         3. which components use a collective of `torch.distributed`. The rule "a failure on one rank in a call without
            collectives keeps the lock step" ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`:
            24.1) needs a component without one;
         4. how many cases and calls the test configurations have, so that "all cases of the configuration" (HL140)
            has more than one case.
      2. Fixed by the sources:
         1. The contract of the runner ([instance_a.md](../instance_a.md) section 2.2.6.1), which the fake runner
            follows ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 11).
         2. The fake runner has two pipelines with a shared module, one pipeline that the runner calls two times,
            and a direct call by the runner ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 4;
            [future_work/index.md](../future_work/index.md) section 2.15.3.5).
         3. It initializes the default process group with `gloo` in `initialize()` and sets no device, so the rank
            program runs in CPU mode ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 16;
            [instance_a.md](../instance_a.md) sections 2.2.6.1.3 and 2.8).
         4. Step 22 holds the content that the answer to Q22.1 gives it, and Step 40 adds the content of the
            answer to Q40.1. Step 47 adds the rest.
      3. Candidate owning file: `harness_tests.md` (candidate; the user decides).
      4. Used by: Steps 47, 48, 49, 59, 78, 79.
      5. User decisions: none.
   5. **E46.5: the selection of the tests of the harness that need a GPU or that start ranks.**
      1. Undefined:
         1. how a CPU run of the tests of the harness leaves out the tests that need a GPU: defined. The tests that
            need a GPU are in `harness/harness_tests/gpu/`, and a CPU run names `cpu`
            ([harness_tests.md](../harness_tests.md), sections 2.1 and 3.3). This item asks nothing more;
         2. E01.2.1.6 (Step 01) owns the marker of the tests that start `gloo` ranks, also for Steps 48
            and 49. This entity asks only if that answer also applies to the tests that start ranks through the
            launcher (Steps 59 and 60) and through `pytester` (Steps 76-79);
         3. the command that runs all CPU tests of the harness (Step 85 uses it): defined. It is
            `python -m pytest cpu`, started in `harness/harness_tests/` ([harness_tests.md](../harness_tests.md),
            section 3.3.4). This item asks nothing more.
      2. Fixed by the sources:
         1. The tests of the harness run on CPU only, unless the tested behavior needs a GPU (HL140).
         2. "Markers of the component tests, and CI integration" are not in version 1 ([index.md](../index.md)
            section 2.3.11).
         3. The tests of the harness run with `harness/pytest.ini`, which registers only the marker `gloo` and sets
            `strict_markers = true`. The tests are in `harness/harness_tests/cpu/` and `harness/harness_tests/gpu/`
            ([harness_tests.md](../harness_tests.md), sections 2.1 and 3.1).
         4. The tests that need a GPU in this plan are those of Step 50 and of Step 82.
      3. Candidate owning file: `harness_tests.md` (candidate; the user decides).
      4. Used by: Steps 47-50, 59, 60, 76-79, 82, 83, 85. Steps 74 and 75 start no rank in their tests. The entity E62.7
         (Step 62) names this entity and asks nothing about it.
      5. User decisions: none.
4. **Single-step questions.**
   1. Step 47: none. E46.1 and E46.4 hold the open points.
   2. Step 48:
      1. **Q48.1.** Which type does the inputs file of the test of `TORCH_FORCE_WEIGHTS_ONLY_LOAD` hold? Evidence:
         the file must hold a type that the weights-only unpickler rejects, "for example a `torch.Generator`"
         ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 24.7;
         [weights-only-env-override.md](../_facts/weights-only-env-override.md)). The set of the permitted input
         types is E17.3. If that set has no such type, the capture cannot write such a file, and the test must
         make the file in another way.
      2. **Q48.2.** Does this step test the barrier before `phase=after_run` and the barrier at the end of
         phase=after_run by the order of the timestamps of the records, or does only Step 59 test them? Evidence: the
         test item uses "the deadlines of the configuration made short" ([spec_update.md](../../spec_update.md)
         `harness_tests.md (new file)`: 23), which needs the launcher. Without the launcher, a test can only compare
         timestamps, which have a resolution of 1 second ([instance_a.md](../instance_a.md) section 2.5.2.1), so the
         delay of the slow rank must be several seconds for each test.
   3. Step 49:
      1. **Q49.1.** Which backends do the IB80 tests in a rank process use, so that the result does not depend on
         the machine? Evidence: `cudnn` declares a fallback on every machine
         ([spec.py:40-52](../../../../xfuser/core/attention/backends/sdpa/spec.py#L40-L52)). The result of
         `Spec.unavailable()` depends on the installed packages and on the device. The alternatives are a backend
         whose package the block list of E32.2 holds, or a registry that the module of the fake runner factory
         installs with `registry.using()`
         ([registry.py:125-146](../../../../xfuser/core/attention/registry.py#L125-L146)), which is a replacement
         in the rank process (E46.1).
   4. Step 50:
      1. **Q50.1.** Does this step also test, on the GPU, the overlap check and the clones of FD30.5 and the CUDA
         random-number state in the inputs file? Evidence: the overlap check runs "for each device", and
         `UntypedStorage.clone()` "keeps the device" ([instance_a.md](../instance_a.md) sections 5.3.4.2 and
         5.3.5.2); `read_inputs()` validates a CUDA state in GPU mode ([instance_a.md](../instance_a.md) section
         7.4.1.2). No test item names these behaviors as tests that need a GPU.
   5. Step 51:
      1. **Q51.1.** For each candidate of Step 51.6.2 that is known when this gate runs: does version 1 change
         xDiT, or does it accept a limitation? Evidence: HL90 permits a change "only where a few first tested
         configurations needs a change", and [index.md](../index.md) section 2.2.4 limits this to the
         configurations of section 2.2.3. No source decides a candidate. Q34.1 (Step 32) asks the user about the
         candidate of Step 51.6.2.1; this question does not ask it again.
5. **Procedure** ([plan.md](../plan.md) section 3.3.4).
   1. The agent that runs this step compares each entity of item 3 with the sources. It does not ask again what the
      sub-items "Fixed by the sources" cite.
   2. It shows the user the exact list of what is not defined, and the questions of item 4. Then it stops. It
      writes no code and no provisional answer.
   3. The user has the specification updated in a specification session, and answers the questions of item 4.
   4. The agent checks each entity again. It writes the file and the section of each definition into the table of
      item 6. That location is authoritative for the later steps, also when its file is in the list of
      [plan.md](../plan.md) section 1.3 ([plan.md](../plan.md) section 1.1.4). It writes each answer into item 5
      of the step that uses it (Steps 48-51).
   5. Each of these edits is a protected document modification that the user approves
      ([plan.md](../plan.md) section 3.2.8).
6. **Location table.**

   | Entity | Defined in (file, section) |
   |---|---|
   | E46.1 | |
   | E46.2 | |
   | E46.3 | |
   | E46.4 | |
   | E46.5 | |

7. **Pass criteria** ([plan.md](../plan.md) sections 3.3.4.5 and 3.3.5). Each row of the table of item 6 has a location,
   and the specification text at that location answers every question of the entity. For E46.2, each item 2-24 of
   [spec_update.md](../../spec_update.md) (`harness_tests.md (new file)`) has a step that tests it, or a recorded
   decision of the user. Item 5 of Steps 48-51 holds an answer for each question of item 4. Blocking by entity: Steps
   47-49 need E46.1, E46.2, E46.4 and E46.5; Step 50 needs E46.2 and E46.5; Step 51 needs only the answer to Q51.1;
   E46.3 blocks Step 68, and Step 78 or Step 79 only if its location gives that step a part of the permutations.
