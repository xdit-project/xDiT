# Step 65: Specification gate: outcome and metrics contract

Plan rules: [plan.md](../plan.md). Stage overview: [stage_6_statuses_checks_metrics.md](stage_6_statuses_checks_metrics.md).

1. **Type and goal.** `gate`. The step makes sure that the specification defines each entity that more than one of
   the Steps 66-72 (and the steps of Stage 7 that call them) uses, and it gets the answers to the single-step
   questions of Steps 66-72. The step contains no coding.
2. **Prerequisites.** The location tables of these gate steps hold the entities that this step builds on: Step 13
   (E13.3 and E13.5, for E65.3 and Q70.1), Step 36 (E36.4 for E65.8; E36.5 for E65.7) and Step 62 (E62.3 for E65.7;
   E62.8 and E62.10 for E65.1). The step needs no code step.
3. **Shared entities.**
   1. **E65.1: texts of the outcomes and of the warnings.**
      1. Undefined:
         1. the layout of the [requirements_PM.md](../requirements_PM.md): PM70 text (order and form of the ranks, the statuses, the call identifiers and the
            reasons) for the error of PM20 and for the failure of PM50;
         2. how the rank lists are written: `<ranks>` in the PM80 text and the two `<..>` in the [requirements_PI.md](../requirements_PI.md): PI30 text (separator,
            order, and how a rank of A is told apart from a rank of B, because PM30.2 and PM40.3 count the rank logs of
            both instances); and whether the backquotes that PI30 puts around `pass=true` are part of the text;
         3. the layout of the PM85 text, and what it shows for a rank without a `phase=` record;
         4. the layout of the PM90 text and of the PM95 text;
         5. the text of each failure reason of PM40: a record sequence that [requirements_HLS.md](../requirements_HLS.md): HLS17 does not permit (PM40.1), a
            case-level status (PM40.2), a call that does not meet PM40.4, the names of [requirements_TM.md](../requirements_TM.md): TM20, a structure difference of
            TM35, a NaN or an Inf (TM35; whether the text for B differs from the text for A), a value outside its
            tolerance and a value that is not equal (PM40.6);
         6. the text of the error of PM10.1 around the reason of the launcher (which instance the launcher ran).
      2. Fixed by the sources:
         1. the skip text "Passed in previous run" and the text of a partial pass record, "inconsistent pass record
            for the case: ranks <..> have `pass=true` while ranks <..> doesn't have it" (PI30);
         2. the PM80 text, word for word (PM80);
         3. the content of PM70 (every rank with its status and, if known, the call identifier, the reason and the
            other information that the requirements require), of PM85 (the instance, the status, its reason, the last
            `phase=` record of each rank), of PM90 (the call identifier, the instance, the ranks whose records have
            the text, and the text) and of PM95 (the instance, the ranks that have the record, and the text of each record);
         4. the failure text lists all independent reasons (PM50); the TM20 text lists, for each call, the outputs
            without a name and the names without an output (TM20);
         5. the error of PM10.1 includes the reason that the launcher prints to stderr ([requirements_TD.md](../requirements_TD.md): TD140;
            [su_pytest_integration.md](../../su_pytest_integration.md): 10);
         6. the texts show the status identifiers (HLS10, PM70; [su_statuses.md](../../su_statuses.md): 3);
         7. these points belong to other entities, and this entity does not ask them again: the channel of the
            warnings is E62.8, and the fixture that raises the error of PM10.1 is E62.10 (Step 62); the
            `reason=` texts of the instance-level HANGED and CRASHED, which the PM85 text shows, are E52.9, and the
            channel of the stderr reason of the launcher is E52.7 (Step 52); the reason texts of the instance-level
            UNSUPPORTED are E42.4 (Step 42). The steps that use this entity copy these reasons and do not depend on
            their content.
      3. Candidate owning file: [statuses.md](../statuses.md) for item: 3.1.1.1-3.1.1.4, 3.1.1.6, [checks.md](../checks.md) for item: 3.1.1.5
         ([index.md](../index.md): 6.3.2-6.3.3). Candidate; the user decides.
      4. Used by: Steps 67, 68, 69, 71, 77, 78, 79.
      5. User decisions: none besides the texts of item: 3.1.2.
   2. **E65.2: names of the metrics.**
      1. Undefined: the name string of each of the three metrics, as the key of the metrics dictionary of TM70.5.3.2
         and in the texts of E65.1.
      2. Fixed by the sources: the metrics are the maximum absolute deviation, the relative L2 deviation and the
         cosine similarity (TM10); the fields of `harness.Tolerance` are `abs` and `rel`
         ([test_definition_5_1.md](../test_definition_5_1.md): 5.1.3). No authoritative source gives a name string:
         TM10 and TM70 use only these words.
      3. Candidate owning file: `checks.md` (index.md: 6.3.2: "the metric definitions").
         Candidate; the user decides.
      4. Used by: Steps 69, 70, 71.
      5. User decisions: none.
   3. **E65.3: schema of a metrics file record.**
      1. Undefined:
         1. the key name of each field of TM70.1-TM70.5, and the nesting;
         2. the value of the schema version number, and the rule for its change;
         3. the two strings of the run mode in the record (E62.2 gives the values of the `run_mode` flag);
         4. the JSON form of each tuple of TM70.5.3.2, of a rank identifier as a key (a JSON object key is a string),
            of the key `<instance><rank_id>` and of the flags;
         5. the form of the commit and of the flag for uncommitted changes (TM70.2);
         6. the separation of the records (one JSON object on each line, as the extension `.jsonl` of
            `metrics_file_path()` suggests);
         7. how an output without a metric value appears (a leaf that TM10 compares exactly, or an output whose
            metrics cannot be computed); TM60 requires the comparison results, and TM70.5.3.2 has only a metrics
            dictionary;
         8. whether the record uses the encoder of [files_new_1.md](../files_new_1.md): 1.4, which accepts only the exact
            built-in types. Not asked here: the encoding of the file is `utf-8` (files_new_1.md: 1.3).
      2. Fixed by the sources: the fields (TM70); the timestamp format `YYYY-MM-DDThh:mm:ssZ` in UTC (TM70.1); one
         record for each run of the test function that computed at least one metric value, and no change of the file
         otherwise (TM60; [su_checks.md](../../su_checks.md): 4); the path (PI20.2.2,
         `metrics_file_path()` of [Appendix A](../requirements_appendix_a.md)); strict JSON, and the strings `"NaN"`,
         `"Infinity"` and `"-Infinity"` only in the float-typed metric value fields ([requirements_HL.md](../requirements_HL.md): HL160;
         files_new_1.md: 1.6); a tolerance value is finite
         (test_definition_5_1.md: 5.1.4). Defined by another entity, and not asked
         again here: `ensure_ascii` of the metrics file follows the location of E13.3 (Step 13); E13.3.1.3 asks
         whether one value applies to every JSON text of the harness. A call identifier and an output name can
         contain characters other than ASCII ([requirements_CP.md](../requirements_CP.md): CP30).
      3. Candidate owning file: [files_new.md](../files_new.md). Candidate;
         the user decides.
      4. Used by: Steps 70, 71, and Step 78 (its tests assert the records of the metrics file).
      5. User decisions: the scope of the float strings (HL160).
   4. **E65.4: sources of the commit and of the GPU architecture.**
      1. Undefined:
         1. how the harness gets the xDiT commit and the flag for uncommitted changes (the directory of the
            repository, the tool, and whether untracked files count);
         2. the values when the xDiT tree has no git data or the tool fails;
         3. the source and the form of the GPU architecture, and its value in a CPU-only test of the harness (HL140).
            A CUDA call creates a device context on a GPU ([instance_a_2_8.md](../instance_a_2_8.md): 2.8.2.4), and
            the pytest process needs no device for another purpose: it compares on the CPU (TM30);
         4. when the harness reads these values (one time for a session, or for each record) and which step gives
            them to the check runner.
      2. Fixed by the sources: the record holds the xDiT commit, whether the working tree has uncommitted changes,
         and the GPU architecture (TM70.2-TM70.3). In a rerun the harness records the commit of the rerun, and the
         user is responsible for its relation to the data (TM70.2).
      3. Candidate owning file: `files_new.md`. Candidate; the user decides.
      4. Used by: Steps 70, 71, and the step of Stage 7 that item: 3.4.1.4 names.
      5. User decisions: none.
   5. **E65.5: fidelity flags and list of calls of a metrics file record.**
      1. Undefined:
         1. the value of the flag of TM70.5.2 for a rank with FIDELITY_READ_FAILED or FIDELITY_EXCEPTION;
         2. the value, or the absence of the key, for a rank without a status of the fidelity check for the call (for
            example a call with CRASHED, CASE_CALLS_MISMATCH, UNSUPPORTED or CALL_A_NOT_FOUND, or a rank without a
            record of the call);
         3. which calls are in the "list of calls made" (TM70.5): each call of the case with a record in a rank log,
            or only the calls with at least one compared pair of ranks; and the form of the outputs of a call for a
            rank without a compared pair;
         4. the order of the calls and of the outputs in the record.
      2. Fixed by the sources: the flag says whether the fidelity check passed (TM70.5.2), so it is true for
         FIDELITY_PASSED and false for FIDELITY_FAILED; the fidelity check override flag changes only the outcome
         ([requirements_IA.md](../requirements_IA.md): IA50).
      3. Candidate owning file: `checks.md` (su_checks.md, coverage line:
         "TM60 and TM70 (what the test function writes)"). Candidate; the user decides.
      4. Used by: Steps 67, 70, 71.
      5. User decisions: none.
   6. **E65.6: edge cases of the comparison.**
      1. Undefined:
         1. tensors with 0 elements: the values of the three metrics and the result of the checks (a CPU probe with
            torch 2.13.0 showed that `max()` of a tensor with 0 elements raises `RuntimeError`);
         2. complex tensors: `is_supported_tensor()` permits them ([instance_a_5_4.md](../instance_a_5_4.md): 5.4.1),
            and a CPU probe with torch 2.13.0 showed that `.to(torch.float64)` drops the imaginary part with a
            `UserWarning`;
         3. integer and `bool` tensors: TM10 gives the metrics to tensors, and float64 (TM30) is not exact for
            integers above 2^53;
         4. `float8` tensors: how the test function converts them to float64, and what it does if the conversion
            fails (su_checks.md: 11);
         5. a leaf that is a subclass of `float`, for example `numpy.float64`
            ([save-compare-type-pitfalls.md](../_facts/save-compare-type-pitfalls.md)): compared as a `float` or
            not, also when A has a `float` and B has a `numpy.float64`;
         6. "compared exactly" (TM10) for `int`, `bool`, `str` and `None`: whether the types must be the same, for
            example `1` against `True`;
         7. leaves of different kinds in A and B (a tensor against a `float`, a tensor or a `float` against another
            leaf): which check fails;
         8. tensors of A and B with different sizes: the metrics cannot be computed without broadcasting; which
            condition of PM40 fails, given that the structure of TM35 is the set of the output names (item: 3.6.2);
         9. the cosine similarity when a norm is 0 (TM10 gives a rule for a zero denominator only for the relative L2
            deviation);
         10. a NaN or an Inf in A or in B: whether the test function still computes and records the metrics of that
             output.
      2. Fixed by the sources: the relative L2 deviation is relative to B, with the value 0 for 0/0 and Inf for
         another zero denominator (TM10.2); the cosine similarity has no check (TM10) and is also reported for a
         `float` leaf, which is compared as a 0-dimensional floating-point tensor
         (test_definition_5_1.md: 5.1.6.1); float64 on the CPU, for each rank and call
         (TM30); a NaN or an Inf in A or in B fails the case (TM35, HL150); a metric passes only if it is strictly
         below its tolerance, a NaN metric fails, and no negated comparison is used
         (test_definition_5_1.md: 5.1.4; su_checks.md: 10); a tolerance of 0 never passes and the harness does not reject it
         (test_definition_5_1.md: 5.1.4); the structure of TM35 is the set of the output
         names (su_checks.md: 12); an outputs file holds no quantized, sub-byte
         integer, `float4_e2m1fn_x2` or `bits*` tensor, because `save_outputs()` rejects them (instance_a_5_4.md: 5.4.1).
      3. Candidate owning file: `checks.md`. Candidate; the user decides.
      4. Used by: Step 69 (the comparison) and Step 71 (what the test function reports and records for such an
         output).
      5. User decisions: the strict comparison (2026-12-01) and the structure as the set of the output
         names (su_checks.md: 10, 12).
   7. **E65.7: interfaces between the aggregate, the outcome resolver, the check runner and the fixtures.**
      1. Undefined:
         1. the type that Step 66 returns for one configuration (for each instance: N or "no records"; for each rank,
            case and call: the content of [step_66.md](step_66.md): 6.5) and its field names, and the content of a violation of
            HLS17 that Step 66 reports;
         2. the result of the outcome resolver for one case: the decision for the case fixture (error with its text,
            skip with its text, or run the test function), the warning texts, the comparable pairs with their two
            basenames, and the failure reasons from the statuses;
         3. the inputs of the check runner (Step 71) and of the pass caching (Step 72), and what the check runner
            returns.
      2. Fixed by the sources: the configuration fixture gives its results to the case fixtures through its return
         value (TD40). The configuration fixture, the case fixture and the test function implement different parts
         of the mapping (PM10): the case fixture gives the outcomes error and skipped and issues the warnings, and
         the test function gives the outcomes passed and failed
         (index.md: 3.6.3-3.6.4, 4.6-4.7;
         su_pytest_integration.md: 9-10, 12). The test function gets the
         results of the configuration fixture and the rank logs (su_checks.md: 3). Defined by other entities, and not asked again here: E62.3 (Step 62) defines the result
         object of the configuration fixture and what `xdittest_case` gives to `test_c`; the types of this entity
         must agree with it. [step_62.md](step_62.md): E62.3.1.2 asks whether the configuration fixture reads and aggregates the rank
         logs one time (TD40: "processes results") or each case fixture reads them (PM20: "the case fixture
         inspects all rank log files"). One definition answers that point for both entities. step_62.md: E62.3.1.3
         needs the result of the outcome resolver and the inputs of the check runner of this entity, and this
         entity needs the result object of E62.3, so one specification session defines E62.3 and this entity
         together. The fold of one rank log is that of E36.5.
      3. Candidate owning file: [pytest_integration.md](../pytest_integration.md) (index.md: 6.3.5: "fixtures").
         Candidate; the user decides.
      4. Used by: Steps 66, 67, 68, 69, 71, 72, 76, 77.
      5. User decisions: none.
   8. **E65.8: pass caching (PI30).**
      1. Undefined:
         1. where the harness decides that a case passed: at the end of the test function, from the failures that
            `pytest-check` holds at that time, or in a pytest hook after the call phase of the test;
         2. the order of the two actions (append the records, delete the data files), and what a failed append or a
            failed deletion gives. A failed append gives the "inconsistent pass record" failure of PI30 in the next
            rerun only if some, but not all, of the rank logs then have a readable pass record;
         3. which files are "their data files" (PI30): the files that the records of the case name (the two lists of
            `files=` of the DUMPED records of A, and `file=` of the REPLAYED records of B; the data of E65.7 then also have the
            basename of the inputs file), or each data file of the
            calls of the case in the configuration directory.
      2. Fixed by the sources: the rule and its two texts (PI30, PM30.2, PM40.3); the harness appends the record to
         each rank log (PI30), and each record has `since_start=` and `case=` ([requirements_RL.md](../requirements_RL.md): RL10). RL10 states "only appends" for
         the rank and the launcher; that the pytest part changes and deletes no line of a rank log is derived from
         PI30, which names only the append. The set of ranks comes from N (HL120); the harness never deletes a
         metrics file (TM60); the outputs file of the replay of the inputs of A is not a file of a DUMPED record, so
         RL120 and TD150 do not delete it ([instance_a_9.md](../instance_a_9.md): 9); the writer of the rank
         creates its file with the mode `"x"` ([instance_a_2_5.md](../instance_a_2_5.md): 2.5.1), so the append uses
         the helper of E36.4; the record format and the encoder are those of files_new_1.md: 1, [files_new_2.md](../files_new_2.md): 2. E36.4
         (Step 36) defines the helper, what the append of PI30 does with a rank log that does not exist,
         and who guarantees that no process of the instance writes the file; this entity does not ask these points
         again.
      3. Candidate owning file: `files_new.md` for item: 3.8.1.2-3.8.1.3, `pytest_integration.md` for item: 3.8.1.1
         (coverage lines of [su_files.md](../../su_files.md) and su_pytest_integration.md). Candidate; the user decides.
      4. Used by: Steps 72, 77, 78.
      5. User decisions: none.
   9. **E65.9: failed read of an outputs file in the test function.**
      1. Undefined: what the test function does when `read_outputs()` raises for a file of a comparable pair (the
         text of the failure, whether the other pairs still run, and what the metrics file record holds for the pair).
      2. Fixed by the sources: the test function reads both files with `read_outputs()`, and the specification must
         say what a failed read does (su_checks.md: 12); an exception
         leaves the read as it is, except that an exception of `torch.load()` while `TORCH_FORCE_WEIGHTS_ONLY_LOAD` has a
         value that torch reads as true gives an error that names this variable, also for the reads of the pytest part in a rerun ([instance_a_7_4.md](../instance_a_7_4.md): 7.4.3.1, 7.4.4); the
         test runs as many checks as possible before it fails (PM60).
      3. Candidate owning file: `checks.md`. Candidate; the user decides.
      4. Used by: Step 71. No source lists a `pytester` scenario for a failed read in the test function; Step 79
         gets one only if the harness test list of E46.2 (Step 46) adds it. The point is an entity and not a
         single-step question, because the specification must state it (item: 3.9.2).
      5. User decisions: none.
   10. **E65.10: report of the metric values.**
       1. Undefined: whether the metrics file alone meets "The test always reports its metric values, also when it
          passes" (TM30), or the test also shows the values in the pytest report; and whether `record_property` stays
          (su_checks.md: 7).
       2. Fixed by the sources: TM30; a run without a metric value writes no record (TM60). The design basis
          (pytest_integration.md: 5.3) uses `record_property`, which is not in the
          requirements.
       3. Candidate owning file: `checks.md`. Candidate; the user decides.
       4. Used by: Steps 71, 77, 78.
       5. User decisions: none.
4. **Single-step questions.**
   1. Step 66:
      1. **Q66.1.** Which outcome and which message result from each record in `invalid_records`
         ([files_new_5.md](../files_new_5.md): 5.3.1), also from a record that names no case, and for a case that a rerun skips? Step 66 gives
         the records with the instance and the rank, and Step 67 has the rule of the outcome. Evidence: the fold of Step 37 finds these records,
         and the harness never ignores them (User's decision). HLS30 calls three field combinations an error and gives
         no outcome. PM40.1 names only the sequences that HLS17 permits. The writer does not check HLS30, and "The tests
         of the harness check the records" (instance_a_2_5.md: 2.5.5).
      2. **Q66.2.** Which record sequences are "not permitted" (HLS17, last paragraph) where the "Previous" column
         is silent? The cases: (a) a call record of a case after a case-level status of that case (HLS17.18-HLS17.19, HLS17.21-HLS17.22 state only what comes before them); (b) a second case-level status of one case; (c) a record of a
         case after its `pass=true` record; (d) instance-level records (HLS17.23-HLS17.25 have "-" as "Previous"), for
         example CRASHED and HANGED in one log, or an instance-level status with `finished=true`; (e) the case that
         fails for a sequence error that names no case. Evidence: HLS17 defines "Previous" only as "the last status of
         the same call, or the records of the same case, before the new record".
   2. Step 67:
      1. **Q67.1.** What do PM20 and PM40.4 use as the ranks when the logs of rank 0 of A and of B give different
         values of N? Evidence: HL120 requires the same N for A and B and gives the pytest part N for each instance,
         with no rule for a difference. No code checks the equality of N. The only known mechanism that makes N
         different is an xDiT option inside the value of another setting ([instance_b_new.md](../instance_b_new.md): 6.1-6.2; [future_work/index_new.md](../future_work/index_new.md): 7).
      2. **Q67.2.** In a fresh run, what is the result for a case with `pass=true` records, on all ranks or on some
         ranks? Evidence: PM30.2 skips only in rerun mode; PM40.3 fails a case with such a record and says that PM30
         skips when all rank logs have it; PI30 gives the failure text only for the partial case. A fresh run deletes
         the configuration directories first (PI60.2.3), so only a defect or a foreign change gives this state, but
         the status-permutation tests (Step 68) need the expected result.
   3. Step 68:
      1. **Q68.1.** The level of the status-permutation tests is a point of E46.3 (Step 46): whether the
         permutations run only at the level of the outcome resolver (Step 68), or a part runs through a pytest
         session, and which of Steps 78 and 79 holds that part. E46.3 also defines the space of the permutations,
         its limits, how a test makes the rank logs and the form of the expected outcomes. This question asks nothing
         else: its answer is the location of E46.3.
   4. Step 69:
      1. **Q69.1.** For an output that A and B both have and that the configuration does not name: does the test
         function compute its metrics, with which tolerance, and does the metrics file record hold them? Evidence:
         TM20 and test_definition_5_1.md: 5.1.2 make the missing name a failure; PM50 and
         PM60 require as many checks as possible; no source gives the tolerance of an output without a name.
   5. Step 70:
      1. **Q70.1.** Does the harness have a function that reads a metrics file and decodes the float strings?
         Evidence: HL160 describes the decoding "on read", and no source names a reader of the metrics file ([requirements_UC.md](../requirements_UC.md): UC6
         only says that the history shows the changes). If the harness has such a function, its strictness for the
         literals `NaN`, `Infinity` and `-Infinity` and for a JSON object with one key two times follows the location
         of E13.5 (Step 13), and this question does not ask it again.
   6. Step 71:
      1. **Q71.1.** The options `--check-max-report` and `--check-max-fail` of `pytest-check` can cut the list of
         the reported failures. Does the harness guard "Failure message MUST list all independent reasons" (PM50)
         against them, or is the user responsible? Evidence: PM60 requires the installed `pytest-check` package; no
         source mentions its options.
   7. Step 72: none (E65.8 covers the open points).
5. **Procedure.** The gate rules of [plan_step_gate.md](../plan_step_gate.md): 3.3.4 apply:
   1. The agent that runs this step checks each entity of item: 3 against the sources and the specification files.
   2. It shows the user the exact list of what is missing, and stops. The user has the specification updated in a
      specification session. A step is blocked only by the entities and the questions that it uses
      (plan_step_gate.md: 3.3.5); step_66.md: 2, [step_67.md](step_67.md): 2, [step_68.md](step_68.md): 2, [step_69.md](step_69.md): 2, [step_70.md](step_70.md): 2, [step_71.md](step_71.md): 2 and [step_72.md](step_72.md): 2 name them.
   3. When an entity is defined, the agent writes the file and the section of the definition into the table of
      item: 6. That location is authoritative for the later steps, also in a file that is otherwise only an outdated
      hint (plan.md: 1.1.4).
   4. The agent asks the user each question of item: 4 and writes each answer into item 5 of the step that uses it.
      Steps 66-72 are `code` and `test` steps, so item 5 is the place for each of them.
   5. Each edit of a plan document is part of a plan that the user approves (plan.md: 3.2.8).
6. **Location table.**

   | Entity | Defined in (file, section) |
   |---|---|
   | E65.1 | |
   | E65.2 | |
   | E65.3 | |
   | E65.4 | |
   | E65.5 | |
   | E65.6 | |
   | E65.7 | |
   | E65.8 | |
   | E65.9 | |
   | E65.10 | |

7. **Pass criteria.** Each row of item: 6 has a location, and the specification text at that location answers each
   point of item: 3 for that entity. step_66.md: 5, step_67.md: 5, step_68.md: 5, step_69.md: 5, step_70.md: 5, step_71.md: 5 has an answer for each of its questions.
