# Stage 6: statuses, checks, metrics

Master index: [plan.md](../plan.md). This file holds Steps 65-72. The stage delivers the code of the pytest part that
needs no fixture: the aggregate of the rank logs of one configuration with the HLS17 validator, the outcome resolver
(PM10-PM50, PM70-PM90), the metric computation (TM10-TM35), the metrics file writer (TM60, TM70), the check runner of
the test function (PM60) and the pass caching (PI30). The fixtures of Stage 7 call this code.

## Step 65: Specification gate: outcome and metrics contract

1. **Type and goal.** `gate`. The step makes sure that the specification defines each entity that more than one of
   the Steps 66-72 (and the steps of Stage 7 that call them) uses, and it gets the answers to the single-step
   questions of Steps 66-72. The step contains no coding.
2. **Prerequisites.** The location tables of these gate steps hold the entities that this step builds on: Step 13
   (E13.3 and E13.5, for E65.3 and Q70.1), Step 36 (E36.4 for E65.8; E36.5 for E65.7) and Step 62 (E62.3 for E65.7;
   E62.8 and E62.10 for E65.1). The step needs no code step.
3. **Shared entities.**
   1. **E65.1: texts of the outcomes and of the warnings.**
      1. Undefined:
         1. the layout of the PM70 text (order and form of the ranks, the statuses, the call identifiers and the
            reasons) for the error of PM20 and for the failure of PM50;
         2. how the rank lists are written: `<ranks>` in the PM80 text and the two `<..>` in the PI30 text (separator,
            order, and how a rank of A is told apart from a rank of B, because PM30.2 and PM40.3 count the rank logs of
            both instances); and whether the backquotes that PI30 puts around `pass=true` are part of the text;
         3. the layout of the PM85 text, and what it shows for a rank without a `phase=` record;
         4. the layout of the PM90 text;
         5. the text of each failure reason of PM40: a record sequence that HLS17 does not permit (PM40.1), a
            case-level status (PM40.2), a call that does not meet PM40.4, the names of TM20, a structure difference of
            TM35, a NaN or an Inf (TM35; whether the text for B differs from the text for A), a value outside its
            tolerance and a value that is not equal (PM40.6);
         6. the text of the error of PM10.1 around the reason of the launcher (which instance the launcher ran).
      2. Fixed by the sources:
         1. the skip text "Passed in previous run" and the text of a partial pass record, "inconsistent pass record
            for the case: ranks <..> have `pass=true` while ranks <..> doesn't have it" (PI30);
         2. the PM80 text, word for word (PM80);
         3. the content of PM70 (every rank with its status and, if known, the call identifier, the reason and the
            other information that the requirements require), of PM85 (the instance, the status, its reason, the last
            `phase=` record of each rank) and of PM90 (the call identifier, the instance, the ranks whose records have
            the text, and the text);
         4. the failure text lists all independent reasons (PM50); the TM20 text lists, for each call, the outputs
            without a name and the names without an output (TM20);
         5. the error of PM10.1 includes the reason that the launcher prints to stderr (TD140;
            [spec_update.md](../../spec_update.md) `pytest_integration.md`: 10);
         6. the texts show the status identifiers (HLS10, PM70; [spec_update.md](../../spec_update.md)
            `statuses.md`: 3);
         7. these points belong to other entities, and this entity does not ask them again: the channel of the
            warnings is E62.8, and the fixture that raises the error of PM10.1 is E62.10 (Step 62); the
            `reason=` texts of the instance-level HANGED and CRASHED, which the PM85 text shows, are E52.9, and the
            channel of the stderr reason of the launcher is E52.7 (Step 52); the reason texts of the instance-level
            UNSUPPORTED are E42.4 (Step 42). The steps that use this entity copy these reasons and do not depend on
            their content.
      3. Candidate owning file: `statuses.md` for items 1.1-1.4 and 1.6, `checks.md` for item 1.5
         ([index.md](../index.md) sections 6.6 and 6.7). Candidate; the user decides.
      4. Used by: Steps 67, 68, 69, 71, 77, 78, 79.
      5. User decisions: none besides the texts of item 2.
   2. **E65.2: names of the metrics.**
      1. Undefined: the name string of each of the three metrics, as the key of the metrics dictionary of TM70.5.3.2
         and in the texts of E65.1.
      2. Fixed by the sources: the metrics are the maximum absolute deviation, the relative L2 deviation and the
         cosine similarity (TM10); the fields of `harness.Tolerance` are `abs` and `rel`
         ([test_definition.md](../test_definition.md) section 5.1.3). No authoritative source gives a name string:
         TM10 and TM70 use only these words.
      3. Candidate owning file: `checks.md` ([index.md](../index.md) section 6.6: "the metric definitions").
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
         8. the encoding of the file. No source gives it. The rank creates its rank log with `encoding="utf-8"`
            ([instance_a.md](../instance_a.md) section 2.5.1), which is a rule for the rank logs only.
      2. Fixed by the sources: the fields (TM70); the timestamp format `YYYY-MM-DDThh:mm:ssZ` in UTC (TM70.1); one
         record for each run of the test function that computed at least one metric value, and no change of the file
         otherwise (TM60; [spec_update.md](../../spec_update.md) `checks.md`: 4); the path (PI20.2.2,
         `metrics_file_path()` of [Appendix A](../requirements_appendix_a.md)); strict JSON, and the strings `"NaN"`,
         `"Infinity"` and `"-Infinity"` only in the float-typed metric value fields (HL160;
         [spec_update.md](../../spec_update.md) `files.md`: 11); a tolerance value is finite
         ([test_definition.md](../test_definition.md) section 5.1.4). Defined by another entity, and not asked
         again here: `ensure_ascii` of the metrics file follows the location of E13.3 (Step 13); E13.3.1.3 asks
         whether one value applies to every JSON text of the harness. A call identifier and an output name can
         contain characters other than ASCII ([spec_update.md](../../spec_update.md) `files.md`: 10).
      3. Candidate owning file: `files.md` ([index.md](../index.md) section 6.10: "the metrics file"). Candidate;
         the user decides.
      4. Used by: Steps 70, 71, and Step 78 (its tests assert the records of the metrics file).
      5. User decisions: the scope of the float strings (HL160).
   4. **E65.4: sources of the commit and of the GPU architecture.**
      1. Undefined:
         1. how the harness gets the xDiT commit and the flag for uncommitted changes (the directory of the
            repository, the tool, and whether untracked files count);
         2. the values when the xDiT tree has no git data or the tool fails;
         3. the source and the form of the GPU architecture, and its value in a CPU-only test of the harness (HL140).
            A CUDA call creates a device context on a GPU ([instance_a.md](../instance_a.md) section 2.8.2.4), and
            the pytest process needs no device for another purpose: it compares on the CPU (TM30);
         4. when the harness reads these values (one time for a session, or for each record) and which step gives
            them to the check runner.
      2. Fixed by the sources: the record holds the xDiT commit, whether the working tree has uncommitted changes,
         and the GPU architecture (TM70.2, TM70.3). In a rerun the harness records the commit of the rerun, and the
         user is responsible for its relation to the data (TM70.2).
      3. Candidate owning file: `files.md`. Candidate; the user decides.
      4. Used by: Steps 70, 71, and the step of Stage 7 that item 1.4 names.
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
         (IA50).
      3. Candidate owning file: `checks.md` ([spec_update.md](../../spec_update.md) `checks.md`, coverage line:
         "TM60 and TM70 (what the test function writes)"). Candidate; the user decides.
      4. Used by: Steps 67, 70, 71.
      5. User decisions: none.
   6. **E65.6: edge cases of the comparison.**
      1. Undefined:
         1. tensors with 0 elements: the values of the three metrics and the result of the checks (a CPU probe with
            torch 2.13.0 showed that `max()` of a tensor with 0 elements raises `RuntimeError`);
         2. complex tensors: `is_supported_tensor()` permits them ([instance_a.md](../instance_a.md) section 5.4.1),
            and a CPU probe with torch 2.13.0 showed that `.to(torch.float64)` drops the imaginary part with a
            `UserWarning`;
         3. integer and `bool` tensors: TM10 gives the metrics to tensors, and float64 (TM30) is not exact for
            integers above 2^53;
         4. `float8` tensors: how the test function converts them to float64, and what it does if the conversion
            fails ([spec_update.md](../../spec_update.md) `checks.md`: 11);
         5. a leaf that is a subclass of `float`, for example `numpy.float64`
            ([save-compare-type-pitfalls.md](../_facts/save-compare-type-pitfalls.md)): compared as a `float` or
            not, also when A has a `float` and B has a `numpy.float64`;
         6. "compared exactly" (TM10) for `int`, `bool`, `str` and `None`: whether the types must be the same, for
            example `1` against `True`;
         7. leaves of different kinds in A and B (a tensor against a `float`, a tensor or a `float` against another
            leaf): which check fails;
         8. tensors of A and B with different sizes: the metrics cannot be computed without broadcasting; which
            condition of PM40 fails, given that the structure of TM35 is the set of the output names (item 2);
         9. the cosine similarity when a norm is 0 (TM10 gives a rule for a zero denominator only for the relative L2
            deviation);
         10. a NaN or an Inf in A or in B: whether the test function still computes and records the metrics of that
             output.
      2. Fixed by the sources: the relative L2 deviation is relative to B, with the value 0 for 0/0 and Inf for
         another zero denominator (TM10.2); the cosine similarity has no check (TM10) and is also reported for a
         `float` leaf, which is compared as a 0-dimensional floating-point tensor
         ([test_definition.md](../test_definition.md) section 5.1.6.1); float64 on the CPU, for each rank and call
         (TM30); a NaN or an Inf in A or in B fails the case (TM35, HL150); a metric passes only if it is strictly
         below its tolerance, a NaN metric fails, and no negated comparison is used
         ([test_definition.md](../test_definition.md) section 5.1.4; [spec_update.md](../../spec_update.md)
         `checks.md`: 10); a tolerance of 0 never passes and the harness does not reject it
         ([test_definition.md](../test_definition.md) section 5.1.4); the structure of TM35 is the set of the output
         names ([spec_update.md](../../spec_update.md) `checks.md`: 12); an outputs file holds no quantized, sub-byte
         integer, `float4_e2m1fn_x2` or `bits*` tensor ([instance_a.md](../instance_a.md) sections 5.4.1 and 7.4.2).
      3. Candidate owning file: `checks.md`. Candidate; the user decides.
      4. Used by: Step 69 (the comparison) and Step 71 (what the test function reports and records for such an
         output).
      5. User decisions: the strict comparison (2026-12-01) and the structure as the set of the output
         names ([spec_update.md](../../spec_update.md) `checks.md`: 10, 12).
   7. **E65.7: interfaces between the aggregate, the outcome resolver, the check runner and the fixtures.**
      1. Undefined:
         1. the type that Step 66 returns for one configuration (for each instance: N or "no records"; for each rank,
            case and call: the content of Step 66.6.5) and its field names, and the content of a violation of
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
         ([index.md](../index.md) sections 3.6.3, 3.6.4, 4.6 and 4.7;
         [spec_update.md](../../spec_update.md) `pytest_integration.md`: 9, 10, 12). The test function gets the
         results of the configuration fixture and the rank logs ([spec_update.md](../../spec_update.md)
         `checks.md`: 3). Defined by other entities, and not asked again here: E62.3 (Step 62) defines the result
         object of the configuration fixture and what `xdittest_case` gives to `test_c`; the types of this entity
         must agree with it. Item 1.2 of E62.3 asks whether the configuration fixture reads and aggregates the rank
         logs one time (TD40: "processes results") or each case fixture reads them (PM20: "the case fixture
         inspects all rank log files"). One definition answers that point for both entities. Item 1.3 of E62.3
         needs the result of the outcome resolver and the inputs of the check runner of this entity, and this
         entity needs the result object of E62.3, so one specification session defines E62.3 and this entity
         together. The fold of one rank log is that of E36.5.
      3. Candidate owning file: `pytest_integration.md` ([index.md](../index.md) section 6.9: "fixtures").
         Candidate; the user decides.
      4. Used by: Steps 66, 67, 68, 69, 71, 72, 76, 77.
      5. User decisions: none.
   8. **E65.8: pass caching (PI30).**
      1. Undefined:
         1. where the harness decides that a case passed: at the end of the test function, from the failures that
            `pytest-check` holds at that time, or in a pytest hook after the call phase of the test;
         2. the order of the two actions (append the records, delete the data files), and what a failed append or a
            failed deletion gives. A partial append gives the "inconsistent pass record" failure of PI30 in the next
            rerun;
         3. which files are "their data files" (PI30): the files that the records of the case name (the two lists of
            `files=` of the DUMPED records of A, and `file=` of the REPLAYED records of B), or each data file of the
            calls of the case in the configuration directory.
      2. Fixed by the sources: the rule and its two texts (PI30, PM30.2, PM40.3); the harness appends the record to
         each rank log (PI30), and each record has the timestamp and `case=` (RL10). RL10 states "only appends" for
         the rank and the launcher; that the pytest part changes and deletes no line of a rank log is derived from
         PI30, which names only the append. The set of ranks comes from N (HL120); the harness never deletes a
         metrics file (TM60); the outputs file of the replay of the inputs of A is not a file of a DUMPED record, so
         RL120 and TD150 do not delete it ([instance_a.md](../instance_a.md) section 9); the writer of the rank
         creates its file with the mode `"x"` ([instance_a.md](../instance_a.md) section 2.5.1), so the append uses
         the helper of E36.4; the record format is that of gate Step 13 (E13.1, E13.2). E36.4
         (Step 36) defines the helper, its encoder, what the append of PI30 does with a rank log that does not exist,
         and who guarantees that no process of the instance writes the file; this entity does not ask these points
         again.
      3. Candidate owning file: `files.md` for items 1.2 and 1.3, `pytest_integration.md` for item 1.1
         ([spec_update.md](../../spec_update.md), coverage lines of the sections `files.md` and
         `pytest_integration.md`). Candidate; the user decides.
      4. Used by: Steps 72, 77, 78.
      5. User decisions: none.
   9. **E65.9: failed read of an outputs file in the test function.**
      1. Undefined: what the test function does when `read_outputs()` raises for a file of a comparable pair (the
         text of the failure, whether the other pairs still run, and what the metrics file record holds for the pair).
      2. Fixed by the sources: the test function reads both files with `read_outputs()`, and the specification must
         say what a failed read does ([spec_update.md](../../spec_update.md) `checks.md`: 12); the read validates
         the file, and its error names `TORCH_FORCE_WEIGHTS_ONLY_LOAD` when that variable caused the failure, also
         for the reads of the pytest part in a rerun ([instance_a.md](../instance_a.md) sections 7.4.2-7.4.4); the
         test runs as many checks as possible before it fails (PM60).
      3. Candidate owning file: `checks.md`. Candidate; the user decides.
      4. Used by: Step 71. No source lists a `pytester` scenario for a failed read in the test function; Step 79
         gets one only if the harness test list of E46.2 (Step 46) adds it. The point is an entity and not a
         single-step question, because the specification must state it (item 2).
      5. User decisions: none.
   10. **E65.10: report of the metric values.**
       1. Undefined: whether the metrics file alone meets "The test always reports its metric values, also when it
          passes" (TM30), or the test also shows the values in the pytest report; and whether `record_property` stays
          ([spec_update.md](../../spec_update.md) `checks.md`: 7).
       2. Fixed by the sources: TM30; a run without a metric value writes no record (TM60). The design basis
          ([pytest_integration.md](../pytest_integration.md) section 5.3) uses `record_property`, which is not in the
          requirements.
       3. Candidate owning file: `checks.md`. Candidate; the user decides.
       4. Used by: Steps 71, 77, 78.
       5. User decisions: none.
4. **Single-step questions.**
   1. Step 66:
      1. **Q66.1.** Does the aggregate check the rules of HLS30 in the pytest part, and which outcome does a record
         that breaks them give? Evidence: HLS30 calls three field combinations an error and gives no outcome. PM40.1
         names only the sequences that HLS17 permits. A record with `call=` and without `case=` names no case. The
         writer does not check HLS30, and "The tests of the harness check the records"
         ([instance_a.md](../instance_a.md) section 2.5.5). E36.5 defines what the fold of Step 37 does with such a
         record; this question is about the outcome.
      2. **Q66.2.** Which record sequences are "not permitted" (HLS17, last paragraph) where the "Previous" column
         is silent? The cases: (a) a call record of a case after a case-level status of that case (rows 18, 19, 21
         and 22 state only what comes before them); (b) a second case-level status of one case; (c) a record of a
         case after its `pass=true` record; (d) instance-level records (rows 23-25 have "-" as "Previous"), for
         example CRASHED and HANGED in one log, or an instance-level status with `finished=true`; (e) the case that
         fails for a sequence error that names no case. Evidence: HLS17 defines "Previous" only as "the last status of
         the same call, or the records of the same case, before the new record".
   2. Step 67:
      1. **Q67.1.** What do PM20 and PM40.4 use as the ranks when the logs of rank 0 of A and of B give different
         values of N? Evidence: HL120 requires the same N for A and B and gives the pytest part N for each instance,
         with no rule for a difference; [spec_update.md](../../spec_update.md) (`processes.md`: 19) only recommends a
         check in the launcher of B ("Ask the user"). Item 2.2 of E32.5 (Step 32) asks where the equality of N is
         checked; this question does not ask that point again. If the definition at the location of E32.5 also
         answers this question, record that location as the answer.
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
         TM20 and [test_definition.md](../test_definition.md) section 5.1.2 make the missing name a failure; PM50 and
         PM60 require as many checks as possible; no source gives the tolerance of an output without a name.
   5. Step 70:
      1. **Q70.1.** Does the harness have a function that reads a metrics file and decodes the float strings?
         Evidence: HL160 describes the decoding "on read", and no source names a reader of the metrics file (UC6
         only says that the history shows the changes). If the harness has such a function, its strictness for the
         literals `NaN`, `Infinity` and `-Infinity` and for a JSON object with one key two times follows the location
         of E13.5 (Step 13), and this question does not ask it again.
   6. Step 71:
      1. **Q71.1.** The options `--check-max-report` and `--check-max-fail` of `pytest-check` can cut the list of
         the reported failures. Does the harness guard "Failure message MUST list all independent reasons" (PM50)
         against them, or is the user responsible? Evidence: PM60 requires the installed `pytest-check` package; no
         source mentions its options.
   7. Step 72: none (E65.8 covers the open points).
5. **Procedure.** The gate rules of [plan.md](../plan.md) section 3.3.4 apply:
   1. The agent that runs this step checks each entity of item 3 against the sources and the specification files.
   2. It shows the user the exact list of what is missing, and stops. The user has the specification updated in a
      specification session. A step is blocked only by the entities and the questions that it uses
      ([plan.md](../plan.md) section 3.3.5); item 2 of each of the Steps 66-72 names them.
   3. When an entity is defined, the agent writes the file and the section of the definition into the table of
      item 6. That location is authoritative for the later steps, also in a file that is otherwise only an outdated
      hint ([plan.md](../plan.md) section 1.1.4).
   4. The agent asks the user each question of item 4 and writes each answer into item 5 of the step that uses it.
      Steps 66-72 are `code` and `test` steps, so item 5 is the place for each of them.
   5. Each edit of this file is part of a plan that the user approves ([plan.md](../plan.md) section 3.2.8).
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

7. **Pass criteria.** Each row of item 6 has a location, and the specification text at that location answers each
   point of item 3 for that entity. Item 5 of each of the Steps 66-71 has an answer for each of its questions.

## Step 66: HLS17 transition validator and log aggregate

1. **Type and goal.** `code`. The step adds the aggregate of the rank logs of A and B of one configuration for the
   pytest part, and the validator of the record sequences against HLS17.
2. **Prerequisites.** Step 37 (reader of the rank logs and record model). Gates: Step 36 (E36.1-E36.3 and E36.5)
   and Step 65 (E65.7; Q66.1, Q66.2).
3. **Target files.**
   1. `xDiT/tests/component/harness/statuses.py` (suggested).
   2. `<harness tests>/test_statuses_graph.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (HL120, HLS15, HLS16, HLS17, HLS20, HLS30, HLS40, RL10,
      TD120, PI30, PM40.1, PM40.2, PM85, PM90, FD30.6).
   2. Up-to-date specification: [instance_a.md](../instance_a.md) sections 2.5.5, 9 and 10;
      [index.md](../index.md) section 3.5.
   3. Handover notes: [spec_update.md](../../spec_update.md) (`statuses.md`: 1, 7-12; `files.md`: 16).
   4. Entities: E36.1-E36.3 and E36.5 (Step 36), E65.7 (Step 65).
5. **Answers to single-step questions.**
   1. Q66.1: not answered (asked in Step 65).
   2. Q66.2: not answered (asked in Step 65).
6. **Scope and key invariants.**
   1. **One reader.** The step reads the rank logs only through the reader and the record model of Step 37, with
      the interface that the location table of Step 36 records. It adds no second parser, no second table of the
      HLS16 classes, no second rule for a truncated line or a missing file, and no second rule for N. Reason: one
      reader of the rank logs serves the launcher, the pytest part and `InstanceB`
      ([spec_update.md](../../spec_update.md) `files.md`: 16).
   2. **Ranks.** For each instance, N and the set of ranks come from the rule of Step 37: N is the `world_size`
      value in the log of rank 0; without that log or that value the instance has no records for the pytest part; a
      rank log of the ranks 0 to N-1 that does not exist is a log without records; the set of ranks never comes from
      the files that exist (HL120).
   3. **Validator** (HLS17, PM40.1). The columns of HLS17 that the validator needs (the scope, the writer and the
      "Previous" set of each of the rows 1-27) are data in the code. E36.5 says whether they are in the status table
      of Step 37; then this step uses that table and adds no copy. For each rank log of A and of B and for each case,
      the validator checks:
      1. each call-level status record: the last status of the same call before the record is in the "Previous" set
         of its row (rows 1-17, 20, 26 and 27);
      2. a status that only B has (rows 10-15, 26 and 27: HLS15.1, HLS16.2, the "Writer" column, and
         [instance_a.md](../instance_a.md) section 10.1) does not occur in a rank log of A;
      3. each status name is in HLS17, which is the normative list of the statuses;
      4. the case-level records: rows 18, 19 and 22 have no record of the same case before them; row 21 has no record
         of the case or only call records before it; row 26 has no status of the same call before it, and the case
         has no case-level status in the log;
      5. the points of Q66.2, as its answer says.

      The content of a violation follows E65.7, so that the failure text of PM40.1 (E65.1) can name its place. A
      sequence that the table does not permit is a harness defect, and the case fails (HLS17, last paragraph;
      PM40.1, PM50). The validator checks the transitions only. The conditions on the last status of
      a call (PM40.4) are in Step 67.
   4. **HLS30.** The check of the field combinations of HLS30 follows the answer of Q66.1.
   5. **Aggregate.** The step takes the data of each rank log from the fold of Step 37 and does not read them from
      the records a second time. It groups them by case across the ranks of A and of B. For one configuration and
      its list of cases, it returns, for each case, for each instance and for each rank:
      1. the case-level status records with their reasons (HLS17 rows 18, 19, 21 and 22);
      2. whether the log has the record `case=<case_id> pass=true` (PI30);
      3. for each call of the case: the sequence of its statuses, the HLS16 class of the last status (from Step 37),
         the reasons, the basename of the outputs file of the capture from the second list of `files=` of the DUMPED
         record, the basename `file=` of the REPLAYED record ([instance_a.md](../instance_a.md) section 9), and the
         `warnings=` texts with the rank (FD30.6, PM90);
      4. the violations of item 3;

      and, for each instance and each rank, the instance-level status records with their reasons (HLS15.3) and the
      last `phase=` record (PM85). E65.7 gives the types and the names.
   6. **Limits of the step.** The step holds no rule of an outcome; Step 67 has them. It writes nothing.
   7. The module needs no import of torch, xfuser or pytest, because it works on records only. Keep it free of them,
      so that the tests of Steps 66-68 start no model code. This is an implementation choice, not a rule of a source.
7. **Estimated production code lines.** About 130 (the data of HLS17 and the validator: about 75; the aggregate:
   about 55). The step stays in one piece: the validator and the aggregate use the same fold.
8. **Required tests.** The expected values come from the text of HLS17 and are literal values in the tests; a test
   does not read the table object of the implementation.
   1. Ranks: an instance without the log of rank 0, or without `world_size` in it, has no records; a missing log of
      rank 1 is a log without records. These tests go through the interface of Step 37 and do not test its rule again.
   2. Each transition that HLS17 permits is accepted, in A and in B where the row applies. For each call-level
      status, each previous status outside its "Previous" set is a violation, also a missing previous status.
   3. A status of rows 10-15, 26 and 27 in a log of A is a violation; a status name that HLS17 does not list is a
      violation.
   4. The rules of item 6.3.4 for the case-level records, one accepted and one rejected sequence for each row.
   5. The aggregate: the two basenames, the reasons, `pass=true`, the last `phase=` record, the instance-level
      statuses, and the warnings: two texts in one record and no text in the next record of the call give two texts
      for the first record only ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 21.6, the
      part of the rank log).
   6. A rank log with a truncated line that the launcher ended gives no violation; the rule is that of Step 37.
   7. One test for each case of the answers of Q66.1 and Q66.2.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_statuses_graph.py`, started as the packaging of Step 01
      defines.
   2. Checklist: each of the 27 rows of HLS17 is in the data with its "Previous" set as the requirement gives it,
      in one place (E36.5); the module has no parser, no HLS16 table, no fold and no rule for N of its own; N never
      comes from a directory listing; the types follow E65.7; the answers of item 5 are implemented; the module
      has no import of torch, xfuser or pytest (item 6.7).

## Step 67: Outcome resolver (PM10-PM50, PM70-PM90)

1. **Type and goal.** `code`. The step adds the pure function that gives, for one case, the warning texts, the
   decision of the case fixture (PM10.1-PM10.3) and, for the test function, the comparable pairs and the failure
   reasons that come from the statuses (PM40.1-PM40.4).
2. **Prerequisites.** Step 66. Gates: Step 62 (E62.10) and Step 65 (E65.1, E65.5, E65.7; Q67.1, Q67.2).
3. **Target files.**
   1. `xDiT/tests/component/harness/statuses.py` (suggested).
   2. `<harness tests>/test_statuses_outcomes.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (HL50, HL60, HLS17, HLS40, IA50, IA60, IB10.6, TD115,
      TD140, RL125, PI30, PM10, PM20, PM30, PM40, PM50, PM70, PM80, PM85, PM90).
   2. Up-to-date specification: [instance_a.md](../instance_a.md) section 9;
      [test_definition.md](../test_definition.md) section 8; [index.md](../index.md) sections 4.6 and 4.7.
   3. Handover notes: [spec_update.md](../../spec_update.md) (`statuses.md`: 2, 3, 6, 9-11; `checks.md`: 2;
      `pytest_integration.md`: 9, 10, 12; `processes.md`: 22).
   4. Entities: E65.1, E65.5 and E65.7 (Step 65); E62.10 (Step 62).
   5. Design basis: [prototype_changes.md](../prototype_changes.md) section 2.7.
5. **Answers to single-step questions.**
   1. Q67.1: not answered (asked in Step 65).
   2. Q67.2: not answered (asked in Step 65).
6. **Scope and key invariants.**
   1. **Inputs.** The aggregate of Step 66 for the case; the exit code and the stderr reason of each launcher that
      the configuration fixture ran (TD140); the run mode (PI10); the fidelity check override flag of A and the flag
      that applies to B for the case. The resolver gets the two effective flags: B uses the flag of A when the
      configuration does not set the flag of B (IA50; [test_definition.md](../test_definition.md) section 8.3), and
      the configuration types hold that rule. E65.7 gives the signature, in agreement with the result object of
      the configuration fixture (E62.3).
   2. **Warnings.** The resolver returns the warning texts for every decision and every run mode, because the case
      fixture issues them "whatever the pytest outcome is" (PM80, PM85, PM90;
      [spec_update.md](../../spec_update.md) `pytest_integration.md`: 9, 12):
      1. PM80: one text for each call and instance where the call has FIDELITY_FAILED on at least one rank of the
         instance and the flag of the instance is set. The text is that of PM80;
      2. PM85: one text for each instance whose rank logs have the instance-level CRASHED or HANGED. A crash or a
         hang in phase=cleanup gives this warning and no outcome (RL125);
      3. PM90: one text for each call, instance and warning text of the `warnings=` fields of the records of the
         call.
   3. **Decision, in the order of PM10.**
      1. A launcher exited with a nonzero code: error, with the reason of the launcher in the text (TD140). E62.10
         says which fixture raises this error. If the configuration fixture raises it, Step 76 holds this rule, the
         resolver starts at item 2, and the launcher data are no input of the resolver.
      2. PM30.2, only in rerun mode: each rank log of A and of B has `case=<case_id> pass=true`: skip with the text
         `Passed in previous run` (PI30). If only some rank logs have the record, the case is not skipped: the test
         function runs and fails (PM30.2, PM40.3).
      3. PM20: no rank r has a call of the case with DUMPED in the log of rank r of A and REPLAYED in the log of rank
         r of B ([instance_a.md](../instance_a.md) section 9): error, with the PM70 text. This rule also gives the
         error to each case of an UNSUPPORTED instance ([spec_update.md](../../spec_update.md) `statuses.md`: 2), of a
         configuration whose B did not start (TD115), and of an instance without records (HL120). An error of the
         configuration or of an instance is reported as the error of each case (PM20).
      4. Otherwise the test function runs.
   4. **For the test function.** The resolver returns:
      1. the comparable pairs: each call and rank r with DUMPED in A and REPLAYED in B, with the two basenames of
         Step 66.6.5.3 ([instance_a.md](../instance_a.md) section 9);
      2. every failure reason of PM40.1-PM40.4, without a stop at the first one (PM50):
         1. PM40.1: each violation that Step 66 reports for the case;
         2. PM40.2: each case-level status record of the case in a rank log of A or B;
         3. PM40.3: a `pass=true` record of the case on some ranks, with the text of PI30;
         4. PM40.4: for each call of the case with a record in at least one rank log of A or B, each rank of A whose
            last status of the call is not FIDELITY_PASSED, or FIDELITY_FAILED with the flag of A set; and each rank
            of B where the call has neither FIDELITY_PASSED nor FIDELITY_FAILED with the flag of B set, or where the
            last status of the call is not REPLAYED. A call without records on a rank fails this condition, so a call
            that only A has, that only B has (IB10.6), or that only some ranks have, gives a reason (PM40.4).
            FIDELITY_READ_FAILED and FIDELITY_EXCEPTION give a reason also when the flag is set (IA50, HLS17 rows 8
            and 9). FIDELITY_FAILED without the flag gives a reason also when REPLAYED follows in B (IA60, HLS17
            row 7).
   5. The texts follow E65.1. The values that the metrics file record needs from the statuses follow E65.5. The
      resolver copies each `reason=` text from the records that Step 66 gives it and does not depend on the content
      of a reason, so the step uses no entity that defines such a content.
   6. **Limits of the step.** The resolver raises nothing and issues nothing: Step 77 turns its result into the
      pytest error, the skip and the pytest warnings. The conditions PM40.5 and PM40.6 are in Steps 69 and 71. The
      resolver needs no import of pytest or torch (same choice and reason as Step 66.6.7).
7. **Estimated production code lines.** About 160.
8. **Required tests.** The expected results are literal values that come from PM10-PM90.
   1. The order of PM10: a nonzero launcher exit wins over a skip, only if the resolver holds this rule (E62.10;
      item 6.3.1); a skip wins over the error of PM20; the error of PM20 for a case without a pair; the test function
      runs when at least one pair exists while other ranks or calls failed.
   2. PM30 applies in rerun mode only; a `pass=true` record on some ranks gives the reason with the PI30 text and
      no skip.
   3. The flags (IA50, IA60): the flag of A only, the flag of B only, both; FIDELITY_FAILED against
      FIDELITY_READ_FAILED and FIDELITY_EXCEPTION with the flag set; FIDELITY_FAILED and REPLAYED in B without the
      flag.
   4. PM40.4: a call only in A, only in B, only on one rank; FIDELITY_PASSED as the last status in B (HLS17 row 6).
   5. An UNSUPPORTED instance gives the error of PM20 to each case, and no skip.
   6. A crash in phase=cleanup with all calls settled: the PM85 text for each case and no reason from the crash,
      also in rerun mode and also when the case fails
      ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 15, 20).
   7. PM80: the text of the requirement; one text for each call and instance; no text when the flag is not set.
   8. PM90: one text for each call, instance and warning text, with the ranks; two texts in one record give two
      warnings ([spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 21.6, the part of PM90).
   9. A case with a violation of PM40.1, a case-level status and a failed condition of PM40.4 gives three reasons.
   10. One test for each case of the answers of Q67.1 and Q67.2, and the texts of E65.1.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_statuses_outcomes.py`, started as the packaging of Step 01
      defines.
   2. Checklist: the texts of PM30, PI30 and PM80 are those of the requirements; the order of PM10 is exact; all
      reasons of PM40.1-PM40.4 are collected; the resolver reads no file and raises no pytest exception; the result
      type follows E65.7; the module has no import of torch or pytest (item 6.6).

## Step 68: Status-permutation tests

1. **Type and goal.** `test`. The step adds the tests of HL140 for the permutations of the logged statuses: for
   each permutation, the result of the outcome resolver is the expected one.
2. **Prerequisites.** Steps 37, 66 and 67. Gates: Step 46 (E46.2, E46.3), Step 62 (E62.10, for item 6.3.8) and
   Step 65 (E65.1, E65.7; Q68.1).
3. **Target files.**
   1. `<harness tests>/test_status_permutations.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (HL120, HL140, HLS15-HLS17, HLS30, IA50, IA60, IB10.6,
      TD120, RL125, PI30, PM10-PM50, PM80-PM90).
   2. Up-to-date specification: [instance_a.md](../instance_a.md) section 10.
   3. Handover notes: [spec_update.md](../../spec_update.md) (`harness_tests.md (new file)`: 2, 20).
   4. Testing skill: [SKILL.md](../../../../.github/skills/testing/SKILL.md) ("Do not add tests that ... repeat
      implementation logic").
   5. Entities: E46.2 and E46.3 (Step 46, [stage_3_rank_hardening.md](stage_3_rank_hardening.md)); E62.10 (Step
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
         this rule (E62.10; Step 67.6.3.1). If the configuration fixture holds it, the tests of Steps 76 and 79
         cover it;
      9. `warnings=` texts on the records (PM90);
      10. sequences that HLS17 does not permit (PM40.1). Step 66 tests each such transition; this step needs only
          the check that a violation reaches the failure reasons.

      The limits (the number of ranks, calls and cases, and the combination of the items) are those of E46.3. If
      the definition of E46.3 leaves out an item of this list, the agent tells the user before it writes the tests.
   4. The tests assert the decision, the texts (E65.1) and the list of the failure reasons, not only the kind of
      the decision.
   5. The tests run on CPU and start no process (HL140).
7. **Estimated production code lines.** 0 (test code only).
8. **Required tests.** The tests of item 6.3, within the limits of E46.3.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_status_permutations.py`, started as the packaging of Step 01
      defines.
   2. Checklist: the expected results come from the oracle of E46.3; the sequences come from HLS17 and not from the
      data of Step 66; each item of 6.3 has tests or a recorded limit of E46.3; no test imports torch or starts a
      process.

## Step 69: Metric computation, NaN and Inf guards, and the TM20 difference

1. **Type and goal.** `code`. The step adds the comparison of the outputs of one call on one rank: the check of the
   output names (TM20), the structure (TM35), the metrics in float64 (TM10, TM30), the NaN and Inf guards (HL150,
   TM35) and the tolerance checks.
2. **Prerequisites.** Step 63 (`harness.Tolerance`). Gate: Step 65 (E65.1, E65.2, E65.6, E65.7; Q69.1).
3. **Target files.**
   1. `xDiT/tests/component/harness/checks.py` (suggested).
   2. `<harness tests>/test_checks_metrics.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (HL150, TM10, TM20, TM30, TM35, TM40, TM50, PM40.5,
      PM40.6, PM50, PM60).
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

## Step 70: Metrics file writer (TM60, TM70)

1. **Type and goal.** `code`. The step adds the writer that appends one record to the metrics file of a case, and
   the functions that give the commit data and the GPU architecture of the record.
2. **Prerequisites.** Step 02 (`metrics_file_path()` in `names.py`), Step 14 (strict JSON helper with
   `encode_float()` and `decode_float()` of HL160). Gates: Step 13 (E13.3; E13.5 only if the answer of Q70.1 adds a
   reader) and Step 65 (E65.2-E65.5; Q70.1).
3. **Target files.**
   1. `xDiT/tests/component/harness/metrics.py` (suggested).
   2. `<harness tests>/test_metrics.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (UC6, HL160, TM60, TM70, PI20.2.2, FD20, FD40);
      [requirements_appendix_a.md](../requirements_appendix_a.md) (`metrics_file_path()`).
   2. Up-to-date specification: [test_definition.md](../test_definition.md) sections 5.1.4 and 7.2.
   3. Handover notes: [spec_update.md](../../spec_update.md) (`checks.md`: 4; `files.md`: 7, 10, 11).
   4. Entities: E65.2, E65.3, E65.4 and E65.5 (Step 65); E13.3 and E13.5 (Step 13).
5. **Answers to single-step questions.**
   1. Q70.1: not answered (asked in Step 65).
6. **Scope and key invariants.**
   1. **Path.** The file is `metrics_file_path(metrics_root, config_name, case_id)` of Appendix A (PI20.2.2). The
      writer creates the missing parent directories. Reason: no source gives this to another part, and the file
      cannot be created without them.
   2. **Append only.** The writer creates the file if it is absent and appends one record. It never deletes,
      truncates or rewrites the file (TM60).
   3. **When.** The caller (Step 71) calls the writer only for a run of the test function that computed at least
      one metric value (TM60). The writer holds no second copy of this condition.
   4. **Encoding.** Strict JSON with `allow_nan=False`. `encode_float()` of Step 14 applies to the float-typed
      metric value fields only, and never to a string field (HL160; [spec_update.md](../../spec_update.md)
      `files.md`: 11). The step adds no second copy of `encode_float()`. `ensure_ascii` follows the location of
      E13.3, and the encoding of the file follows E65.3.
   5. **Record.** The fields of TM70.1-TM70.5, with the schema of E65.3, the metric names of E65.2 and the values of
      E65.5. The timestamp is in UTC in the format `YYYY-MM-DDThh:mm:ssZ` (TM70.1).
   6. **Commit and GPU architecture** (TM70.2, TM70.3). The step adds the functions that E65.4 defines, with the
      values that E65.4 gives for a tree without git data and for a run without a GPU.
   7. A function that reads a metrics file follows the answer of Q70.1. If it exists, it decodes with the strict
      decoder of Step 14 (E13.5) and with `decode_float()` of Step 14, and the step adds no second decoder.
   8. **Limits of the step.** The step builds no record content from statuses or outputs: Step 71 gives the content.
7. **Estimated production code lines.** About 110.
8. **Required tests.**
   1. A second record keeps the bytes of the first one; the parent directories are created; an existing file is
      never truncated.
   2. The file holds strict JSON for a NaN, an Inf and a negative Inf metric value (the three strings of HL160),
      and a string field with the text `NaN`, for example an output name, stays unchanged.
   3. Each field of TM70 is in the record in the form of E65.3: the timestamp format, the schema version, the
      commit and the flag, the GPU architecture, the run mode, the flags of TM70.5.2, a metric with a tolerance and a
      metric without one.
   4. The functions of item 6.6: a tree with a commit and no change, a tree with an uncommitted change, a directory
      without git data, and a run without a GPU, as E65.4 defines them.
   5. The answer of Q70.1.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_metrics.py`, started as the packaging of Step 01 defines.
   2. Checklist: the schema is that of E65.3; `allow_nan=False`; the float strings only in the metric value fields;
      no code path deletes or truncates a metrics file; the tests write only into temporary directories.

## Step 71: Check runner with `pytest-check`

1. **Type and goal.** `code`. The step adds the function that does the work of the test function for one case that
   reached it (PM10): it reports the failure reasons from the statuses, compares the outputs of each comparable
   pair, runs all checks before the test fails (PM60), and writes the record of the metrics file.
2. **Prerequisites.** Steps 19 and 20 (`save_outputs()` for the test data, `read_outputs()`), Steps 67, 69 and 70.
   Gate: Step 65 (E65.1-E65.7, E65.9, E65.10; Q71.1).
3. **Target files.**
   1. `xDiT/tests/component/harness/checks.py` (suggested).
   2. `<harness tests>/test_checks_runner.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (TM10, TM20, TM30, TM35, TM60, TM70, PM40, PM50, PM60,
      PM70).
   2. Up-to-date specification: [instance_a.md](../instance_a.md) sections 7.4 and 9;
      [test_definition.md](../test_definition.md) section 5.1; [index.md](../index.md) section 4.7.
   3. Handover notes: [spec_update.md](../../spec_update.md) (`checks.md`: 2-4, 6, 7, 12).
   4. Entities: E65.1-E65.7, E65.9 and E65.10 (Step 65).
   5. Design basis: [pytest_integration.md](../pytest_integration.md) section 5 (section 5.3 conflicts with the
      requirements, see E65.10); [prototype_changes.md](../prototype_changes.md) section 2.7.
5. **Answers to single-step questions.**
   1. Q71.1: not answered (asked in Step 65).
6. **Scope and key invariants.**
   1. **Inputs.** The result of the resolver of Step 67 for the case (the comparable pairs and the failure reasons
      from the statuses), the configured output names and tolerances of the case, the configuration directory, the
      metrics root, the run mode, and the values of E65.4. E65.7 gives the signature.
   2. **Deferred checks.** The step reports each failure through the installed `pytest-check` package, so that the
      test runs all checks before it fails and pytest lists every independent reason (PM50, PM60).
   3. **Statuses.** Each failure reason of Step 67.6.4.2 is one reported failure (PM40.1-PM40.4, PM50).
   4. **Outputs.** For each comparable pair (a call and a rank r), the step reads the outputs file of the capture
      of rank r of A and the outputs file of the replay of the inputs of A on rank r of B with `read_outputs()`
      ([instance_a.md](../instance_a.md) section 9), compares them with Step 69, and reports each failure of
      Step 69. A failed read follows E65.9. One pair that fails does not stop the other pairs (PM60). What the step
      reports and records for an output of an edge case follows E65.6.
   5. **Metrics file.** The step builds the record of TM70 (E65.3, E65.5) from all pairs. If the run computed at
      least one metric value, it appends the record with Step 70 before the failure of the test is generated (PM60).
      If the run computed no metric value, it does not touch the metrics file (TM60).
   6. **Report of the values.** TM30 follows E65.10.
   7. **Limits of the step.** The pass caching of PI30 is Step 72. The fixtures, `test_c` and the command-line
      options are Steps 74-77; this step gets the run mode and the option values as arguments. The step reads no
      rank log and appends nothing to one: the data of the rank logs come from the result of Step 67, so the step
      has no decoder of a line, no status table, no fold and no rule for N ([plan.md](../plan.md) section
      2.5).
7. **Estimated production code lines.** About 115.
8. **Required tests.** The tests make the outputs files with `save_outputs()`. They build the result of the
   resolver directly, in the type of E65.7; they write no rank log, because the step reads none. How a test
   observes the failures that `pytest-check` holds (for example a run inside `pytester`) is the choice of the
   implementing agent.
   1. All checks pass: no failure, and one record with all values is in the metrics file.
   2. A tolerance is exceeded on one rank and met on another rank: one failure that names the rank, and both ranks
      are in the record.
   3. A failure reason from the statuses with metrics inside the tolerances: the case fails, and the record is in
      the file.
   4. Several independent failures (a reason from the statuses, a name of TM20, a tolerance): all are reported.
   5. A run without a metric value: the metrics file is not created, and an existing file keeps its bytes.
   6. The record is in the file when the failure of the test is reported (PM60).
   7. A failed read, as E65.9 defines it, also with `TORCH_FORCE_WEIGHTS_ONLY_LOAD` set to a value that torch reads
      as true ([instance_a.md](../instance_a.md) section 7.4.4).
   8. The report of E65.10 and the answer of Q71.1.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_checks_runner.py`, started as the packaging of Step 01
      defines.
   2. Checklist: no check stops the other checks; the record is written before the failure and only with at least
      one metric value; the files are read only with `read_outputs()`; E65.9 and E65.10 are implemented as defined;
      the step has no code of PI30 and no code that reads a rank log.

## Step 72: Pass caching (PI30)

1. **Type and goal.** `code`. The step adds the pass caching: for a passed case, the `case=<case_id> pass=true`
   records in the rank logs and the deletion of the data files of the case, unless `--xdit_no_cache_passed` is set.
2. **Prerequisites.** Step 37 (append helper), Steps 66 and 71. Gates: Step 13 (E13.1, E13.2: the key and the
   JSON type of `pass`), Step 36 (E36.4) and Step 65 (E65.7, E65.8). The step has no single-step question.
3. **Target files.**
   1. `xDiT/tests/component/harness/checks.py` (suggested).
   2. `<harness tests>/test_pass_caching.py` (suggested; location from Step 01).
4. **Authoritative references.**
   1. Requirements: [requirements.md](../requirements.md) (UC7, HL120, RL10, TM60, PI20.1, PI30, PM30.2, PM40.3).
   2. Up-to-date specification: [instance_a.md](../instance_a.md) sections 2.5.1 and 9; [index.md](../index.md)
      section 4.7.
   3. Handover notes: [spec_update.md](../../spec_update.md) (`checks.md`: 5; `files.md`: 6;
      `pytest_integration.md`: 3).
   4. Entities: E36.4 (Step 36); E65.7 and E65.8 (Step 65); E13.1 and E13.2 (Step 13).
5. **Answers to single-step questions.** None.
6. **Scope and key invariants.**
   1. **Rule** (PI30). If `--xdit_no_cache_passed` is not set, for a case that passed in a fresh run or in a rerun,
      the harness appends the record `case=<case_id> pass=true` to each rank log of A and of B and deletes the data
      files of the case. If the option is set, or if the case did not pass, it appends nothing and deletes nothing.
   2. **Records.** The step appends with the helper of Step 37 (E36.4) and not with the writer of the rank, which
      creates its file with the mode `"x"` ([instance_a.md](../instance_a.md) section 2.5.1). Each record has the
      timestamp and the field `case=` (RL10) in the record format of gate Step 13. The step only appends (PI30): it
      never changes or deletes a line of a rank log. This rule is derived; RL10 states it for the rank and the
      launcher only.
   3. **Ranks.** The ranks are 0 to N-1 of each instance, from N of Step 66.6.2 (HL120).
   4. **Deletion.** The files, the order of the two actions and the result of a failed action follow E65.8. The
      step never deletes a metrics file (TM60) or a file of another case.
   5. **Place of the decision.** The step gives the function, and it connects the function at the place that E65.8
      defines. If that place is in the fixtures or in `test_c`, Step 77 makes the connection.
   6. The option value comes as an argument; Step 74 defines the option.
7. **Estimated production code lines.** About 55.
8. **Required tests.**
   1. A passed case without the option: each rank log of A and of B has the record with a timestamp; the data files
      of the case that E65.8 names are deleted; the files of another case and the metrics file stay.
   2. A passed case with the option, and a failed case: no record, and all files stay.
   3. After item 1, the resolver of Step 67 in rerun mode gives the skip `Passed in previous run`; with the record
      on some ranks only, it gives the PI30 failure reason.
   4. The order and the failure handling of E65.8.
9. **Verification command and reviewer checklist.**
   1. Command: `python -m pytest <harness tests>/test_pass_caching.py`, started as the packaging of Step 01
      defines.
   2. Checklist: the append goes through the helper of Step 37, and the step has no second encoder, line decoder,
      fold or rule for N; the ranks come from N; only the files that E65.8 names are deleted; no metrics file is
      deleted; a failed case changes nothing.
