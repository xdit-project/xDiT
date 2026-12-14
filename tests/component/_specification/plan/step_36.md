# Step 36: Specification gate: contract of the rank-log reader

Plan rules: [plan.md](../plan.md). Stage overview: [stage_2_instance_b.md](stage_2_instance_b.md).

1. **Type and goal.** `gate`. The step makes the contract of the shared reader of the rank logs, of the append
   helper and of the record model complete in the specification before Step 37 and before the steps that use them.
   It contains no coding.
2. **Prerequisites.**
   1. Step 13 is passed. Its entities E13.1-E13.5 define the format of a record, which this contract reads and
      appends.
   2. The step depends on no code step, so it can run before the code steps of Stage 1
      ([plan.md](../plan.md) section 3.3.6).
3. **Shared entities.**
   1. **E36.1: API of the reader.**
      1. Fixed by the sources:
         1. One reader of the rank logs serves the launcher, the pytest part and `InstanceB`. Its module imports
            no torch at module level, because `harness/instance_b.py` uses it
            ([spec_update.md](../../spec_update.md) `files.md`: 16;
            [instance_a.md](../instance_a.md) sections 2.3 and 2.3.3).
         2. A record is one line of strict JSON that ends with `\n`, in a file with the encoding `utf-8`
            ([instance_a.md](../instance_a.md) sections 2.5.1 and 2.5.2).
         3. `InstanceB` reads a record with `record.get("status")` and `record["call"]`
            ([instance_a.md](../instance_a.md) section 6.4.1.1).
         4. The launcher reads the rank logs periodically while the instance runs (TD110), and it reads all rank
            logs after the instance ends (TD120). It does not read a line without `\n` as a record
            ([spec_update.md](../../spec_update.md) `processes.md`: 15).
         5. Each caller takes the set of the ranks from N and never from the files that exist (HL120, RL10).
      2. Undefined:
         1. The names, the signatures and the result types of the read of a whole file and of the offset-based
            tail: the type of a record (the reads of item 1.3 fit a `dict`), the unit of the offset (candidate:
            the count of the bytes of the complete lines that the tail consumed), and what the tail returns for a
            file that is shorter than the offset. The tail must serve the launcher (Step 56) without a decoder of
            its own.
         2. The validation of each record at the read: the root is a JSON object; the field of E13.1 exists and
            has the format of RL10. E13.5 gives the strict decoding (the literals `NaN`, `Infinity` and
            `-Infinity`, and a key that an object has two times).
         3. The exception types for an I/O error and for a corrupt record.
         4. The module or the modules of the reader, the tail, the append helper and the record model.
      3. Candidate owning file (candidate; the user decides): `files.md` (document map,
         [index.md](../index.md) section 6.10).
      4. Used by: Steps 37, 38, 56, 57, 66.
      5. User decisions: none in the sources.
   2. **E36.2: truncated-line rule.**
      1. Fixed by the sources:
         1. After a kill, the last line of a rank log can have no `\n`. The launcher starts its own records on
            a line of their own. The line of the rank then ends with `\n`, but it is not a valid record
            ([spec_update.md](../../spec_update.md) `processes.md`: 15; `files.md`: 16).
         2. The launcher, the pytest part and `InstanceB.after_run_shared()` skip that line. They still raise
            for an I/O error and for an unexpected corrupt record
            ([spec_update.md](../../spec_update.md) `files.md`: 16;
            [instance_a.md](../instance_a.md) section 6.4.1.2). E36.3 gives the rule for a file that does not
            exist.
      2. Undefined:
         1. How does the reader tell the line that the launcher terminated from an unexpected corrupt record: by
            its position, by a marker that the launcher writes, or by another rule? The records of the launcher
            have no marker in the sources. A marker field is a change of the record format, which E13.1 (Step 13)
            owns.
         2. A fragment that is a complete JSON object without its `\n`: is it a record after the launcher
            terminated it?
         3. A read of a whole file whose last line has no `\n`, by the pytest part and by `InstanceB`: does the
            reader skip the line, or raise? The sources give the rule for the launcher only. Steps 40 and 41 run B
            on rank logs of A that no launcher processed.
         4. A file with more than one line that is not a valid record.
      3. Candidate owning file (candidate; the user decides): `files.md`.
      4. Used by: Steps 37, 38, 56, 57, 66. The entity E52.5 (Step 52) refers to this entity.
      5. User decisions: none in the sources.
   3. **E36.3: rule for a rank log that does not exist, for each caller.**
      1. Fixed by the sources:
         1. The pytest part: a rank log that does not exist is a log without records. If the log of rank 0 does
            not exist or has no `world_size` value, the instance has no records (HL120, PI60.2.2).
         2. `InstanceB.after_run_shared()`: the read raises, and the rank ends as a crash
            ([instance_a.md](../instance_a.md) section 6.4.1.2).
         3. The launcher while the instance runs: before the rank creates its log, the launcher uses the time of
            the start of the instance as the time of the last record (TD100.4). A file that does not exist is thus
            a normal state of the tail.
         4. The launcher after the instance ends: it creates the log of each rank 0 to N-1 that does not exist
            (RL10).
      2. Undefined:
         1. Where the rule of each caller lives: in a parameter of the reader, in separate functions, or in the
            caller, which then handles the exception of E36.1.2.3.
         2. [spec_update.md](../../spec_update.md) (`files.md`: 16) says that the reader raises on missing files
            also for the pytest part. HL120 says that such a log has no records. The requirements have the
            priority. The gate session reports this conflict, and the user decides the text of the specification.
      3. Candidate owning file (candidate; the user decides): `files.md`.
      4. Used by: Steps 37, 38, 56, 57, 66, 74, 76. The entity E62.6 (Step 62) builds on this entity.
      5. User decisions: none in the sources.
   4. **E36.4: append helper.**
      1. Fixed by the sources:
         1. The writer of the rank creates the file with the mode `"x"`
            ([instance_a.md](../instance_a.md) section 2.5.1), so it cannot append to a rank log that exists.
         2. The launcher appends `started=false world_size=<N>` to each rank log without a `started=true` record,
            and then the records of TD120 (RL10, TD120). The pytest part appends `case=<case_id> pass=true` to
            each rank log (PI30).
         3. Each record has the UTC timestamp of RL10. The rank and the launcher delete nothing from the file
            (RL10).
         4. The rank logs use strict JSON (HL160; [spec_update.md](../../spec_update.md) `files.md`: 14).
      2. Undefined:
         1. The name, the signature and the module of the helper.
         2. Do the appended records use the same encoder as the records of the rank (E13.1-E13.4: key names,
            booleans, `ensure_ascii`, the form of `warnings=`)?
         3. Does each append add `\n` after a last byte that is not `\n`, or only an append of the launcher?
         4. A rank log that does not exist: the launcher creates it (RL10). What does the append of PI30 do?
         5. Does the helper flush and close the file at each call, and does it call `os.fsync()`? The rule "no
            `os.fsync()`" of [instance_a.md](../instance_a.md) section 2.5.3 covers the writer of the rank.
         6. The helper has a precondition: no process of the instance writes the rank log at the time of the
            append. During the instance execution only the rank writes to its rank log, and after the instance
            ends the launcher owns the rank logs (RL10). The launcher side of this guarantee is E52.3 (Step 52),
            and only Step 57 depends on it. This entity does not ask it, and Steps 36 and 37 do not wait for
            E52.3. Open question of this entity: who gives this guarantee to the pytest part (Step 72)?
      3. Candidate owning file (candidate; the user decides): `files.md`.
      4. Used by: Steps 37, 57 and 72. No other step appends a record to a rank log after a rank ended
         ([plan.md](../plan.md) section 2.5). The entities E52.3 (Step 52) and E65.8 (Step 65) build on this entity.
      5. User decisions: none in the sources.
   5. **E36.5: record model.**
      1. Fixed by the sources:
         1. The class of a call comes from its last status in a rank log (HLS16): *open* for ABOUT_TO_START,
            PRE_FIDELITY and PRE_REPLAY; *settled* in A and in B for UNSUPPORTED, CALL_EXCEPTION,
            CASE_CALLS_MISMATCH, CRASHED and HANGED; *settled* in A only for FIDELITY_PASSED, FIDELITY_FAILED,
            FIDELITY_READ_FAILED and FIDELITY_EXCEPTION; *settled* in B only for CALL_A_NOT_FOUND,
            CALL_A_NOT_APPROPRIATE, REPLAY_READ_FAILED, REPLAY_CAST_FAILED, REPLAY_EXCEPTION, REPLAY_WRITE_FAILED
            and REPLAYED; *pending* for every other last status.
         2. The scope of a `status=` record comes from its fields: with `case=` and `call=` a call, with `case=`
            and without `call=` a case, without `case=` the instance (HLS30, HLS15).
         3. The rule for N of the pytest part: N of an instance is the `world_size` value in the log of rank 0 of
            that instance, also in a rerun (HL120). The launcher uses the N that it gave to torchrun (RL10).
         4. The code is modular, so that no rule exists two times ([index.md](../index.md) section 2.1.6).
         5. The deadline of a call runs from the record of its starting status (ABOUT_TO_START, PRE_FIDELITY or
            PRE_REPLAY) to the record of its ending status (TD100.3). The launcher (Step 56) thus needs the
            timestamp of the record that opened each open call, and it has no decoder of its own.
      2. Undefined:
         1. The content of the status table: only the HLS16 class of each call status for A and for B, or also
            the columns of HLS17 that Step 66 validates (scope, writer, permitted previous statuses)?
         2. The name and the fields of the result of the fold of one rank log. Item 6.6 of Step 37 lists the
            data that the requirements make the consumers read, with the timestamps of the status records of a
            call (item 1.5). Does the fold accept records in increments? Step 56 polls with the tail and must not
            keep a second state of the fold, and a fold of the whole file at each poll reads each record again.
         3. The key of a call in the fold: the value of `call=`, or the pair of `case=` and `call=`.
         4. What does the fold do with a record that breaks HLS30, or with a status that the table does not have:
            does it raise, or keep the record for the validation of Step 66? The launcher (Step 57) folds logs of
            an instance that crashed.
         5. The rule for N when the log of rank 0 has more than one `world_size` value, or a value that is not a
            positive `int`.
      3. Candidate owning file (candidate; the user decides): `statuses.md` for the status table of item 2.1
         (document map, [index.md](../index.md) section 6.7), `files.md` for the fold and the rule for N of items
         2.2-2.5.
      4. Used by: Steps 37, 56, 57, 66, 74, 76. The entities E62.6 (Step 62) and E65.7 (Step 65) build on this entity.
      5. User decisions: none in the sources.
4. **Single-step questions.**
   1. Step 37: none. All open points of Step 37 are in E36.1-E36.5.
   2. Step 38:
      1. **Q38.1.** What does `dumped_call_settled()` do when the deletion of a file fails, for a file that does not
         exist and for another `OSError`? Evidence: [spec_update.md](../../spec_update.md) (`instance_b.md`: 13.5)
         says "Decide what a failed deletion does". RL120 gives no rule. An exception of an extension point ends
         the rank ([instance_a.md](../instance_a.md) section 2.4.2), and the launcher deletes the files that
         remain after B ends (TD150).
      2. **Q38.2.** Which exception type does `after_run_shared()` raise for a DUMPED record whose `call` or `case` is
         not a `str`? Does it raise `ValueError` for two DUMPED records with the same call identifier? Evidence:
         [instance_a.md](../instance_a.md) section 6.4.1.1 says only "validates". Answered by the sources for
         `calls_not_found()` only: that function validates the same list for unique call identifiers with
         `ValueError` ([instance_a.md](../instance_a.md) section 6.4.2.2;
         [spec_update.md](../../spec_update.md) `harness_tests.md (new file)`: 10). The question asks only the
         types of `after_run_shared()`.
   3. Step 39:
      1. **Q39.1.** A container of the inputs that holds no tensor of the cast: is it the same object in the result,
         or a copy? Evidence: the contract of [instance_a.md](../instance_a.md) section 2.4.1 gives the rule for
         tensors only.
      2. **Q39.2.** [spec_update.md](../../spec_update.md) (`instance_b.md`: 19.2) gives the algorithm of the cast
         (one cast of each whole storage, then `Tensor.set_()` for each view) as a recommendation, without the mark
         of a user decision. Is it the algorithm of version 1? Does the cast find the distinct storages by
         `storage._cdata`, as [instance_a.md](../instance_a.md) section 5.3.4.1 does for the save? Evidence: no
         source names the identity of a storage for the cast, and `_cdata` is a private attribute of torch.
      3. **Q39.3.** [spec_update.md](../../spec_update.md) (`instance_b.md`: 19.6) requires the cast to keep the conj
         bit of a tensor that it rebuilds. Only a tensor with a complex dtype has the conj bit. If the location of
         E32.4 says that the helper casts no complex dtype, this code never runs. Does the step implement it?
      4. The rebuild of the containers is E17.5 and E17.6 (Step 17), not a question of this step. E17.6 also
         says where the rebuild lives and which step implements it first.
   4. Step 40:
      1. **Q40.1.** The test needs a fake runner whose component has at least one floating-point parameter and gets
         at least one floating-point input with fewer mantissa bits than the reference dtype. Otherwise the test
         cannot see the effects of IB20 and of RL100.2. Does Step 40 add this to the fake runner of Step 22, and
         how does the test see the two effects? Evidence: [spec_update.md](../../spec_update.md)
         (`harness_tests.md (new file)`: 4) gives only the topology of the fake runner, and no source says what its
         components compute. Q22.1 (Step 17) gives the components of the fake runner of Step 22, and E32.7 gives
         what the fake runner holds for the discovery; this question asks only what B adds to them. E46.4
         (Step 46) holds the content of the fake runner that the later tests need.
   5. Step 41:
      1. **Q41.1.** Does M2 use the configuration directory of the run of A of Step 31 (the answer to Q31.2 says what
         stays in it), or does it run A again first? Evidence: B replays the inputs of A, so it needs the rank
         logs and the data files of a complete run of A (RL80, RL100). The definition of M2 in
         [plan.md](../plan.md) section 3.5.5.2 does not name the run of A that gives them.
      2. **Q41.2.** The value of the plain timeout of the run of B. Evidence: the deadlines of TD100.2 are values of the
         launcher, and M2 has no launcher. The answer to Q29.5 gives what the driver does when the timeout ends.
      3. **Q41.3.** Does the milestone driver set `PYTORCH_ALLOC_CONF=expandable_segments:True` for B when none of the
         three variables of TD130 is defined? Evidence: TD130 gives this duty to the launcher, M2 has no launcher,
         and Q29.6 asks about `HSA_DISABLE_COREDUMP_ON_EXCEPTION` and the environment checks, and not about
         `PYTORCH_ALLOC_CONF`.
      4. **Q41.4.** The parameters of B in M2: the defaults of [test_definition.md](../test_definition.md) section 4
         (`float32`, `sdpa_efficient`, no cross-attention backend)? Evidence: the definition of M2 in
         [plan.md](../plan.md) section 3.5.5.2 names no parameter of B.
      5. **Q41.5.** Which results does M2 record as facts, for example the duration of each phase against the defaults
         of TD100.2 and the memory for each rank?
      6. **Q41.6.** Does M2 succeed when a rank of B writes FIDELITY_FAILED or a failure status of the fidelity check
         for a call, or CALL_A_NOT_APPROPRIATE or CALL_A_NOT_FOUND? Evidence: the success criteria name "a fidelity
         status" and "REPLAYED" only.
5. **Procedure** ([plan.md](../plan.md) section 3.3.4).
   1. The gate session checks each entity of item 3 against the sources.
   2. It shows the user the exact list of what is missing for each entity, and stops.
   3. The user has the specification updated in a specification session. A step is blocked only by the entities
      and the questions that it uses: it waits until the table of item 6 has the location of each such entity, and
      until the step has the answer to each such question ([plan.md](../plan.md) section 3.3.5).
   4. When an entity is defined, the gate session records the file and the section of its definition in the
      table of item 6. That location is authoritative for the later steps, also when the file is otherwise an
      outdated hint.
   5. The gate session asks the user each question of item 4 and writes each answer into the step that uses it:
      into Steps 38.5, 39.5 and 40.5 (`code` and `test` steps), and into Step 41.8 (a `milestone`
      step).
   6. Each edit of this plan and of a specification document goes through the modification gate of the user.
6. **Location table.**

   | Entity | Defined in (file, section) |
   |---|---|
   | E36.1 | |
   | E36.2 | |
   | E36.3 | |
   | E36.4 | |
   | E36.5 | |

7. **Pass criteria.**
   1. Each row of the table of item 6 has a location, and the text at that location answers each question of the
      entity.
   2. The questions Q38.1, Q38.2, Q39.1-Q39.3, Q40.1 and Q41.1-Q41.6 have their answers in Steps 38.5, 39.5 and 40.5
      and in Step 41.8.
   3. The step contains no code change.
